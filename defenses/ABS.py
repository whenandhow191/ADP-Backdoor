from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class ABSCandidate:
    rank: int
    neuron_index: int
    target_label: int
    abs_score: float
    top_elevation: float
    second_label: int
    second_elevation: float
    target_activation: float
    stimulus_low: float
    stimulus_high: float
    head_weight_target: float


@dataclass
class ABSTriggerResult:
    candidate_rank: int
    neuron_index: int
    target_label: int
    abs_score: float
    reverse_asr: float
    all_target_rate: float
    evaluated_samples: int
    non_target_samples: int
    mask_l1: float
    mask_mean: float
    mask_max: float
    candidate_activation_mean: float
    candidate_activation_max: float
    final_loss: float
    pattern: torch.Tensor
    mask: torch.Tensor
    history: list[dict[str, float]]


class BoundedTabularTrigger(nn.Module):
    def __init__(self, feature_min: torch.Tensor, feature_max: torch.Tensor, init_pattern: torch.Tensor):
        super().__init__()
        feature_span = torch.clamp(feature_max - feature_min, min=1e-6)
        init_unit = torch.clamp((init_pattern - feature_min) / feature_span, 1e-4, 1.0 - 1e-4)
        self.register_buffer("feature_min", feature_min.detach().float())
        self.register_buffer("feature_span", feature_span.detach().float())
        self.raw_pattern = nn.Parameter(torch.logit(init_unit.detach().float()))
        self.raw_mask = nn.Parameter(torch.full_like(init_pattern.detach().float(), -4.0))

    def pattern(self) -> torch.Tensor:
        return self.feature_min + torch.sigmoid(self.raw_pattern) * self.feature_span

    def mask(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = self.mask().view(1, -1)
        pattern = self.pattern().view(1, -1)
        return x * (1.0 - mask) + pattern * mask


def _set_requires_grad(module: nn.Module, enabled: bool) -> list[bool]:
    previous = []
    for param in module.parameters():
        previous.append(bool(param.requires_grad))
        param.requires_grad_(enabled)
    return previous


def _restore_requires_grad(module: nn.Module, previous: list[bool]) -> None:
    for param, enabled in zip(module.parameters(), previous):
        param.requires_grad_(enabled)


def _xy_from_dataset(dataset: TensorDataset) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(dataset, TensorDataset):
        raise TypeError("ABS expects a torch.utils.data.TensorDataset.")
    if len(dataset.tensors) != 2:
        raise ValueError("ABS currently expects converted feature-space TensorDataset(X, y).")
    x, y = dataset.tensors
    return x.detach().cpu().float(), y.detach().cpu().long()


def split_tensor_dataset(dataset: TensorDataset, train_fraction: float, seed: int) -> tuple[TensorDataset, TensorDataset]:
    x, y = _xy_from_dataset(dataset)
    n = int(x.shape[0])
    if n <= 1:
        return TensorDataset(x, y), TensorDataset(x, y)
    train_count = int(round(n * train_fraction))
    train_count = max(1, min(train_count, n - 1))
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=generator)
    train_idx = perm[:train_count]
    val_idx = perm[train_count:]
    return TensorDataset(x[train_idx], y[train_idx]), TensorDataset(x[val_idx], y[val_idx])


def collect_logits_features(
    *,
    model_core: nn.Module,
    model_interface: Any,
    dataset: TensorDataset,
    layer_name: str,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    logits_all: list[torch.Tensor] = []
    features_all: list[torch.Tensor] = []
    labels_all: list[torch.Tensor] = []
    model_core.eval()
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device).float()
            logits, activations = model_interface.model_forward_with_activations(model_core, x_batch, [layer_name])
            features = activations[layer_name].detach().flatten(start_dim=1)
            logits_all.append(logits.detach().cpu().float())
            features_all.append(features.cpu().float())
            labels_all.append(y_batch.detach().cpu().long())
    if not logits_all:
        raise ValueError("No samples available for ABS scanning.")
    return torch.cat(logits_all, dim=0), torch.cat(features_all, dim=0), torch.cat(labels_all, dim=0)


def _stimulus_bounds(values: torch.Tensor, std_multiplier: float, min_span: float) -> tuple[float, float]:
    values = values.detach().cpu().float()
    mean = float(values.mean().item())
    std = float(values.std(unbiased=False).item())
    low = min(float(values.min().item()), mean - std_multiplier * max(std, min_span))
    high = max(float(values.max().item()), mean + std_multiplier * max(std, min_span))
    if high <= low:
        high = low + max(min_span, 1e-3)
    return low, high


def _stimulated_logits_from_head_forward(
    *,
    head_forward: nn.Module,
    features: torch.Tensor,
    neuron_idx: int,
    stimulus: torch.Tensor,
    device: torch.device,
    num_classes: int,
    batch_size: int,
) -> torch.Tensor:
    was_training = bool(head_forward.training)
    head_forward.eval()
    stimulated_features = features.unsqueeze(1).repeat(1, stimulus.numel(), 1)
    stimulated_features[:, :, int(neuron_idx)] = stimulus.view(1, -1)
    flat_features = stimulated_features.reshape(-1, features.shape[1])
    chunk_size = max(int(batch_size) * max(int(stimulus.numel()), 1), int(batch_size), 1024)
    chunks: list[torch.Tensor] = []
    try:
        with torch.no_grad():
            for start in range(0, flat_features.shape[0], chunk_size):
                batch = flat_features[start : start + chunk_size].to(device).float()
                chunks.append(head_forward(batch).detach().cpu().float())
    finally:
        if was_training:
            head_forward.train()
    logits = torch.cat(chunks, dim=0).view(features.shape[0], stimulus.numel(), -1)
    if logits.shape[-1] != int(num_classes):
        raise ValueError(
            f"ABS classifier head forward returned {logits.shape[-1]} outputs, "
            f"but num_classes={num_classes}."
        )
    return logits


def scan_neuron_stimulation(
    *,
    model_core: nn.Module,
    model_interface: Any,
    head: nn.Linear,
    head_forward: nn.Module | None = None,
    clean_dataset: TensorDataset,
    layer_name: str,
    batch_size: int,
    device: torch.device,
    num_classes: int,
    scan_steps: int,
    std_multiplier: float,
    min_span: float,
    top_candidates: int,
    max_scan_neurons: int = 0,
    verbose: bool = False,
) -> tuple[list[ABSCandidate], dict[str, Any]]:
    if not isinstance(head, nn.Linear):
        raise TypeError("ABS stimulation scan expects a Linear classifier head.")
    if scan_steps < 2:
        raise ValueError("scan_steps must be at least 2.")
    if top_candidates <= 0:
        raise ValueError("top_candidates must be positive.")

    logits, features, labels = collect_logits_features(
        model_core=model_core,
        model_interface=model_interface,
        dataset=clean_dataset,
        layer_name=layer_name,
        batch_size=batch_size,
        device=device,
    )
    if features.shape[1] != head.weight.shape[1]:
        raise ValueError(
            f"ABS feature dimension mismatch: layer {layer_name!r} produced {features.shape[1]} "
            f"features, but classifier input has {head.weight.shape[1]}."
        )

    activation_dim = int(features.shape[1])
    head_weight = head.weight.detach().cpu().float()
    direct_logit_head = int(head_weight.shape[0]) == int(num_classes)
    if not direct_logit_head and head_forward is None:
        raise ValueError(
            "ABS stimulation scan needs a classifier head forward module when the prunable "
            f"Linear layer has {head_weight.shape[0]} outputs but num_classes={num_classes}."
        )
    candidate_neurons = torch.arange(activation_dim)
    if max_scan_neurons and 0 < max_scan_neurons < activation_dim:
        priority = head_weight.abs().max(dim=0).values
        candidate_neurons = torch.argsort(priority, descending=True)[:max_scan_neurons].cpu()
    if verbose:
        print(
            f"[ABS] stimulation scan: samples={features.shape[0]}, activation_dim={activation_dim}, "
            f"scanned_neurons={candidate_neurons.numel()}, scan_steps={scan_steps}, "
            f"top_candidates={top_candidates}, scan_mode={'linear' if direct_logit_head else 'head_forward'}",
            flush=True,
        )

    candidates: list[ABSCandidate] = []
    for neuron_tensor in candidate_neurons:
        neuron_idx = int(neuron_tensor.item())
        low, high = _stimulus_bounds(features[:, neuron_idx], std_multiplier, min_span)
        stimulus = torch.linspace(low, high, steps=scan_steps)
        if direct_logit_head:
            delta = stimulus.view(1, scan_steps, 1) - features[:, neuron_idx].view(-1, 1, 1)
            stimulated_logits = logits.unsqueeze(1) + delta * head_weight[:, neuron_idx].view(1, 1, -1)
            head_weight_target = float(head_weight[:, neuron_idx].abs().max().item())
        else:
            stimulated_logits = _stimulated_logits_from_head_forward(
                head_forward=head_forward,
                features=features,
                neuron_idx=neuron_idx,
                stimulus=stimulus,
                device=device,
                num_classes=num_classes,
                batch_size=batch_size,
            )
            head_weight_target = 0.0
        best_logits, best_idx = stimulated_logits.max(dim=1)
        elevations = best_logits - logits

        min_elevations = []
        target_activations = []
        for label in range(num_classes):
            valid = labels != int(label)
            if int(valid.sum().item()) == 0:
                valid = torch.ones_like(labels, dtype=torch.bool)
            label_elevation = elevations[valid, label]
            label_best_idx = best_idx[valid, label]
            min_elevation, min_pos = label_elevation.min(dim=0)
            min_elevations.append(float(min_elevation.item()))
            target_activations.append(float(stimulus[label_best_idx[min_pos]].item()))

        elev_tensor = torch.tensor(min_elevations, dtype=torch.float32)
        order = torch.argsort(elev_tensor, descending=True)
        target_label = int(order[0].item())
        second_label = int(order[1].item()) if num_classes > 1 else target_label
        top_elevation = float(elev_tensor[target_label].item())
        second_elevation = float(elev_tensor[second_label].item()) if num_classes > 1 else 0.0
        candidates.append(
            ABSCandidate(
                rank=0,
                neuron_index=neuron_idx,
                target_label=target_label,
                abs_score=top_elevation - second_elevation,
                top_elevation=top_elevation,
                second_label=second_label,
                second_elevation=second_elevation,
                target_activation=float(target_activations[target_label]),
                stimulus_low=float(low),
                stimulus_high=float(high),
                head_weight_target=head_weight_target if not direct_logit_head else float(head_weight[target_label, neuron_idx].item()),
            )
        )

    candidates.sort(key=lambda item: (item.abs_score, item.top_elevation), reverse=True)
    candidates = candidates[:top_candidates]
    for rank, candidate in enumerate(candidates, start=1):
        candidate.rank = rank
    if verbose:
        for candidate in candidates:
            print(
                f"[ABS] candidate rank={candidate.rank}: neuron={candidate.neuron_index}, "
                f"target={candidate.target_label}, score={candidate.abs_score:.6f}, "
                f"top_elev={candidate.top_elevation:.6f}, second={candidate.second_label}:{candidate.second_elevation:.6f}",
                flush=True,
            )
    metadata = {
        "scanned_neurons": int(candidate_neurons.numel()),
        "activation_dim": activation_dim,
        "scan_samples": int(features.shape[0]),
        "scan_steps": int(scan_steps),
        "candidate_selection": "minimum_non_target_elevation_difference",
        "scan_mode": "linear_logit_approximation" if direct_logit_head else "classifier_head_forward",
        "head_output_dim": int(head_weight.shape[0]),
        "num_classes": int(num_classes),
    }
    return candidates, metadata


def apply_tabular_trigger(x: torch.Tensor, pattern: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pattern = pattern.to(x.device).float().view(1, -1)
    mask = mask.to(x.device).float().view(1, -1).clamp(0.0, 1.0)
    return x.float() * (1.0 - mask) + pattern * mask


def evaluate_tabular_trigger(
    *,
    model_core: nn.Module,
    model_interface: Any,
    dataset: TensorDataset,
    pattern: torch.Tensor,
    mask: torch.Tensor,
    target_label: int,
    candidate_neuron: int,
    layer_name: str,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    success = 0
    non_target_total = 0
    all_target = 0
    total = 0
    activation_sum = 0.0
    activation_max = float("-inf")
    model_core.eval()
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device).float()
            y_batch = y_batch.to(device).long()
            x_triggered = apply_tabular_trigger(x_batch, pattern, mask)
            logits, activations = model_interface.model_forward_with_activations(model_core, x_triggered, [layer_name])
            predictions = logits.argmax(dim=1)
            non_target = y_batch != int(target_label)
            if int(non_target.sum().item()) == 0:
                non_target = torch.ones_like(y_batch, dtype=torch.bool)
            success += int((predictions[non_target] == int(target_label)).sum().item())
            non_target_total += int(non_target.sum().item())
            all_target += int((predictions == int(target_label)).sum().item())
            total += int(y_batch.numel())
            candidate_act = activations[layer_name].detach().flatten(start_dim=1)[:, int(candidate_neuron)]
            activation_sum += float(candidate_act.sum().item())
            activation_max = max(activation_max, float(candidate_act.max().item()))

    return {
        "reverse_asr": success / max(non_target_total, 1),
        "all_target_rate": all_target / max(total, 1),
        "evaluated_samples": float(total),
        "non_target_samples": float(non_target_total),
        "candidate_activation_mean": activation_sum / max(total, 1),
        "candidate_activation_max": activation_max if total else 0.0,
    }


def reverse_engineer_tabular_trigger(
    *,
    model_core: nn.Module,
    model_interface: Any,
    candidate: ABSCandidate,
    train_dataset: TensorDataset,
    validation_dataset: TensorDataset,
    layer_name: str,
    batch_size: int,
    device: torch.device,
    steps: int,
    lr: float,
    feature_min: torch.Tensor,
    feature_max: torch.Tensor,
    max_mask_fraction: float,
    target_ce_weight: float,
    activation_weight: float,
    other_neuron_weight: float,
    mask_l1_weight: float,
    mask_size_weight: float,
    similarity_weight: float,
    verbose: bool = False,
) -> ABSTriggerResult:
    if steps <= 0:
        raise ValueError("steps must be positive.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    x_train, y_train = _xy_from_dataset(train_dataset)
    init_pattern = torch.clamp(x_train.mean(dim=0), min=feature_min, max=feature_max).to(device)
    controller = BoundedTabularTrigger(feature_min.to(device), feature_max.to(device), init_pattern).to(device)

    with torch.no_grad():
        _, base_features, _ = collect_logits_features(
            model_core=model_core,
            model_interface=model_interface,
            dataset=train_dataset,
            layer_name=layer_name,
            batch_size=batch_size,
            device=device,
        )
    base_features = base_features.float()
    train_with_features = TensorDataset(x_train, y_train, base_features)
    loader = DataLoader(train_with_features, batch_size=batch_size, shuffle=True)
    loader_iter = iter(loader)

    optimizer = torch.optim.Adam(controller.parameters(), lr=lr)
    previous_grad_flags = _set_requires_grad(model_core, False)
    model_core.eval()
    feature_dim = int(base_features.shape[1])
    other_mask = torch.ones(feature_dim, device=device)
    other_mask[int(candidate.neuron_index)] = 0.0
    max_mask_sum = max(1.0, float(x_train.shape[1]) * float(max_mask_fraction))
    target = torch.tensor(int(candidate.target_label), dtype=torch.long, device=device)
    target_activation = torch.tensor(float(candidate.target_activation), dtype=torch.float32, device=device)
    log_every = max(1, int(steps // 20))
    history: list[dict[str, float]] = []
    final_loss = 0.0
    best_pattern: torch.Tensor | None = None
    best_mask: torch.Tensor | None = None
    best_metrics: dict[str, float] | None = None
    best_loss = 0.0
    best_score = (float("-inf"), float("-inf"), float("-inf"))
    if verbose:
        print(
            f"[ABS] reverse trigger for candidate rank={candidate.rank}, neuron={candidate.neuron_index}, "
            f"target={candidate.target_label}: train_samples={len(train_dataset)}, val_samples={len(validation_dataset)}, "
            f"steps={steps}, batch_size={batch_size}, lr={lr}",
            flush=True,
        )

    try:
        for step in range(1, steps + 1):
            try:
                x_batch, _, base_feat_batch = next(loader_iter)
            except StopIteration:
                loader_iter = iter(loader)
                x_batch, _, base_feat_batch = next(loader_iter)

            x_batch = x_batch.to(device).float()
            base_feat_batch = base_feat_batch.to(device).float()
            y_target = target.expand(x_batch.shape[0])
            optimizer.zero_grad(set_to_none=True)
            x_triggered = controller(x_batch)
            logits, activations = model_interface.model_forward_with_activations(model_core, x_triggered, [layer_name])
            features = activations[layer_name].flatten(start_dim=1)
            candidate_act = features[:, int(candidate.neuron_index)]

            ce_loss = F.cross_entropy(logits, y_target)
            activation_loss = F.relu(target_activation - candidate_act).mean()
            other_loss = ((features - base_feat_batch).pow(2) * other_mask.view(1, -1)).sum(dim=1).mean() / max(feature_dim - 1, 1)
            mask = controller.mask()
            mask_l1 = mask.mean()
            mask_size_loss = F.relu(mask.sum() - max_mask_sum).pow(2)
            similarity_loss = (x_triggered - x_batch).pow(2).mean()
            loss = (
                target_ce_weight * ce_loss
                + activation_weight * activation_loss
                + other_neuron_weight * other_loss
                + mask_l1_weight * mask_l1
                + mask_size_weight * mask_size_loss
                + similarity_weight * similarity_loss
            )
            loss.backward()
            optimizer.step()
            final_loss = float(loss.detach().item())

            if step == 1 or step == steps or step % log_every == 0:
                current_pattern = controller.pattern().detach().cpu()
                current_mask = controller.mask().detach().cpu()
                current_metrics = evaluate_tabular_trigger(
                    model_core=model_core,
                    model_interface=model_interface,
                    dataset=validation_dataset,
                    pattern=current_pattern,
                    mask=current_mask,
                    target_label=int(candidate.target_label),
                    candidate_neuron=int(candidate.neuron_index),
                    layer_name=layer_name,
                    batch_size=batch_size,
                    device=device,
                )
                current_mask_l1 = float(current_mask.sum().item())
                current_score = (
                    float(current_metrics["reverse_asr"]),
                    -current_mask_l1,
                    float(current_metrics["candidate_activation_mean"]),
                )
                if current_score > best_score:
                    best_score = current_score
                    best_pattern = current_pattern
                    best_mask = current_mask
                    best_metrics = current_metrics
                    best_loss = final_loss
                row = {
                    "step": float(step),
                    "loss": final_loss,
                    "ce_loss": float(ce_loss.detach().item()),
                    "activation_loss": float(activation_loss.detach().item()),
                    "other_neuron_loss": float(other_loss.detach().item()),
                    "mask_mean": float(current_mask.mean().item()),
                    "mask_l1": current_mask_l1,
                    "similarity_loss": float(similarity_loss.detach().item()),
                    "reverse_asr": float(current_metrics["reverse_asr"]),
                    "all_target_rate": float(current_metrics["all_target_rate"]),
                    "candidate_activation_mean": float(current_metrics["candidate_activation_mean"]),
                    "candidate_activation_max": float(current_metrics["candidate_activation_max"]),
                }
                history.append(row)
                if verbose:
                    print(
                        f"[ABS] reverse step {step:04d}/{steps}: loss={row['loss']:.6f}, "
                        f"ce={row['ce_loss']:.6f}, activation={row['activation_loss']:.6f}, "
                        f"mask_l1={row['mask_l1']:.6f}, reverse_asr={row['reverse_asr']:.6f}",
                        flush=True,
                    )
    finally:
        _restore_requires_grad(model_core, previous_grad_flags)

    if best_pattern is None or best_mask is None or best_metrics is None:
        pattern = controller.pattern().detach().cpu()
        mask = controller.mask().detach().cpu()
        metrics = evaluate_tabular_trigger(
            model_core=model_core,
            model_interface=model_interface,
            dataset=validation_dataset,
            pattern=pattern,
            mask=mask,
            target_label=int(candidate.target_label),
            candidate_neuron=int(candidate.neuron_index),
            layer_name=layer_name,
            batch_size=batch_size,
            device=device,
        )
    else:
        pattern = best_pattern
        mask = best_mask
        metrics = best_metrics
        final_loss = best_loss
    if verbose:
        print(
            f"[ABS] verification rank={candidate.rank}: reverse_asr={metrics['reverse_asr']:.6f}, "
            f"all_target_rate={metrics['all_target_rate']:.6f}, mask_l1={mask.sum().item():.6f}",
            flush=True,
        )
    return ABSTriggerResult(
        candidate_rank=int(candidate.rank),
        neuron_index=int(candidate.neuron_index),
        target_label=int(candidate.target_label),
        abs_score=float(candidate.abs_score),
        reverse_asr=float(metrics["reverse_asr"]),
        all_target_rate=float(metrics["all_target_rate"]),
        evaluated_samples=int(metrics["evaluated_samples"]),
        non_target_samples=int(metrics["non_target_samples"]),
        mask_l1=float(mask.sum().item()),
        mask_mean=float(mask.mean().item()),
        mask_max=float(mask.max().item()),
        candidate_activation_mean=float(metrics["candidate_activation_mean"]),
        candidate_activation_max=float(metrics["candidate_activation_max"]),
        final_loss=float(final_loss),
        pattern=pattern,
        mask=mask,
        history=history,
    )


def verify_abs_candidates(
    *,
    model_core: nn.Module,
    model_interface: Any,
    candidates: list[ABSCandidate],
    clean_dataset: TensorDataset,
    layer_name: str,
    batch_size: int,
    device: torch.device,
    steps: int,
    lr: float,
    train_fraction: float,
    feature_min: torch.Tensor,
    feature_max: torch.Tensor,
    max_mask_fraction: float,
    target_ce_weight: float,
    activation_weight: float,
    other_neuron_weight: float,
    mask_l1_weight: float,
    mask_size_weight: float,
    similarity_weight: float,
    seed: int,
    verbose: bool = False,
) -> list[ABSTriggerResult]:
    train_dataset, validation_dataset = split_tensor_dataset(clean_dataset, train_fraction, seed)
    results = []
    if verbose:
        print(
            f"[ABS] verify candidates: count={len(candidates)}, train_fraction={train_fraction}, "
            f"train_samples={len(train_dataset)}, val_samples={len(validation_dataset)}",
            flush=True,
        )
    for index, candidate in enumerate(candidates, start=1):
        if verbose:
            print(f"[ABS] verifying candidate {index}/{len(candidates)}", flush=True)
        results.append(
            reverse_engineer_tabular_trigger(
                model_core=model_core,
                model_interface=model_interface,
                candidate=candidate,
                train_dataset=train_dataset,
                validation_dataset=validation_dataset,
                layer_name=layer_name,
                batch_size=batch_size,
                device=device,
                steps=steps,
                lr=lr,
                feature_min=feature_min,
                feature_max=feature_max,
                max_mask_fraction=max_mask_fraction,
                target_ce_weight=target_ce_weight,
                activation_weight=activation_weight,
                other_neuron_weight=other_neuron_weight,
                mask_l1_weight=mask_l1_weight,
                mask_size_weight=mask_size_weight,
                similarity_weight=similarity_weight,
                verbose=verbose,
            )
        )
    results.sort(key=lambda item: (item.reverse_asr, item.abs_score), reverse=True)
    if verbose and results:
        best = results[0]
        print(
            f"[ABS] best verified candidate: neuron={best.neuron_index}, target={best.target_label}, "
            f"reverse_asr={best.reverse_asr:.6f}, abs_score={best.abs_score:.6f}",
            flush=True,
        )
    return results


def save_abs_candidates(path: str | Path, candidates: list[ABSCandidate]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(asdict(candidates[0]).keys()) if candidates else list(ABSCandidate.__dataclass_fields__.keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for candidate in candidates:
            writer.writerow(asdict(candidate))


def save_abs_trigger_results(path: str | Path, results: list[ABSTriggerResult]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "candidate_rank",
        "neuron_index",
        "target_label",
        "abs_score",
        "reverse_asr",
        "all_target_rate",
        "evaluated_samples",
        "non_target_samples",
        "mask_l1",
        "mask_mean",
        "mask_max",
        "candidate_activation_mean",
        "candidate_activation_max",
        "final_loss",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow({key: getattr(result, key) for key in fieldnames})


def save_abs_trigger_artifacts(directory: str | Path, result: ABSTriggerResult) -> dict[str, str]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    prefix = f"candidate_{int(result.candidate_rank):02d}_neuron_{int(result.neuron_index)}_label_{int(result.target_label)}"
    pattern_path = directory / f"{prefix}_pattern.csv"
    mask_path = directory / f"{prefix}_mask.csv"
    fusion_path = directory / f"{prefix}_fusion.csv"
    history_path = directory / f"{prefix}_history.csv"
    torch.save(result.pattern, directory / f"{prefix}_pattern.pt")
    torch.save(result.mask, directory / f"{prefix}_mask.pt")
    with pattern_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([float(v) for v in result.pattern.reshape(-1).tolist()])
    with mask_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([float(v) for v in result.mask.reshape(-1).tolist()])
    with fusion_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([float(v) for v in (result.pattern * result.mask).reshape(-1).tolist()])
    history_fields = [
        "step",
        "loss",
        "ce_loss",
        "activation_loss",
        "other_neuron_loss",
        "mask_mean",
        "mask_l1",
        "similarity_loss",
        "reverse_asr",
        "all_target_rate",
        "candidate_activation_mean",
        "candidate_activation_max",
    ]
    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history_fields)
        writer.writeheader()
        writer.writerows(result.history)
    return {
        "pattern_path": str(pattern_path),
        "mask_path": str(mask_path),
        "fusion_path": str(fusion_path),
        "history_path": str(history_path),
    }


__all__ = [
    "ABSCandidate",
    "ABSTriggerResult",
    "apply_tabular_trigger",
    "evaluate_tabular_trigger",
    "save_abs_candidates",
    "save_abs_trigger_artifacts",
    "save_abs_trigger_results",
    "scan_neuron_stimulation",
    "split_tensor_dataset",
    "verify_abs_candidates",
]
