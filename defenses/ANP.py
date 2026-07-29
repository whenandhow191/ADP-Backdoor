from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class ANPResult:
    mask_values: torch.Tensor
    history: list[dict[str, float]]
    layer_name: str
    activation_dim: int
    mask_scope: str
    network_mask_values: list[dict[str, Any]]


class RepresentationMask(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.mask = nn.Parameter(torch.ones(dim))
        self.noise = nn.Parameter(torch.zeros(dim))

    def reset_noise(self, eps: float, rand_init: bool = True) -> None:
        with torch.no_grad():
            if rand_init and eps > 0.0:
                self.noise.uniform_(-eps, eps)
            else:
                self.noise.zero_()

    def clip_mask(self) -> None:
        with torch.no_grad():
            self.mask.clamp_(0.0, 1.0)

    def clip_noise(self, eps: float) -> None:
        with torch.no_grad():
            self.noise.clamp_(-eps, eps)

    def forward(self, features: torch.Tensor, include_noise: bool = False) -> torch.Tensor:
        coeff = self.mask
        if include_noise:
            coeff = coeff + self.noise
        return features * coeff.view(1, -1)


class LinearOutputMaskController(nn.Module):
    def __init__(self, model_core: nn.Module, exclude_modules: list[nn.Module] | tuple[nn.Module, ...] = ()):
        super().__init__()
        excluded = {id(module) for module in exclude_modules}
        self.layer_names: list[str] = []
        self.target_modules: list[nn.Linear] = []
        self.masks = nn.ParameterList()
        self._handles: list[Any] = []
        for name, module in model_core.named_modules():
            if isinstance(module, nn.Linear) and id(module) not in excluded:
                self.layer_names.append(name or f"linear_{len(self.layer_names)}")
                self.target_modules.append(module)
                self.masks.append(nn.Parameter(torch.ones(int(module.out_features))))

    def has_masks(self) -> bool:
        return len(self.masks) > 0

    def register_hooks(self) -> None:
        self.remove_hooks()
        for index, module in enumerate(self.target_modules):
            self._handles.append(module.register_forward_hook(self._make_hook(index)))

    def remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def _make_hook(self, index: int):
        def hook(_module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor):
            if not torch.is_tensor(output):
                return output
            mask = self.masks[index]
            if output.shape[-1] != mask.numel():
                return output
            view_shape = [1] * output.dim()
            view_shape[-1] = mask.numel()
            return output * mask.view(*view_shape)

        return hook

    def clip_masks(self) -> None:
        with torch.no_grad():
            for mask in self.masks:
                mask.clamp_(0.0, 1.0)

    def summary(self) -> dict[str, float]:
        if len(self.masks) == 0:
            return {"min": 1.0, "mean": 1.0, "max": 1.0}
        values = torch.cat([mask.detach().cpu().flatten() for mask in self.masks])
        return {
            "min": float(values.min().item()),
            "mean": float(values.mean().item()),
            "max": float(values.max().item()),
        }

    def records(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for layer_name, mask in zip(self.layer_names, self.masks):
            for neuron_index, value in enumerate(mask.detach().cpu().reshape(-1).tolist()):
                rows.append(
                    {
                        "layer_name": layer_name,
                        "neuron_index": int(neuron_index),
                        "mask_value": float(value),
                    }
                )
        return rows


class WeightBiasPerturbation:
    def __init__(self, model_core: nn.Module):
        self.named_parameters: list[tuple[str, nn.Parameter]] = []
        for module_name, module in model_core.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            for local_name in ("weight", "bias"):
                parameter = getattr(module, local_name, None)
                if parameter is None or not parameter.is_floating_point():
                    continue
                name = f"{module_name}.{local_name}" if module_name else local_name
                self.named_parameters.append((name, parameter))
        self.noises = [torch.zeros_like(parameter, memory_format=torch.preserve_format) for _, parameter in self.named_parameters]
        self._applied = False

    def parameters(self) -> list[nn.Parameter]:
        return [parameter for _, parameter in self.named_parameters]

    def reset(self, eps: float, rand_init: bool = True) -> None:
        with torch.no_grad():
            for noise in self.noises:
                if rand_init and eps > 0.0:
                    noise.uniform_(-eps, eps)
                else:
                    noise.zero_()

    def apply(self) -> None:
        if self._applied:
            return
        with torch.no_grad():
            for (_, parameter), noise in zip(self.named_parameters, self.noises):
                parameter.add_(noise)
        self._applied = True

    def restore(self) -> None:
        if not self._applied:
            return
        with torch.no_grad():
            for (_, parameter), noise in zip(self.named_parameters, self.noises):
                parameter.sub_(noise)
        self._applied = False

    def step_from_grads(self, step_size: float, eps: float) -> None:
        if step_size <= 0.0 or eps <= 0.0:
            return
        with torch.no_grad():
            for (_, parameter), noise in zip(self.named_parameters, self.noises):
                if parameter.grad is None:
                    continue
                noise.add_(step_size * torch.sign(parameter.grad))
                noise.clamp_(-eps, eps)

    def max_abs(self) -> float:
        if not self.noises:
            return 0.0
        return max(float(noise.detach().abs().max().item()) for noise in self.noises)


def _batch_to_model_input(batch: list[torch.Tensor] | tuple[torch.Tensor, ...], device: torch.device):
    if len(batch) == 2:
        x, y = batch
        return x.to(device), y.to(device)
    if len(batch) == 3:
        x_cat, x_num, y = batch
        return (x_cat.to(device), x_num.to(device)), y.to(device)
    raise ValueError(f"Unsupported TensorDataset batch with {len(batch)} tensors.")


def _masked_logits(
    model_core: nn.Module,
    model_interface: Any,
    head: nn.Linear,
    controller: RepresentationMask,
    x_model,
    layer_name: str,
    include_noise: bool,
    detach_features: bool = False,
) -> torch.Tensor:
    _, activations = model_interface.model_forward_with_activations(model_core, x_model, [layer_name])
    features = activations[layer_name].flatten(start_dim=1)
    if detach_features:
        features = features.detach()
    if features.shape[1] != controller.mask.numel():
        raise ValueError(
            f"ANP feature dimension mismatch: layer {layer_name!r} produced {features.shape[1]} "
            f"features, but classifier input has {controller.mask.numel()}."
        )
    return head(controller(features, include_noise=include_noise))


def _sign_grad(parameters: list[nn.Parameter]) -> None:
    for param in parameters:
        if param.grad is not None:
            param.grad.data = torch.sign(param.grad.data)


def _set_requires_grad(module: nn.Module, enabled: bool) -> None:
    for param in module.parameters():
        param.requires_grad_(enabled)


def _zero_grads(parameters: list[nn.Parameter]) -> None:
    for param in parameters:
        param.grad = None


def optimize_adversarial_neuron_masks(
    *,
    model_core: nn.Module,
    model_interface: Any,
    head: nn.Linear,
    clean_dataset: TensorDataset,
    layer_name: str,
    batch_size: int,
    device: torch.device,
    epochs: int,
    lr: float,
    momentum: float,
    anp_eps: float,
    anp_steps: int,
    anp_alpha: float,
    verbose: bool = False,
) -> ANPResult:
    if not isinstance(head, nn.Linear):
        raise TypeError("ANP expects a Linear classifier head.")
    if epochs <= 0:
        raise ValueError("epochs must be positive.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if anp_steps <= 0:
        raise ValueError("anp_steps must be positive.")

    model_core.eval()
    head.eval()
    _set_requires_grad(model_core, False)
    _set_requires_grad(head, False)

    activation_dim = int(head.weight.shape[1])
    controller = RepresentationMask(activation_dim).to(device)
    network_controller = LinearOutputMaskController(model_core, exclude_modules=[head]).to(device)
    perturbation = WeightBiasPerturbation(model_core)
    criterion = nn.CrossEntropyLoss()
    mask_parameters = [controller.mask, *list(network_controller.parameters())]
    mask_optimizer = torch.optim.SGD(mask_parameters, lr=lr, momentum=momentum)
    perturb_step_size = max(anp_eps, 0.0) / max(anp_steps, 1)
    loader = DataLoader(clean_dataset, batch_size=batch_size, shuffle=True)
    history: list[dict[str, float]] = []
    if verbose:
        print(
            f"[ANP] optimize masks: samples={len(clean_dataset)}, activation_dim={activation_dim}, "
            f"network_masked_linear_layers={len(network_controller.layer_names)}, epochs={epochs}, "
            f"batch_size={batch_size}, lr={lr}, eps={anp_eps}, steps={anp_steps}, alpha={anp_alpha}",
            flush=True,
        )

    network_controller.register_hooks()
    try:
        for epoch in range(1, epochs + 1):
            total_loss = 0.0
            total_clean_loss = 0.0
            total_robust_loss = 0.0
            total_correct = 0
            total = 0
            max_perturbation = 0.0

            for batch in loader:
                x_model, y = _batch_to_model_input(batch, device)
                batch_size_actual = int(y.shape[0])

                if anp_eps > 0.0 and perturbation.parameters():
                    perturbation.reset(anp_eps, rand_init=True)
                    _set_requires_grad(model_core, True)
                    _set_requires_grad(head, True)
                    for _ in range(anp_steps):
                        mask_optimizer.zero_grad(set_to_none=True)
                        _zero_grads(perturbation.parameters())
                        perturbation.apply()
                        logits_noise = _masked_logits(
                            model_core,
                            model_interface,
                            head,
                            controller,
                            x_model,
                            layer_name,
                            include_noise=False,
                        )
                        loss_noise = criterion(logits_noise, y)
                        loss_noise.backward()
                        perturbation.restore()
                        perturbation.step_from_grads(perturb_step_size, anp_eps)
                    _zero_grads(perturbation.parameters())
                    mask_optimizer.zero_grad(set_to_none=True)
                    _set_requires_grad(model_core, False)
                    _set_requires_grad(head, False)
                    max_perturbation = max(max_perturbation, perturbation.max_abs())
                else:
                    perturbation.reset(0.0, rand_init=False)

                mask_optimizer.zero_grad(set_to_none=True)
                logits_clean = _masked_logits(
                    model_core,
                    model_interface,
                    head,
                    controller,
                    x_model,
                    layer_name,
                    include_noise=False,
                )
                loss_clean = criterion(logits_clean, y)
                predictions = logits_clean.argmax(dim=1)
                if anp_eps > 0.0 and perturbation.parameters():
                    (anp_alpha * loss_clean).backward()
                    perturbation.apply()
                    logits_robust = _masked_logits(
                        model_core,
                        model_interface,
                        head,
                        controller,
                        x_model,
                        layer_name,
                        include_noise=False,
                    )
                    loss_robust = criterion(logits_robust, y)
                    ((1.0 - anp_alpha) * loss_robust).backward()
                    perturbation.restore()
                    loss = anp_alpha * loss_clean + (1.0 - anp_alpha) * loss_robust
                else:
                    loss_robust = torch.zeros((), dtype=loss_clean.dtype, device=loss_clean.device)
                    loss = loss_clean
                    loss.backward()

                mask_optimizer.step()
                controller.clip_mask()
                network_controller.clip_masks()

                total_correct += int((predictions == y).sum().item())
                total += batch_size_actual
                total_loss += float(loss.detach().item()) * batch_size_actual
                total_clean_loss += float(loss_clean.detach().item()) * batch_size_actual
                total_robust_loss += float(loss_robust.detach().item()) * batch_size_actual

            mask_values = controller.mask.detach().cpu()
            network_summary = network_controller.summary()
            row = {
                "epoch": float(epoch),
                "loss": total_loss / max(total, 1),
                "clean_loss": total_clean_loss / max(total, 1),
                "robust_loss": total_robust_loss / max(total, 1),
                "clean_accuracy": total_correct / max(total, 1),
                "mask_min": float(mask_values.min().item()),
                "mask_mean": float(mask_values.mean().item()),
                "mask_max": float(mask_values.max().item()),
                "network_mask_min": network_summary["min"],
                "network_mask_mean": network_summary["mean"],
                "network_mask_max": network_summary["max"],
                "weight_bias_perturbation_linf": float(max_perturbation),
            }
            history.append(row)
            if verbose:
                print(
                    f"[ANP] epoch {epoch:03d}/{epochs}: loss={row['loss']:.6f}, "
                    f"clean_acc={row['clean_accuracy']:.6f}, mask_min={row['mask_min']:.6f}, "
                    f"mask_mean={row['mask_mean']:.6f}, network_mask_mean={row['network_mask_mean']:.6f}",
                    flush=True,
                )
    finally:
        perturbation.restore()
        network_controller.remove_hooks()
        _set_requires_grad(model_core, True)
        _set_requires_grad(head, True)

    if verbose:
        print("[ANP] mask optimization finished.", flush=True)
    return ANPResult(
        mask_values=controller.mask.detach().cpu(),
        history=history,
        layer_name=layer_name,
        activation_dim=activation_dim,
        mask_scope="full_network_linear_outputs_plus_prunable_representation",
        network_mask_values=network_controller.records(),
    )


def save_anp_mask_values(path: str | Path, mask_values: torch.Tensor, *, layer_name: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    values = mask_values.detach().cpu().numpy().reshape(-1)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "layer_name", "neuron_index", "mask_value"])
        for idx, value in enumerate(values):
            writer.writerow([idx, layer_name, idx, float(value)])


def save_anp_history(path: str | Path, history: list[dict[str, float]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "epoch",
        "loss",
        "clean_loss",
        "robust_loss",
        "clean_accuracy",
        "mask_min",
        "mask_mean",
        "mask_max",
        "network_mask_min",
        "network_mask_mean",
        "network_mask_max",
        "weight_bias_perturbation_linf",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def save_anp_network_mask_values(path: str | Path, records: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["layer_name", "neuron_index", "mask_value"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def summarize_mask_values(mask_values: torch.Tensor) -> dict[str, float]:
    values = mask_values.detach().cpu().float()
    return {
        "min": float(values.min().item()),
        "mean": float(values.mean().item()),
        "median": float(values.median().item()),
        "max": float(values.max().item()),
        "std": float(values.std(unbiased=False).item()),
    }


def mask_values_to_sorted_indices(mask_values: torch.Tensor) -> torch.Tensor:
    return torch.argsort(mask_values.detach().cpu().float())
