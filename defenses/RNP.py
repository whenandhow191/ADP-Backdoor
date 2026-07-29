from __future__ import annotations

import copy
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from defenses.ANP import (
    LinearOutputMaskController,
    RepresentationMask,
    _batch_to_model_input,
    _masked_logits,
    _set_requires_grad,
    mask_values_to_sorted_indices,
    summarize_mask_values,
)


@dataclass
class RNPResult:
    mask_values: torch.Tensor
    network_mask_values: list[dict[str, Any]]
    unlearn_history: list[dict[str, float]]
    recover_history: list[dict[str, float]]
    layer_name: str
    activation_dim: int
    mask_scope: str
    stopped_unlearning_epoch: int


def core_classifier_head(model_core: nn.Module) -> tuple[str, nn.Linear]:
    if hasattr(model_core, "core") and hasattr(model_core.core, "to_logits"):
        head = list(model_core.core.to_logits)[-1]
        if isinstance(head, nn.Linear):
            return "ftt.core.to_logits[-1]", head

    if hasattr(model_core, "network") and hasattr(model_core.network, "tabnet"):
        head = model_core.network.tabnet.final_mapping
        if isinstance(head, nn.Linear):
            return "tabnet.network.tabnet.final_mapping", head

    if hasattr(model_core, "core") and hasattr(model_core.core, "mlpfory"):
        first_linear = next((m for m in model_core.core.mlpfory.modules() if isinstance(m, nn.Linear)), None)
        if first_linear is not None:
            return "saint.core.mlpfory.first_linear", first_linear

    linear_layers = [(name, module) for name, module in model_core.named_modules() if isinstance(module, nn.Linear)]
    if linear_layers:
        name, module = linear_layers[-1]
        return name or "linear", module

    raise ValueError("Could not locate a Linear classifier head in the model core for RNP.")


def clone_core_for_rnp(model_core: nn.Module, device: torch.device) -> nn.Module:
    cloned = copy.deepcopy(model_core)
    cloned.to(device)
    return cloned


def unlearn_model_core(
    *,
    model_core: nn.Module,
    model_interface: Any,
    clean_dataset: TensorDataset,
    batch_size: int,
    device: torch.device,
    epochs: int,
    lr: float,
    momentum: float,
    weight_decay: float,
    clean_threshold: float,
    grad_clip: float,
    verbose: bool = False,
) -> tuple[nn.Module, list[dict[str, float]], int]:
    if epochs <= 0:
        raise ValueError("epochs must be positive.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    model_core.train()
    _set_requires_grad(model_core, True)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model_core.parameters(),
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
    )
    loader = DataLoader(clean_dataset, batch_size=batch_size, shuffle=True)
    history: list[dict[str, float]] = []
    stopped_epoch = epochs
    if verbose:
        print(
            f"[RNP] unlearning: samples={len(clean_dataset)}, epochs={epochs}, batch_size={batch_size}, "
            f"lr={lr}, momentum={momentum}, weight_decay={weight_decay}, clean_threshold={clean_threshold}",
            flush=True,
        )

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        total_correct = 0
        total = 0
        model_core.train()

        for batch in loader:
            x_model, y = _batch_to_model_input(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model_interface.model_logits(model_core, x_model)
            loss = criterion(logits, y)
            predictions = logits.argmax(dim=1)
            total_correct += int((predictions == y).sum().item())
            total += int(y.numel())
            total_loss += float(loss.detach().item()) * int(y.numel())

            (-loss).backward()
            if grad_clip > 0.0:
                nn.utils.clip_grad_norm_(model_core.parameters(), max_norm=grad_clip, norm_type=2)
            optimizer.step()

        accuracy = total_correct / max(total, 1)
        row = {
            "epoch": float(epoch),
            "loss": total_loss / max(total, 1),
            "clean_accuracy": accuracy,
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)
        if verbose:
            print(
                f"[RNP] unlearn epoch {epoch:03d}/{epochs}: loss={row['loss']:.6f}, "
                f"clean_acc={row['clean_accuracy']:.6f}",
                flush=True,
            )
        if accuracy <= clean_threshold:
            stopped_epoch = epoch
            if verbose:
                print(
                    f"[RNP] unlearning stopped at epoch {epoch}: clean_acc={accuracy:.6f} <= threshold={clean_threshold:.6f}",
                    flush=True,
                )
            break

    return model_core, history, stopped_epoch


def recover_rnp_masks(
    *,
    unlearned_core: nn.Module,
    model_interface: Any,
    head: nn.Linear,
    clean_dataset: TensorDataset,
    layer_name: str,
    batch_size: int,
    device: torch.device,
    epochs: int,
    lr: float,
    momentum: float,
    alpha: float,
    verbose: bool = False,
) -> tuple[torch.Tensor, list[dict[str, float]], list[dict[str, Any]]]:
    if epochs <= 0:
        raise ValueError("epochs must be positive.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    unlearned_core.eval()
    head.eval()
    _set_requires_grad(unlearned_core, False)
    _set_requires_grad(head, False)

    activation_dim = int(head.weight.shape[1])
    controller = RepresentationMask(activation_dim).to(device)
    network_controller = LinearOutputMaskController(unlearned_core, exclude_modules=[head]).to(device)
    criterion = nn.CrossEntropyLoss()
    mask_parameters = [controller.mask, *list(network_controller.parameters())]
    optimizer = torch.optim.SGD(mask_parameters, lr=lr, momentum=momentum)
    loader = DataLoader(clean_dataset, batch_size=batch_size, shuffle=True)
    history: list[dict[str, float]] = []
    if verbose:
        print(
            f"[RNP] recovering masks: samples={len(clean_dataset)}, activation_dim={activation_dim}, "
            f"network_masked_linear_layers={len(network_controller.layer_names)}, epochs={epochs}, "
            f"batch_size={batch_size}, lr={lr}, momentum={momentum}, alpha={alpha}",
            flush=True,
        )

    network_controller.register_hooks()
    try:
        for epoch in range(1, epochs + 1):
            total_loss = 0.0
            total_correct = 0
            total = 0
            for batch in loader:
                x_model, y = _batch_to_model_input(batch, device)
                optimizer.zero_grad(set_to_none=True)
                logits = _masked_logits(
                    unlearned_core,
                    model_interface,
                    head,
                    controller,
                    x_model,
                    layer_name,
                    include_noise=False,
                )
                loss = alpha * criterion(logits, y)
                predictions = logits.argmax(dim=1)
                total_correct += int((predictions == y).sum().item())
                total += int(y.numel())
                total_loss += float(loss.detach().item()) * int(y.numel())

                loss.backward()
                optimizer.step()
                controller.clip_mask()
                network_controller.clip_masks()

            values = controller.mask.detach().cpu()
            network_summary = network_controller.summary()
            row = {
                "epoch": float(epoch),
                "loss": total_loss / max(total, 1),
                "clean_accuracy": total_correct / max(total, 1),
                "mask_min": float(values.min().item()),
                "mask_mean": float(values.mean().item()),
                "mask_max": float(values.max().item()),
                "network_mask_min": network_summary["min"],
                "network_mask_mean": network_summary["mean"],
                "network_mask_max": network_summary["max"],
            }
            history.append(row)
            if verbose:
                print(
                    f"[RNP] recover epoch {epoch:03d}/{epochs}: loss={row['loss']:.6f}, "
                    f"clean_acc={row['clean_accuracy']:.6f}, mask_min={row['mask_min']:.6f}, "
                    f"mask_mean={row['mask_mean']:.6f}, network_mask_mean={row['network_mask_mean']:.6f}",
                    flush=True,
                )
    finally:
        network_controller.remove_hooks()

    return controller.mask.detach().cpu(), history, network_controller.records()


def reconstructive_neuron_pruning_scores(
    *,
    model_core: nn.Module,
    model_interface: Any,
    clean_dataset: TensorDataset,
    layer_name: str,
    batch_size: int,
    device: torch.device,
    unlearning_epochs: int,
    unlearning_lr: float,
    unlearning_momentum: float,
    unlearning_weight_decay: float,
    clean_threshold: float,
    grad_clip: float,
    recovering_epochs: int,
    recovering_lr: float,
    recovering_momentum: float,
    alpha: float,
    verbose: bool = False,
) -> RNPResult:
    unlearned_core = clone_core_for_rnp(model_core, device)
    unlearned_core, unlearn_history, stopped_epoch = unlearn_model_core(
        model_core=unlearned_core,
        model_interface=model_interface,
        clean_dataset=clean_dataset,
        batch_size=batch_size,
        device=device,
        epochs=unlearning_epochs,
        lr=unlearning_lr,
        momentum=unlearning_momentum,
        weight_decay=unlearning_weight_decay,
        clean_threshold=clean_threshold,
        grad_clip=grad_clip,
        verbose=verbose,
    )
    _, unlearned_head = core_classifier_head(unlearned_core)
    mask_values, recover_history, network_mask_values = recover_rnp_masks(
        unlearned_core=unlearned_core,
        model_interface=model_interface,
        head=unlearned_head,
        clean_dataset=clean_dataset,
        layer_name=layer_name,
        batch_size=batch_size,
        device=device,
        epochs=recovering_epochs,
        lr=recovering_lr,
        momentum=recovering_momentum,
        alpha=alpha,
        verbose=verbose,
    )
    if verbose:
        print("[RNP] scoring finished.", flush=True)
    return RNPResult(
        mask_values=mask_values,
        network_mask_values=network_mask_values,
        unlearn_history=unlearn_history,
        recover_history=recover_history,
        layer_name=layer_name,
        activation_dim=int(mask_values.numel()),
        mask_scope="full_network_linear_outputs_plus_prunable_representation",
        stopped_unlearning_epoch=int(stopped_epoch),
    )


def save_rnp_mask_values(path: str | Path, mask_values: torch.Tensor, *, layer_name: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    values = mask_values.detach().cpu().numpy().reshape(-1)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "layer_name", "neuron_index", "mask_value"])
        for idx, value in enumerate(values):
            writer.writerow([idx, layer_name, idx, float(value)])


def save_rnp_history(path: str | Path, history: list[dict[str, float]], fieldnames: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def save_rnp_network_mask_values(path: str | Path, records: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["layer_name", "neuron_index", "mask_value"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


__all__ = [
    "RNPResult",
    "core_classifier_head",
    "mask_values_to_sorted_indices",
    "reconstructive_neuron_pruning_scores",
    "save_rnp_history",
    "save_rnp_mask_values",
    "save_rnp_network_mask_values",
    "summarize_mask_values",
]
