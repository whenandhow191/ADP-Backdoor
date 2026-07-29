from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


LogitsFn = Callable[[nn.Module, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class StripScores:
    indices: np.ndarray
    labels: np.ndarray
    entropy: np.ndarray
    prediction: np.ndarray
    confidence: np.ndarray
    perturbed_confidence: np.ndarray


def tensor_dataset_to_xy(dataset: TensorDataset) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(dataset, TensorDataset):
        raise TypeError("STRIP expects a torch.utils.data.TensorDataset.")
    if len(dataset.tensors) != 2:
        raise ValueError("STRIP expects TensorDataset(X, y) in full feature space.")
    x, y = dataset.tensors
    return x.detach().cpu().float(), y.detach().cpu().long()


def _clean_tensor(x: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(x.float(), nan=0.0, posinf=1e6, neginf=-1e6)


def sanitize_tabular_features(
    x: torch.Tensor,
    categorical_indices: Sequence[int] | None = None,
    categorical_cardinalities: Sequence[int] | None = None,
) -> torch.Tensor:
    x = _clean_tensor(x)
    if not categorical_indices:
        return x

    for pos, feature_idx in enumerate(categorical_indices):
        if feature_idx < 0 or feature_idx >= x.shape[1]:
            continue
        x[:, feature_idx] = x[:, feature_idx].round()
        if categorical_cardinalities and pos < len(categorical_cardinalities):
            cardinality = int(categorical_cardinalities[pos])
            if cardinality > 0:
                x[:, feature_idx].clamp_(0, cardinality - 1)
    return x


def make_tabular_perturbations(
    x: torch.Tensor,
    reference_x: torch.Tensor,
    n_perturbations: int,
    *,
    generator: torch.Generator,
    mix_mode: str,
    replace_fraction: float,
    blend_alpha: float,
    categorical_indices: Sequence[int] | None = None,
    categorical_cardinalities: Sequence[int] | None = None,
) -> torch.Tensor:
    if n_perturbations <= 0:
        raise ValueError("n_perturbations must be positive.")
    if reference_x.ndim != 2:
        raise ValueError("reference_x must be a 2D tensor.")

    x = _clean_tensor(x.detach().cpu())
    reference_x = _clean_tensor(reference_x.detach().cpu())
    if x.shape[1] != reference_x.shape[1]:
        raise ValueError(f"Feature dimension mismatch: {x.shape[1]} != {reference_x.shape[1]}.")

    batch_size, feature_dim = x.shape
    ref_indices = torch.randint(reference_x.shape[0], (batch_size, n_perturbations), generator=generator)
    overlays = reference_x[ref_indices]
    base = x.unsqueeze(1).expand(batch_size, n_perturbations, feature_dim)

    if mix_mode == "replace":
        if replace_fraction <= 0.0:
            mixed = base.clone()
        elif replace_fraction >= 1.0:
            mixed = overlays.clone()
        else:
            mask = torch.rand((batch_size, n_perturbations, feature_dim), generator=generator) < replace_fraction
            mixed = torch.where(mask, overlays, base)
    elif mix_mode == "blend":
        alpha = float(np.clip(blend_alpha, 0.0, 1.0))
        mixed = (1.0 - alpha) * base + alpha * overlays
    else:
        raise ValueError(f"Unsupported STRIP mix_mode={mix_mode!r}.")

    mixed = mixed.reshape(batch_size * n_perturbations, feature_dim).contiguous()
    return sanitize_tabular_features(mixed, categorical_indices, categorical_cardinalities)


@torch.no_grad()
def predict_probabilities(
    model: nn.Module,
    x: torch.Tensor,
    *,
    logits_fn: LogitsFn,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    model.eval()
    probs: list[torch.Tensor] = []
    for start in range(0, x.shape[0], batch_size):
        chunk = x[start : start + batch_size].to(device)
        logits = logits_fn(model, chunk)
        probs.append(torch.softmax(logits.float(), dim=1).detach().cpu())
    if not probs:
        return torch.empty(0, 0, dtype=torch.float32)
    return torch.cat(probs, dim=0)


def entropy_from_probabilities(probs: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    if probs.ndim != 2:
        raise ValueError("probs must have shape [N, C].")
    safe_probs = probs.clamp_min(1e-12)
    entropy = -(safe_probs * safe_probs.log()).sum(dim=1)
    if normalize and probs.shape[1] > 1:
        entropy = entropy / math.log(probs.shape[1])
    return entropy


def compute_strip_scores(
    model: nn.Module,
    dataset: TensorDataset,
    reference_dataset: TensorDataset,
    *,
    logits_fn: LogitsFn,
    sample_batch_size: int,
    perturb_batch_size: int,
    device: torch.device,
    n_perturbations: int,
    mix_mode: str = "blend",
    replace_fraction: float = 0.5,
    blend_alpha: float = 0.5,
    seed: int = 0,
    categorical_indices: Sequence[int] | None = None,
    categorical_cardinalities: Sequence[int] | None = None,
    normalize_entropy: bool = True,
) -> StripScores:
    x_reference, _ = tensor_dataset_to_xy(reference_dataset)
    if len(x_reference) == 0:
        raise ValueError("reference_dataset is empty.")

    loader = DataLoader(dataset, batch_size=sample_batch_size, shuffle=False)
    generator = torch.Generator().manual_seed(int(seed))

    all_indices: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_entropy: list[np.ndarray] = []
    all_prediction: list[np.ndarray] = []
    all_confidence: list[np.ndarray] = []
    all_perturbed_confidence: list[np.ndarray] = []

    offset = 0
    for x_batch, y_batch in loader:
        x_batch = _clean_tensor(x_batch.detach().cpu())
        current_batch = int(x_batch.shape[0])

        original_probs = predict_probabilities(
            model,
            x_batch,
            logits_fn=logits_fn,
            batch_size=sample_batch_size,
            device=device,
        )
        confidence, prediction = original_probs.max(dim=1)

        perturbed_x = make_tabular_perturbations(
            x_batch,
            x_reference,
            n_perturbations,
            generator=generator,
            mix_mode=mix_mode,
            replace_fraction=replace_fraction,
            blend_alpha=blend_alpha,
            categorical_indices=categorical_indices,
            categorical_cardinalities=categorical_cardinalities,
        )
        perturbed_probs = predict_probabilities(
            model,
            perturbed_x,
            logits_fn=logits_fn,
            batch_size=perturb_batch_size,
            device=device,
        ).reshape(current_batch, n_perturbations, -1)
        perturbed_entropy = entropy_from_probabilities(
            perturbed_probs.reshape(current_batch * n_perturbations, -1),
            normalize=normalize_entropy,
        ).reshape(current_batch, n_perturbations)
        perturbed_confidence = perturbed_probs.max(dim=2).values.mean(dim=1)

        all_indices.append(np.arange(offset, offset + current_batch, dtype=np.int64))
        all_labels.append(y_batch.detach().cpu().long().numpy())
        all_entropy.append(perturbed_entropy.mean(dim=1).numpy())
        all_prediction.append(prediction.detach().cpu().long().numpy())
        all_confidence.append(confidence.detach().cpu().numpy())
        all_perturbed_confidence.append(perturbed_confidence.detach().cpu().numpy())
        offset += current_batch

    return StripScores(
        indices=np.concatenate(all_indices) if all_indices else np.empty(0, dtype=np.int64),
        labels=np.concatenate(all_labels) if all_labels else np.empty(0, dtype=np.int64),
        entropy=np.concatenate(all_entropy) if all_entropy else np.empty(0, dtype=np.float64),
        prediction=np.concatenate(all_prediction) if all_prediction else np.empty(0, dtype=np.int64),
        confidence=np.concatenate(all_confidence) if all_confidence else np.empty(0, dtype=np.float64),
        perturbed_confidence=np.concatenate(all_perturbed_confidence)
        if all_perturbed_confidence
        else np.empty(0, dtype=np.float64),
    )


def calibrate_entropy_threshold(clean_entropy: np.ndarray, false_rejection_rate: float) -> float:
    if clean_entropy.size == 0:
        raise ValueError("Cannot calibrate STRIP threshold with no clean entropy scores.")
    false_rejection_rate = float(np.clip(false_rejection_rate, 0.0, 1.0))
    return float(np.quantile(clean_entropy, false_rejection_rate))


def select_low_entropy_indices(
    scores: StripScores,
    threshold: float,
) -> list[int]:
    candidate_positions = np.where(scores.entropy <= threshold)[0]
    selected = scores.indices[candidate_positions].astype(np.int64)
    return sorted(set(int(idx) for idx in selected.tolist()))


def rejection_rate(scores: StripScores, threshold: float) -> float:
    if scores.entropy.size == 0:
        return 0.0
    return float(np.mean(scores.entropy <= threshold))


def save_strip_scores_csv(
    path: str | Path,
    scores: StripScores,
    *,
    threshold: float | None = None,
    rejected_indices: Sequence[int] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rejected = set(int(idx) for idx in rejected_indices) if rejected_indices is not None else set()
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "index",
                "label",
                "prediction",
                "confidence",
                "strip_entropy",
                "perturbed_confidence",
                "threshold",
                "is_rejected",
            ]
        )
        for row_idx in range(scores.indices.shape[0]):
            index = int(scores.indices[row_idx])
            writer.writerow(
                [
                    index,
                    int(scores.labels[row_idx]),
                    int(scores.prediction[row_idx]),
                    float(scores.confidence[row_idx]),
                    float(scores.entropy[row_idx]),
                    float(scores.perturbed_confidence[row_idx]),
                    "" if threshold is None else float(threshold),
                    int(index in rejected),
                ]
            )
