# Reproducibility, batching, and artifact helpers shared by the Method runner.
# These functions provide infrastructure and do not define a paper objective.
import csv
import json
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import TensorDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def dataset_to_tensors(dataset: TensorDataset) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(dataset, TensorDataset):
        raise TypeError("Expected a torch.utils.data.TensorDataset.")
    if len(dataset.tensors) != 2:
        raise ValueError("ADP converted feature-space code expects TensorDataset(X, y).")
    x, y = dataset.tensors
    return x.detach().cpu(), y.detach().cpu()


def tensors_to_dataset(x: torch.Tensor, y: torch.Tensor) -> TensorDataset:
    return TensorDataset(x.detach().cpu().float(), y.detach().cpu().long())


def limit_dataset(dataset: TensorDataset, max_samples: int | None, seed: int) -> TensorDataset:
    if max_samples is None or max_samples <= 0 or max_samples >= len(dataset):
        return dataset
    x, y = dataset_to_tensors(dataset)
    generator = torch.Generator().manual_seed(seed)
    unique_labels = torch.unique(y)
    if max_samples >= unique_labels.numel():
        selected = []
        for label in unique_labels:
            label_idx = torch.where(y == label)[0]
            selected.append(label_idx[torch.randint(label_idx.numel(), (1,), generator=generator)])
        selected_idx = torch.cat(selected)
        selected_mask = torch.zeros(len(dataset), dtype=torch.bool)
        selected_mask[selected_idx] = True
        remaining_idx = torch.where(~selected_mask)[0]
        remaining_take = max_samples - selected_idx.numel()
        if remaining_take > 0:
            perm = torch.randperm(remaining_idx.numel(), generator=generator)[:remaining_take]
            idx = torch.cat([selected_idx, remaining_idx[perm]])
        else:
            idx = selected_idx
        idx = idx[torch.randperm(idx.numel(), generator=generator)]
    else:
        idx = torch.randperm(len(dataset), generator=generator)[:max_samples]
    return TensorDataset(x[idx].float(), y[idx].long())


def sample_batch(
    x: torch.Tensor,
    y: torch.Tensor,
    batch_size: int,
    device: torch.device,
    label_filter: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if label_filter is None:
        candidate_idx = torch.arange(x.shape[0])
    else:
        candidate_idx = torch.where(label_filter.cpu())[0]
    if candidate_idx.numel() == 0:
        raise ValueError("No samples available for the requested batch filter.")

    take = min(batch_size, candidate_idx.numel())
    sampled_pos = torch.randint(0, candidate_idx.numel(), (take,))
    idx = candidate_idx[sampled_pos]
    return x[idx].to(device), y[idx].to(device)


def iter_tensor_batches(
    x: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> Iterable[torch.Tensor]:
    for start in range(0, x.shape[0], batch_size):
        yield x[start : start + batch_size].to(device)


def save_json(path: str | Path, data: dict) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def append_history_csv(path: str | Path, rows: list[dict]) -> None:
    if not rows:
        return
    path = Path(path)
    ensure_dir(path.parent)
    fieldnames = list(rows[0].keys())
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)
