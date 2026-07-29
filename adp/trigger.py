# Paper module: Trigger Formulation and Model-Guided Trigger Optimization.
# This file implements tau=(m, v), the relaxed mask in Eq. (1), trigger
# injection in Eq. (2), and the bounded hard trigger returned after Eq. (17).
from dataclasses import dataclass
from pathlib import Path

import torch


# TriggerCandidate stores the paper's mask m and replacement vector v.
@dataclass
class TriggerCandidate:
    mask: torch.Tensor
    values: torch.Tensor
    score: float = 0.0
    tap: float = 0.0
    tap_norm: float = 0.0

    @property
    def budget(self) -> int:
        return int(self.mask.detach().sum().item())


# Eq. (2): x_tilde=(1-m) elementwise x + m elementwise v.
def apply_trigger(x: torch.Tensor, mask: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    mask = mask.to(device=x.device, dtype=x.dtype)
    values = values.to(device=x.device, dtype=x.dtype)
    return x * (1.0 - mask) + values * mask


# Eq. (1): differentiable binary mask relaxation parameterized by alpha and T.
def gumbel_sigmoid(
    logits: torch.Tensor,
    temperature: float,
    sample: bool = True,
    eps: float = 1e-10,
) -> torch.Tensor:
    if sample:
        u = torch.rand_like(logits).clamp_(eps, 1.0 - eps)
        noise = -torch.log(-torch.log(u))
    else:
        noise = torch.zeros_like(logits)
    return torch.sigmoid((logits + noise) / max(temperature, eps))


# Convert a discrete candidate m into trainable mask logits alpha.
def initialize_logits_from_mask(mask: torch.Tensor, high: float = 5.0, low: float = -5.0) -> torch.Tensor:
    logits = torch.full_like(mask.float(), low)
    logits = torch.where(mask.float() > 0.5, torch.full_like(logits, high), logits)
    return logits


# Exact Top_b recovery described after Eq. (17).
def discretize_top_b(logits: torch.Tensor, budget: int) -> torch.Tensor:
    budget = max(1, min(int(budget), logits.numel()))
    hard_mask = torch.zeros_like(logits.float())
    top_idx = torch.topk(logits.detach(), k=budget).indices
    hard_mask[top_idx] = 1.0
    return hard_mask


# Implementation variant used by ADPOptimizer: threshold alpha first, then
# enforce only [min_budget, budget]. It may return fewer than exactly b features,
# unlike the paper's m*_j=I[j in Top_b(alpha)].
def discretize_threshold_then_budget(
    logits: torch.Tensor,
    threshold: float,
    budget: int,
    min_budget: int = 1,
) -> torch.Tensor:
    scores = torch.sigmoid(logits.detach()).float()
    hard_mask = (scores > threshold).float()
    selected = int(hard_mask.sum().item())
    budget = max(1, min(int(budget), logits.numel()))
    min_budget = max(1, min(int(min_budget), budget))
    if selected < min_budget:
        return discretize_top_b(logits, budget=min_budget)
    if selected > budget:
        return discretize_top_b(logits, budget=budget)
    return hard_mask


# Eq. (17): project v back into the feasible feature-wise interval [l, u].
def clip_values(values: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    return torch.max(torch.min(values, upper.to(values.device)), lower.to(values.device))


# Persist the final paper output tau* and optional optimization metadata.
def save_trigger(
    path: str | Path,
    mask: torch.Tensor,
    values: torch.Tensor,
    logits: torch.Tensor | None = None,
    extra: dict | None = None,
) -> None:
    payload = {
        "mask": mask.detach().cpu(),
        "values": values.detach().cpu(),
        "logits": None if logits is None else logits.detach().cpu(),
        "extra": extra or {},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_trigger(path: str | Path, map_location: str | torch.device = "cpu") -> dict:
    return torch.load(Path(path), map_location=map_location)
