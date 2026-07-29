# Paper module: Trigger-Candidate Initialization (Method, Eq. (3)).
# The legacy filename "stage0.py" denotes the pre-optimization candidate
# generation, target-activation proximity scoring, and top-K screening phase.
import math
import time

import torch

from .model_interface import model_forward_with_activations
from .trigger import TriggerCandidate, apply_trigger
from .utils import iter_tensor_batches


def format_seconds(seconds: float) -> str:
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    minutes, remainder = divmod(seconds, 60.0)
    if minutes < 60.0:
        return f"{int(minutes)}m {remainder:.1f}s"
    hours, minutes = divmod(minutes, 60.0)
    return f"{int(hours)}h {int(minutes)}m {remainder:.1f}s"


# Resolve the candidate sparsity range around the paper budget b.
def resolve_budget_bounds(
    feature_count: int,
    trigger_budget: float,
    trigger_budget_ratio: float | None = None,
    min_max_budget: int = 4,
    min_trigger_features: int | None = None,
    min_trigger_features_follow_budget: bool = False,
) -> tuple[int, int, str]:
    feature_count = max(1, int(feature_count))
    use_ratio = trigger_budget_ratio is not None or float(trigger_budget) < 1.0
    if use_ratio:
        ratio = float(trigger_budget if trigger_budget_ratio is None else trigger_budget_ratio)
        if ratio <= 0.0:
            raise ValueError(f"trigger_budget ratio must be positive. You provided: {ratio}")
        raw_max_budget = math.ceil(feature_count * ratio)
        max_budget = max(int(min_max_budget), raw_max_budget)
        source = f"ratio={ratio:.4f} over {feature_count} features"
    else:
        max_budget = math.ceil(float(trigger_budget))
        source = f"absolute={max_budget} over {feature_count} features"

    max_budget = max(1, min(max_budget, feature_count))
    if min_trigger_features is not None and min_trigger_features_follow_budget:
        raise ValueError(
            "Use either min_trigger_features or min_trigger_features_follow_budget, not both."
        )

    if min_trigger_features_follow_budget:
        if not use_ratio:
            raise ValueError(
                "min_trigger_features_follow_budget requires a proportional trigger budget below 1."
            )
        min_budget = max(1, math.ceil(feature_count * ratio))
        source = f"{source}, min_trigger_features=ceil({feature_count}*{ratio:.4f})={min_budget}"
    elif min_trigger_features is None:
        min_budget = max(1, math.ceil(max_budget / 2.0))
    else:
        min_budget = int(min_trigger_features)
        if min_budget <= 0:
            raise ValueError(f"min_trigger_features must be positive. You provided: {min_budget}")
        if min_budget > feature_count:
            raise ValueError(
                f"min_trigger_features={min_budget} exceeds feature_count={feature_count}."
            )
        if min_budget > max_budget:
            raise ValueError(
                f"min_trigger_features={min_budget} exceeds resolved maximum trigger budget "
                f"{max_budget}. Increase --trigger_budget or lower --min-trigger-features."
            )
        source = f"{source}, min_trigger_features={min_budget}"
    return min_budget, max_budget, source


# Implementation-specific feasible value support. The paper defines l_j/u_j
# from the clean training table; this code instead uses target-class
# alpha_v and (1-alpha_v) quantiles and the target median.
def compute_support_bounds(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    target_label: int,
    alpha_v: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    target_x = x_train[y_train == target_label].float()
    if target_x.numel() == 0:
        raise ValueError(f"No target-label samples found for label {target_label}.")
    lower = torch.quantile(target_x, q=alpha_v, dim=0)
    upper = torch.quantile(target_x, q=1.0 - alpha_v, dim=0)
    center = torch.quantile(target_x, q=0.5, dim=0)
    return lower.float(), upper.float(), center.float()


# Candidate-generation heuristic not specified by Eq. (3): features that better
# separate target and non-target marginals receive higher sampling probability.
def compute_marginal_scores(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    target_label: int,
    eps: float,
) -> torch.Tensor:
    x_train = x_train.float()
    target = x_train[y_train == target_label]
    non_target = x_train[y_train != target_label]
    if target.numel() == 0 or non_target.numel() == 0:
        raise ValueError("Both target and non-target samples are required for marginal scoring.")

    mu_target = target.mean(dim=0)
    mu_non_target = non_target.mean(dim=0)
    sigma = x_train.std(dim=0, unbiased=False)
    delta = (mu_target - mu_non_target).abs() / (sigma + eps)
    if not torch.isfinite(delta).all() or float(delta.sum()) <= eps:
        delta = torch.ones_like(delta)
    return delta / (delta.sum() + eps)


# Generate the Q independent trigger candidates screened by Eq. (3).
def generate_candidates(
    marginal_probs: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    center: torch.Tensor,
    min_budget: int,
    max_budget: int,
    num_candidates: int,
    seed: int,
) -> list[TriggerCandidate]:
    generator = torch.Generator().manual_seed(seed)
    d = marginal_probs.numel()
    max_budget = max(1, min(int(max_budget), d))
    min_budget = max(1, min(int(min_budget), max_budget))
    probs = marginal_probs.detach().cpu().float()
    probs = probs + 1e-12
    probs = probs / probs.sum()

    candidates = []
    for _ in range(num_candidates):
        budget = int(torch.randint(min_budget, max_budget + 1, (1,), generator=generator).item())
        chosen = torch.multinomial(probs, num_samples=budget, replacement=False, generator=generator)
        mask = torch.zeros(d, dtype=torch.float32)
        mask[chosen] = 1.0
        values = center.detach().cpu().float().clone()
        span = upper[chosen] - lower[chosen]
        values[chosen] = lower[chosen] + torch.rand(budget, generator=generator) * span
        candidates.append(TriggerCandidate(mask=mask, values=values))
    return candidates


# Compute the clean target-class activation means mu_t^(ell) in Eq. (3).
@torch.no_grad()
def compute_target_prototypes(
    model: torch.nn.Module,
    x_target: torch.Tensor,
    layer_names: list[str],
    batch_size: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    model.eval()
    sums: dict[str, torch.Tensor] = {}
    count = 0
    for batch in iter_tensor_batches(x_target.float(), batch_size, device):
        _, acts = model_forward_with_activations(model, batch, layer_names)
        for name, activation in acts.items():
            sums[name] = sums.get(name, torch.zeros_like(activation.sum(dim=0))) + activation.sum(dim=0)
        count += batch.shape[0]
    return {name: value / max(count, 1) for name, value in sums.items()}


# Eq. (3): average squared distance between triggered-source means and the
# clean target-class activation prototypes across the screened layers S_0.
@torch.no_grad()
def compute_tap_score(
    model: torch.nn.Module,
    candidate: TriggerCandidate,
    x_source: torch.Tensor,
    prototypes: dict[str, torch.Tensor],
    layer_names: list[str],
    batch_size: int,
    device: torch.device,
) -> float:
    mask = candidate.mask.to(device)
    values = candidate.values.to(device)
    layer_sums: dict[str, torch.Tensor] = {}
    count = 0
    for batch in iter_tensor_batches(x_source.float(), batch_size, device):
        x_triggered = apply_trigger(batch, mask, values)
        _, acts = model_forward_with_activations(model, x_triggered, layer_names)
        for name, activation in acts.items():
            layer_sums[name] = layer_sums.get(name, torch.zeros_like(activation.sum(dim=0))) + activation.sum(dim=0)
        count += batch.shape[0]

    total = torch.zeros((), device=device)
    for name in prototypes:
        triggered_mean = layer_sums[name] / max(count, 1)
        proto = prototypes[name].to(device)
        total = total + torch.norm(triggered_mean - proto, p=2).pow(2)
    return float((total / max(len(prototypes), 1)).detach().cpu())


# Rank Q candidates by S_prox and retain the K smallest values.
# Paper difference: this implementation builds prototypes and scores candidates
# on x_train; the paper specifies the held-out validation split.
def screen_candidates(
    model: torch.nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    target_label: int,
    layer_names: list[str],
    lower: torch.Tensor,
    upper: torch.Tensor,
    center: torch.Tensor,
    min_budget: int,
    max_budget: int,
    num_candidates: int,
    top_k: int,
    alpha_v: float,
    batch_size: int,
    device: torch.device,
    seed: int,
    eps: float,
) -> list[TriggerCandidate]:
    stage0_start = time.perf_counter()
    del alpha_v
    print(
        "Stage 0 setup: "
        f"scoring {num_candidates} candidates, keeping top {top_k}, "
        f"budget_range=[{min_budget}, {max_budget}].",
        flush=True,
    )
    marginal_start = time.perf_counter()
    marginal_probs = compute_marginal_scores(x_train, y_train, target_label, eps)
    print(
        f"Stage 0 setup: marginal scores ready in {format_seconds(time.perf_counter() - marginal_start)}.",
        flush=True,
    )
    generation_start = time.perf_counter()
    candidates = generate_candidates(
        marginal_probs=marginal_probs,
        lower=lower,
        upper=upper,
        center=center,
        min_budget=min_budget,
        max_budget=max_budget,
        num_candidates=num_candidates,
        seed=seed,
    )
    print(
        f"Stage 0 setup: generated {len(candidates)} candidates in "
        f"{format_seconds(time.perf_counter() - generation_start)}.",
        flush=True,
    )

    x_target = x_train[y_train == target_label]
    x_source = x_train[y_train != target_label]
    print(
        "Stage 0 setup: computing target activation prototypes "
        f"from {x_target.shape[0]} target samples...",
        flush=True,
    )
    prototype_start = time.perf_counter()
    prototypes = compute_target_prototypes(model, x_target, layer_names, batch_size, device)
    print(
        f"Stage 0 setup: prototypes ready in {format_seconds(time.perf_counter() - prototype_start)}.",
        flush=True,
    )
    print(
        "Stage 0 screening: evaluating candidate TAP scores "
        f"on {x_source.shape[0]} source samples...",
        flush=True,
    )
    tap_scores = []
    best_tap = float("inf")
    best_idx = 0
    total_candidates = len(candidates)
    for idx, candidate in enumerate(candidates, start=1):
        candidate_start = time.perf_counter()
        tap_score = compute_tap_score(model, candidate, x_source, prototypes, layer_names, batch_size, device)
        tap_scores.append(tap_score)
        if tap_score < best_tap:
            best_tap = tap_score
            best_idx = idx
        elapsed = time.perf_counter() - stage0_start
        candidate_elapsed = time.perf_counter() - candidate_start
        print(
            f"Stage 0 candidate {idx}/{total_candidates}: "
            f"tap_score={tap_score:.6f}, budget={candidate.budget}, "
            f"best_so_far=#{best_idx} ({best_tap:.6f}), "
            f"candidate_time={format_seconds(candidate_elapsed)}, elapsed={format_seconds(elapsed)}",
            flush=True,
        )

    tap_tensor = torch.tensor(tap_scores, dtype=torch.float32)
    tap_min = tap_tensor.min()
    tap_max = tap_tensor.max()
    tap_norm = (tap_tensor - tap_min) / (tap_max - tap_min + eps)

    for idx, candidate in enumerate(candidates):
        candidate.tap = float(tap_tensor[idx])
        candidate.tap_norm = float(tap_norm[idx])
        candidate.score = 1.0 - candidate.tap_norm

    candidates.sort(key=lambda item: item.score, reverse=True)
    selected = candidates[: max(1, min(top_k, len(candidates)))]
    print(
        "Stage 0 screening complete: "
        + ", ".join(
            f"#{idx}: score={candidate.score:.4f}, tap={candidate.tap:.6f}, budget={candidate.budget}"
            for idx, candidate in enumerate(selected, start=1)
        ),
        flush=True,
    )
    print(
        f"Stage 0 total time: {format_seconds(time.perf_counter() - stage0_start)}.",
        flush=True,
    )
    return selected
