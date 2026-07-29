# Paper module (2): Distribution-Utility Constraint Differentiation.
# This file implements the hardness-aware U_atk criterion (Eq. (7)), multi-layer
# activation discrepancy D_act (Eq. (8)), its clean reference boundary (Eq. (9)),
# constraint residuals, and the balanced objective in Eq. (12).
import torch
import torch.nn.functional as F
from typing import Any

from .model_interface import model_forward_with_activations, model_logits
from .trigger import apply_trigger
from .utils import sample_batch


# Eq. (7) hardness weights from the clean reference model f_theta0.
def _difficulty_weights(
    clean_model: torch.nn.Module,
    x_source: torch.Tensor,
    y_source: torch.Tensor,
    target_label: int,
    eps: float,
    weight_mode: str,
    detach_weights: bool,
) -> torch.Tensor:
    clean_logits = model_logits(clean_model, x_source)
    clean_probs = F.softmax(clean_logits, dim=1)
    p_target_clean = clean_probs[:, target_label]
    p_true_clean = clean_probs.gather(1, y_source.view(-1, 1)).squeeze(1)

    log_odds_hardness = torch.log((p_true_clean + eps) / (p_target_clean + eps))
    if weight_mode == "paper_log_odds_ratio":
        # Exact paper choice: r_i=[log((p_true+eps)/(p_target+eps))]_+.
        difficulty = torch.relu(log_odds_hardness)
    elif weight_mode == "softplus_true_over_target":
        # Default code surrogate: smooth the positive-part operator with softplus.
        difficulty = F.softplus(log_odds_hardness)
    else:
        raise ValueError(f"Unknown difficulty weight mode: {weight_mode}")

    # Mean normalization here is canceled by the weight-sum normalization in
    # U_atk below, yielding positive weights that sum to one in the final metric.
    weights = (difficulty + eps) / (difficulty.mean() + eps)
    if detach_weights:
        weights = weights.detach()
    return weights


# Eq. (7) utility plus an implementation residual used for state diagnosis.
def difficulty_weighted_attack_signals(
    working_model: torch.nn.Module,
    clean_model: torch.nn.Module,
    x_source: torch.Tensor,
    y_source: torch.Tensor,
    mask: torch.Tensor,
    values: torch.Tensor,
    target_label: int,
    mu_atk: float,
    eps: float,
    weight_mode: str = "softplus_true_over_target",
    detach_weights: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    weights = _difficulty_weights(
        clean_model=clean_model,
        x_source=x_source,
        y_source=y_source,
        target_label=target_label,
        eps=eps,
        weight_mode=weight_mode,
        detach_weights=detach_weights,
    )
    x_triggered = apply_trigger(x_source, mask, values)
    working_probs = F.softmax(model_logits(working_model, x_triggered), dim=1)
    p_target_working = working_probs[:, target_label]
    weight_sum = weights.sum() + eps
    attack_utility = (weights * p_target_working).sum() / weight_sum
    # Implementation difference: state diagnosis uses the mean per-record hinge
    # shortfall below mu_atk, not the paper's direct predicate U_atk < tau_atk.
    attack_shortfall = (weights * torch.relu(mu_atk - p_target_working)).sum() / weight_sum
    return attack_utility, attack_shortfall


def difficulty_weighted_attack_utility(
    working_model: torch.nn.Module,
    clean_model: torch.nn.Module,
    x_source: torch.Tensor,
    y_source: torch.Tensor,
    mask: torch.Tensor,
    values: torch.Tensor,
    target_label: int,
    eps: float,
    weight_mode: str = "softplus_true_over_target",
    detach_weights: bool = True,
) -> torch.Tensor:
    attack_utility, _ = difficulty_weighted_attack_signals(
        working_model=working_model,
        clean_model=clean_model,
        x_source=x_source,
        y_source=y_source,
        mask=mask,
        values=values,
        target_label=target_label,
        mu_atk=0.0,
        eps=eps,
        weight_mode=weight_mode,
        detach_weights=detach_weights,
    )
    return attack_utility


# Eq. (8) as a reusable two-batch statistic: sum the squared mean and standard
# deviation gaps over S_act. Whether x_clean is target-only is decided by the
# caller; this helper does not filter labels.
def activation_distribution_discrepancy(
    model: torch.nn.Module,
    x_clean: torch.Tensor,
    x_triggered: torch.Tensor,
    layer_names: list[str],
) -> torch.Tensor:
    _, clean_acts = model_forward_with_activations(model, x_clean, layer_names)
    _, trig_acts = model_forward_with_activations(model, x_triggered, layer_names)

    total = torch.zeros((), device=x_clean.device)
    for name in layer_names:
        clean = clean_acts[name]
        trig = trig_acts[name]
        clean_mean = clean.mean(dim=0)
        trig_mean = trig.mean(dim=0)
        clean_std = clean.std(dim=0, unbiased=False)
        trig_std = trig.std(dim=0, unbiased=False)
        total = total + torch.norm(clean_mean - trig_mean, p=2).pow(2)
        total = total + torch.norm(clean_std - trig_std, p=2).pow(2)
    return total


def activation_distribution_discrepancy_between_batches(
    model: torch.nn.Module,
    x_a: torch.Tensor,
    x_b: torch.Tensor,
    layer_names: list[str],
) -> torch.Tensor:
    return activation_distribution_discrepancy(model, x_a, x_b, layer_names)


# Eq. (9) clean-clean calibration, with two implementation differences:
# y_reference is unused (so the pool is not restricted to the target class), and
# beta_act is treated as tail mass, producing Q_(1-beta_act).
def estimate_epsilon_act(
    clean_model: torch.nn.Module,
    x_reference: torch.Tensor,
    y_reference: torch.Tensor,
    layer_names: list[str],
    beta_act: float,
    repeats: int,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    del y_reference
    values = []
    clean_model.eval()
    with torch.no_grad():
        for _ in range(max(1, repeats)):
            y_dummy = torch.zeros(x_reference.shape[0], dtype=torch.long)
            x_a, _ = sample_batch(x_reference, y_dummy, batch_size, device)
            x_b, _ = sample_batch(x_reference, y_dummy, batch_size, device)
            value = activation_distribution_discrepancy_between_batches(clean_model, x_a, x_b, layer_names)
            values.append(value.detach())
    ref = torch.stack(values)
    return torch.quantile(ref, q=1.0 - beta_act).detach()


def _sample_feature_batch(
    features: torch.Tensor,
    batch_size: int,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    if features.ndim != 2:
        raise ValueError(f"Activation-metric features must be 2-D; got {tuple(features.shape)}.")
    if features.shape[0] == 0:
        raise ValueError("Activation-metric features are empty.")
    take = min(int(batch_size), int(features.shape[0]))
    indices = torch.randint(0, features.shape[0], (take,), generator=generator)
    return features.detach().cpu().float().index_select(0, indices).to(device)


# Auditable form of the same Eq. (9) implementation for final reporting.
def estimate_epsilon_act_details(
    clean_model: torch.nn.Module,
    x_reference: torch.Tensor,
    layer_names: list[str],
    beta_act: float,
    repeats: int,
    batch_size: int,
    device: torch.device,
    seed: int = 42,
) -> dict[str, Any]:
    """Estimate the clean clean-activation boundary and retain its audit values."""
    if not 0.0 < float(beta_act) < 1.0:
        raise ValueError("beta_act must be between 0 and 1.")
    if repeats <= 0 or batch_size <= 0:
        raise ValueError("Activation reference repeats and batch size must be positive.")
    if not layer_names:
        raise ValueError("At least one activation layer is required.")

    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    values: list[float] = []
    clean_model.eval()
    with torch.no_grad():
        for _ in range(int(repeats)):
            x_a = _sample_feature_batch(x_reference, batch_size, generator, device)
            x_b = _sample_feature_batch(x_reference, batch_size, generator, device)
            value = activation_distribution_discrepancy_between_batches(
                clean_model,
                x_a,
                x_b,
                layer_names,
            )
            values.append(float(value.detach().cpu()))

    epsilon_act = torch.quantile(
        torch.as_tensor(values, dtype=torch.float64),
        q=1.0 - float(beta_act),
    )
    return {
        "epsilon_act": float(epsilon_act.item()),
        "epsilon_act_definition": (
            "quantile_{1-beta_act} of clean-clean activation-distribution discrepancies "
            "measured on the trained clean model"
        ),
        "epsilon_reference_values": values,
        "beta_act": float(beta_act),
        "reference_repeats": int(repeats),
        "reference_batch_size": min(int(batch_size), int(x_reference.shape[0])),
        "layers_act": list(layer_names),
        "seed": int(seed),
    }


# Final experimental D_act measurement; this is reporting support rather than a
# separate Method module, and the caller supplies the two comparison populations.
def evaluate_d_act_details(
    poisoned_model: torch.nn.Module,
    x_clean: torch.Tensor,
    x_triggered: torch.Tensor,
    layer_names: list[str],
    epsilon_act: float,
    batch_size: int,
    device: torch.device,
    repeats: int = 1,
    denominator_eps: float = 1e-8,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure final poisoned-model activation shift and its normalized ratio."""
    if repeats <= 0 or batch_size <= 0:
        raise ValueError("Activation evaluation repeats and batch size must be positive.")
    if denominator_eps < 0:
        raise ValueError("denominator_eps must be non-negative.")
    if not layer_names:
        raise ValueError("At least one activation layer is required.")

    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    values: list[float] = []
    poisoned_model.eval()
    with torch.no_grad():
        for _ in range(int(repeats)):
            clean_batch = _sample_feature_batch(x_clean, batch_size, generator, device)
            triggered_batch = _sample_feature_batch(x_triggered, batch_size, generator, device)
            value = activation_distribution_discrepancy(
                poisoned_model,
                clean_batch,
                triggered_batch,
                layer_names,
            )
            values.append(float(value.detach().cpu()))

    d_act = sum(values) / len(values)
    d_act_norm = d_act / (float(epsilon_act) + float(denominator_eps))
    return {
        "d_act": d_act,
        "d_act_norm": d_act_norm,
        "epsilon_act": float(epsilon_act),
        "denominator_eps": float(denominator_eps),
        "formula": "d_act_norm = d_act / (epsilon_act + denominator_eps)",
        "d_act_repeat_values": values,
        "eval_repeats": int(repeats),
        "eval_batch_size": min(int(batch_size), int(x_clean.shape[0])),
        "triggered_eval_batch_size": min(int(batch_size), int(x_triggered.shape[0])),
        "layers_act": list(layer_names),
        "seed": int(seed),
    }


# State residuals used to approximate s_ATK, s_ADP, and s_BAL. r_atk receives
# the per-record hinge shortfall above rather than max(tau_atk-U_atk, 0).
def diagnostic_scores(
    attack_shortfall: torch.Tensor,
    d_act: torch.Tensor,
    epsilon_act: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    r_atk = torch.relu(attack_shortfall)
    r_adp = torch.relu(d_act / (epsilon_act.to(d_act.device) + eps) - 1.0)
    return r_atk, r_adp


# Eq. (12): boundary-penalized balanced objective L_bal and c_act=D_act-epsilon_act.
def adp_loss(
    attack_utility: torch.Tensor,
    d_act: torch.Tensor,
    epsilon_act: torch.Tensor,
    lambda_act: float,
    rho: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    c_act = d_act - epsilon_act.to(d_act.device)
    sp_act = F.softplus(c_act)
    loss = -attack_utility + lambda_act * sp_act + 0.5 * rho * sp_act.pow(2)
    return loss, c_act
