# Paper module (3): Multi-Objective Gradient Calibration (Eqs. (10)-(16)).
# Code state names map as follows: attack_establishment=s_ATK,
# adp_repair=s_ADP, and balanced_refinement=s_BAL.
from dataclasses import dataclass

import torch


# Joint direction d=(d_alpha, d_v) for the trainable trigger psi=(alpha, v).
@dataclass
class Direction:
    alpha: torch.Tensor
    values: torch.Tensor


def zeros_like(alpha: torch.Tensor, values: torch.Tensor) -> Direction:
    return Direction(torch.zeros_like(alpha), torch.zeros_like(values))


def negate(direction: Direction) -> Direction:
    return Direction(-direction.alpha, -direction.values)


# Eq. (10): differentiate a scalar objective with respect to both trigger blocks.
def grad_direction(
    scalar: torch.Tensor,
    alpha: torch.Tensor,
    values: torch.Tensor,
    retain_graph: bool = True,
) -> Direction:
    grads = torch.autograd.grad(
        scalar,
        [alpha, values],
        retain_graph=retain_graph,
        create_graph=False,
        allow_unused=True,
    )
    grad_alpha = torch.zeros_like(alpha) if grads[0] is None else grads[0].detach()
    grad_values = torch.zeros_like(values) if grads[1] is None else grads[1].detach()
    grad_alpha = torch.nan_to_num(grad_alpha, nan=0.0, posinf=0.0, neginf=0.0)
    grad_values = torch.nan_to_num(grad_values, nan=0.0, posinf=0.0, neginf=0.0)
    return Direction(grad_alpha, grad_values)


def dot(a: Direction, b: Direction) -> torch.Tensor:
    return (a.alpha * b.alpha).sum() + (a.values * b.values).sum()


def norm_sq(direction: Direction) -> torch.Tensor:
    return dot(direction, direction)


def add(a: Direction, b: Direction, scale: torch.Tensor | float = 1.0) -> Direction:
    return Direction(a.alpha + scale * b.alpha, a.values + scale * b.values)


# Distribution-utility state differentiation from the two constraint residuals.
def choose_state(
    r_atk: float,
    r_adp: float,
    attack_tol: float,
    adp_tol: float,
    force_balanced_refinement: bool = False,
) -> str:
    if force_balanced_refinement:
        return "balanced_refinement"
    if r_atk > attack_tol:
        return "attack_establishment"
    if r_adp > adp_tol:
        return "adp_repair"
    return "balanced_refinement"


# Project onto the local ADP half-space g_D^T d <= 0 from Eq. (15).
def project_adp(direction: Direction, grad_d_act: Direction, delta: float) -> Direction:
    inner = dot(grad_d_act, direction)
    if float(inner.detach().cpu()) <= 0.0:
        return direction
    scale = inner / (norm_sq(grad_d_act) + delta)
    return add(direction, grad_d_act, scale=-scale)


# Project onto the local utility half-space g_U^T d >= 0 from Eq. (15).
def project_attack(direction: Direction, grad_u_atk: Direction, delta: float) -> Direction:
    inner = dot(grad_u_atk, direction)
    if float(inner.detach().cpu()) >= 0.0:
        return direction
    scale = (-inner) / (norm_sq(grad_u_atk) + delta)
    return add(direction, grad_u_atk, scale=scale)


# Calibrate the state-dependent direction against the active half-spaces.
# Paper difference: Eq. (16) is the exact Euclidean projection onto their
# intersection; this implementation applies sequential half-space projections.
def project_direction_for_state(
    state: str,
    base_direction: Direction,
    grad_u_atk: Direction,
    grad_d_act: Direction,
    delta: float,
    preserve_attack: bool = True,
) -> Direction:
    direction = base_direction
    if state in {"adp_repair", "balanced_refinement"}:
        direction = project_adp(direction, grad_d_act, delta)
    if preserve_attack:
        direction = project_attack(direction, grad_u_atk, delta)
    return direction
