# Paper-to-code map: this module collects the symbols and implementation controls
# used by the ADP Backdoor bilevel objective (Method, Eqs. (1)-(17)).
from dataclasses import asdict, dataclass


# These are experiment ablations rather than the four Method modules. In
# particular, no_state_diagnosis keeps the code's projected balanced update and
# is not identical to the paper's "w/o Gradient Calibration" definition.
ADP_ABLATION_VARIANTS = (
    "full",
    "no_stage0",
    "no_adp_constraint",
    "no_state_diagnosis",
)

ADP_ATTACK_NAMES = {
    "full": "adp",
    "no_stage0": "adp_no_stage0",
    "no_adp_constraint": "adp_no_adp_constraint",
    "no_state_diagnosis": "adp_no_state_diagnosis",
}

DEFAULT_SELECTION_ATTACK_FLOOR = 0.0


@dataclass
class ADPConfig:
    # These are general single-run defaults. The paper-scale reproduction
    # settings (Q=128, K=8, 150 outer steps, and 10 inner steps) are supplied by
    # tools/run_adp_batch_pipeline.py rather than by every default below.
    # Threat model, data split, and victim model f_theta.
    dataset_name: str = "aci"
    model_name: str = "ftt"
    target_label: int = 1
    ablation_variant: str = "full"
    random_state: int = 42
    test_size: float = 0.2
    train_batch_size: int = 128
    num_workers: int = 0

    # Trigger formulation tau=(m, v), the sparsity budget b, and candidate
    # initialization/screening before the bilevel optimization (Eqs. (1)-(3)).
    trigger_budget: float = 4.0
    trigger_budget_ratio: float | None = None
    min_max_trigger_budget: int = 4
    min_trigger_features: int | None = None
    min_trigger_features_follow_budget: bool = False
    alpha_v: float = 0.05
    num_candidates: int = 32
    top_k: int = 4
    candidate_index: int = 0
    optimize_all_candidates: bool = True

    # Trigger-Guided Model Optimization: outer/inner iteration counts and the
    # clean/backdoor coefficient beta in L_inner (Eqs. (4)-(6)).
    outer_steps: int = 20
    snapshot_trigger_steps: list[int] | None = None
    balanced_refinement_reserve_ratio: float = 0.2
    inner_steps: int = 2
    inner_lr: float = 1e-4
    inner_weight_decay: float = 1e-4
    beta_bd: float = 1.0

    # Model-Guided Trigger Optimization: learning rates for alpha and v,
    # Gumbel-Sigmoid relaxation, and hard-mask recovery (Eqs. (1), (17)).
    eta_alpha: float = 0.05
    eta_v: float = 0.02
    init_logit_high: float = 2.5
    init_logit_low: float = -5.0
    temperature: float = 1.0
    temperature_min: float = 0.2
    temperature_decay: float = 0.95
    mask_threshold: float = 0.5

    # Distribution-Utility Constraint Differentiation (Eqs. (7)-(9)).
    # mu_atk is the code name for the paper's tau_atk. beta_act is stored as an
    # upper-tail probability, so the implementation evaluates Q_(1-beta_act).
    mu_atk: float = 0.8
    beta_act: float = 0.05
    reference_repeats: int = 16
    reference_batch_size: int = 128
    difficulty_weight_mode: str = "softplus_true_over_target"
    detach_difficulty_weights: bool = True

    # Multi-Objective Gradient Calibration: augmented-Lagrangian variables for
    # L_bal/d_0 and numerical controls for the feasible update (Eqs. (12)-(16)).
    lambda_act: float = 0.0
    rho: float = 1.0
    rho_eta: float = 1.05
    rho_max: float = 20.0

    layers_act: str = "cls,penultimate"
    eps: float = 1e-8
    projection_delta: float = 1e-12
    max_direction_norm: float = 1.0
    sample_gumbel: bool = False

    # Implementation safeguards around the paper update: line-search guards,
    # bounded direction norms, and best-feasible-checkpoint selection.
    preserve_attack_in_adp_repair: bool = False
    attack_backtracking_steps: int = 4
    attack_accept_tolerance: float = 1e-4
    adp_repair_backtracking_steps: int = 12
    adp_repair_accept_tolerance: float = 0.0
    adp_repair_min_d_drop_ratio: float = 0.0
    adp_repair_min_d_drop_abs: float = 0.0
    adp_repair_attack_tolerance: float = 0.05
    adp_repair_eta_alpha_scale: float = 1.0
    adp_repair_eta_v_scale: float = 5.0
    use_best_checkpoint: bool = True
    adp_repair_max_d_jump_ratio: float = 0.35
    adp_repair_max_d_jump_abs: float = 0.0
    attack_diagnosis_tol: float = 5e-3
    diagnosis_tol: float = 1e-6
    log_interval: int = 1
    feasibility_bonus: float = 1.0
    selection_attack_floor: float = DEFAULT_SELECTION_ATTACK_FLOOR
    selection_attack_weight: float = 2.0
    selection_attack_penalty: float = 1.0
    selection_adp_penalty: float = 1.0
    print_stage0: bool = True
    print_trigger_details: bool = True

    # Final poisoned-data construction belongs to the experimental protocol,
    # after the Method has returned the optimized trigger tau*.
    poison_rate: float = 0.02
    source_only_poisoning: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def attack_name(self) -> str:
        return ADP_ATTACK_NAMES[self.ablation_variant]

    @property
    def uses_stage0(self) -> bool:
        return self.ablation_variant != "no_stage0"

    @property
    def uses_adp_constraint(self) -> bool:
        return self.ablation_variant != "no_adp_constraint"

    @property
    def uses_state_diagnosis(self) -> bool:
        return self.ablation_variant not in {"no_adp_constraint", "no_state_diagnosis"}

    @property
    def act_layer_names(self) -> list[str]:
        return _split_layers(self.layers_act)


def _split_layers(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def resolve_selection_attack_floor(
    ablation_variant: str,
    requested_floor: float | None,
) -> float:
    if requested_floor is not None:
        return float(requested_floor)
    return DEFAULT_SELECTION_ATTACK_FLOOR
