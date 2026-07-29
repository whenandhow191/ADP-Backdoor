# ADP Backdoor bilevel orchestrator (Method, Eqs. (1)-(17)).
# The legacy "Stage 0/Stage 1" log terminology maps to trigger-candidate
# initialization followed by the four numbered modules in Figure 2.
import math
import time
from dataclasses import dataclass

import torch

from .config import ADPConfig
from .inner_loop import inner_train_from_clean
from .metrics import (
    activation_distribution_discrepancy,
    adp_loss,
    diagnostic_scores,
    difficulty_weighted_attack_signals,
    estimate_epsilon_act,
)
from .projection import Direction, choose_state, grad_direction, negate, project_direction_for_state
from .stage0 import (
    compute_marginal_scores,
    compute_support_bounds,
    format_seconds,
    generate_candidates,
    resolve_budget_bounds,
    screen_candidates,
)
from .trigger import (
    TriggerCandidate,
    apply_trigger,
    clip_values,
    discretize_threshold_then_budget,
    gumbel_sigmoid,
    initialize_logits_from_mask,
)
from .utils import sample_batch


# Per-candidate outer-loop result used for constrained validation selection.
@dataclass
class CandidateRun:
    candidate_rank: int
    candidate: TriggerCandidate
    mask: torch.Tensor
    values: torch.Tensor
    logits: torch.Tensor
    snapshots: list[dict]
    history: list[dict]
    final_metrics: dict
    selection_score: float


# Final tau* plus the candidate-screening and optimization audit trail.
@dataclass
class ADPResult:
    mask: torch.Tensor
    values: torch.Tensor
    logits: torch.Tensor
    trigger_snapshots: list[dict]
    selected_candidate: TriggerCandidate
    selected_candidate_rank: int
    candidates: list[TriggerCandidate]
    optimized_candidates: list[CandidateRun]
    epsilon_act: float | None
    resolved_min_trigger_features: int
    resolved_max_trigger_features: int
    history: list[dict]

    @property
    def candidate_summaries(self) -> list[dict]:
        rows = []
        for run in self.optimized_candidates:
            rows.append(
                {
                    "candidate_rank": run.candidate_rank,
                    "stage0_score": run.candidate.score,
                    "stage0_tap": run.candidate.tap,
                    "stage0_tap_norm": run.candidate.tap_norm,
                    "stage0_budget": run.candidate.budget,
                    "selection_score": run.selection_score,
                    **run.final_metrics,
                }
            )
        return rows


# Coordinates candidate initialization, theta updates, constraint diagnosis,
# gradient calibration, and psi=(alpha, v) updates.
class ADPOptimizer:
    def __init__(
        self,
        clean_model: torch.nn.Module,
        x_train: torch.Tensor,
        y_train: torch.Tensor,
        x_reference: torch.Tensor,
        y_reference: torch.Tensor,
        config: ADPConfig,
        device: torch.device,
        feature_names: list[str] | None = None,
        discrete_feature_values: dict[int, torch.Tensor] | None = None,
    ) -> None:
        self.clean_model = clean_model.to(device)
        self.clean_model.eval()
        self.x_train = x_train.detach().cpu().float()
        self.y_train = y_train.detach().cpu().long()
        self.x_reference = x_reference.detach().cpu().float()
        self.y_reference = y_reference.detach().cpu().long()
        self.config = config
        self.device = device
        self.feature_names = feature_names or [f"feature_{i}" for i in range(self.x_train.shape[1])]
        self.discrete_feature_values = self._prepare_discrete_feature_values(discrete_feature_values)

    def run(self) -> ADPResult:
        run_start = time.perf_counter()
        cfg = self.config
        # Trigger feasibility and Trigger-Candidate Initialization (Eqs. (1)-(3)).
        support_start = time.perf_counter()
        lower, upper, center = compute_support_bounds(
            self.x_train, self.y_train, cfg.target_label, cfg.alpha_v
        )
        print(
            f"ADP setup: support bounds ready in {format_seconds(time.perf_counter() - support_start)}.",
            flush=True,
        )
        min_budget, max_budget, budget_source = resolve_budget_bounds(
            feature_count=self.x_train.shape[1],
            trigger_budget=cfg.trigger_budget,
            trigger_budget_ratio=cfg.trigger_budget_ratio,
            min_max_budget=cfg.min_max_trigger_budget,
            min_trigger_features=cfg.min_trigger_features,
            min_trigger_features_follow_budget=cfg.min_trigger_features_follow_budget,
        )
        print(
            "ADP setup: resolved trigger budget "
            f"range=[{min_budget}, {max_budget}] from {budget_source}.",
            flush=True,
        )

        if cfg.uses_stage0:
            print("Stage 0: generating and screening ADP candidate triggers...", flush=True)
            candidates = screen_candidates(
                model=self.clean_model,
                x_train=self.x_train,
                y_train=self.y_train,
                target_label=cfg.target_label,
                layer_names=cfg.act_layer_names,
                lower=lower,
                upper=upper,
                center=center,
                min_budget=min_budget,
                max_budget=max_budget,
                num_candidates=cfg.num_candidates,
                top_k=cfg.top_k,
                alpha_v=cfg.alpha_v,
                batch_size=cfg.reference_batch_size,
                device=self.device,
                seed=cfg.random_state,
                eps=cfg.eps,
            )
            if cfg.print_stage0:
                self._print_stage0_table(candidates)
        else:
            candidates = self._random_candidate_without_stage0(
                lower=lower,
                upper=upper,
                center=center,
                min_budget=min_budget,
                max_budget=max_budget,
            )

        epsilon_act: torch.Tensor | None
        if cfg.uses_adp_constraint:
            # Eq. (9) implementation: one boundary is estimated on the clean
            # reference model before candidate optimization. Unlike the paper,
            # the current helper uses all held-out labels rather than B_val_t
            # and does not recalibrate under each adapted theta*_k.
            print("Stage 1 preparation: estimating ADP clean reference boundary...", flush=True)
            epsilon_start = time.perf_counter()
            epsilon_act = estimate_epsilon_act(
                clean_model=self.clean_model,
                x_reference=self.x_reference,
                y_reference=self.y_reference,
                layer_names=cfg.act_layer_names,
                beta_act=cfg.beta_act,
                repeats=cfg.reference_repeats,
                batch_size=cfg.reference_batch_size,
                device=self.device,
            )
            print(
                f"Reference boundary: epsilon_act={float(epsilon_act.detach().cpu()):.6f} "
                f"(time={format_seconds(time.perf_counter() - epsilon_start)})",
                flush=True,
            )
        else:
            epsilon_act = None
            print(
                "Stage 1 preparation: ADP constraint disabled; skipping epsilon_act and D_act "
                "during trigger optimization.",
                flush=True,
            )

        if cfg.uses_stage0 and cfg.optimize_all_candidates:
            candidates_to_optimize = list(enumerate(candidates, start=1))
        else:
            idx = max(0, min(cfg.candidate_index, len(candidates) - 1))
            candidates_to_optimize = [(idx + 1, candidates[idx])]

        optimized_runs: list[CandidateRun] = []
        stage1_start = time.perf_counter()
        # Independently solve the bilevel problem for each of the retained K
        # candidates, then select by constrained held-out proxy performance.
        for rank, candidate in candidates_to_optimize:
            candidate_start = time.perf_counter()
            print(
                f"\nStage 1: optimizing candidate {rank}/{len(candidates)} "
                f"(initial_score={candidate.score:.4f}, budget={candidate.budget}, "
                f"variant={cfg.ablation_variant})",
                flush=True,
            )
            run = self._optimize_candidate(
                rank,
                candidate,
                lower,
                upper,
                epsilon_act,
                min_budget,
            )
            optimized_runs.append(run)
            self._print_candidate_final(run)
            print(
                f"Stage 1 candidate {rank} time: {format_seconds(time.perf_counter() - candidate_start)}.",
                flush=True,
            )
        print(
            f"Stage 1 total optimization time: {format_seconds(time.perf_counter() - stage1_start)}.",
            flush=True,
        )

        eligible_runs = [
            run for run in optimized_runs if run.final_metrics.get("selection_eligible", True)
        ]
        if not eligible_runs:
            best_fallback = max(optimized_runs, key=lambda item: item.selection_score)
            checkpoint_attack = best_fallback.final_metrics.get(
                "selection_attack_utility",
                best_fallback.final_metrics.get("final_attack_utility"),
            )
            final_hard_attack = best_fallback.final_metrics.get("final_attack_utility")
            ineligible_reason = best_fallback.final_metrics.get(
                "selection_ineligible_reason",
                "attack_floor",
            )
            raise ValueError(
                "No Stage 1 candidate met "
                f"selection_attack_floor={cfg.selection_attack_floor:.4f}. "
                f"Best fallback was candidate {best_fallback.candidate_rank} "
                f"with checkpoint_attack_utility={checkpoint_attack:.4f}, "
                f"final_hard_attack_utility={final_hard_attack:.4f}, "
                f"ineligible_reason={ineligible_reason}. "
                "Lower --selection_attack_floor to allow weaker triggers, or raise "
                "--num_candidates/--top_k/--outer_steps to search for a stronger one."
            )

        best_run = max(eligible_runs, key=lambda item: item.selection_score)
        print(
            "\nSelected final trigger from candidate "
            f"{best_run.candidate_rank}: "
            f"selection_score={best_run.selection_score:.4f}, "
            f"attack_floor={cfg.selection_attack_floor:.4f}, "
            f"ckpt_step={best_run.final_metrics.get('selected_checkpoint_step', 'last')}",
            flush=True,
        )
        if cfg.print_trigger_details:
            self._print_trigger_details(best_run.mask, best_run.values)
        print(f"ADP optimization total time: {format_seconds(time.perf_counter() - run_start)}.", flush=True)

        history = []
        for run in optimized_runs:
            history.extend(run.history)

        return ADPResult(
            mask=best_run.mask.detach().cpu(),
            values=best_run.values.detach().cpu(),
            logits=best_run.logits.detach().cpu(),
            trigger_snapshots=best_run.snapshots,
            selected_candidate=best_run.candidate,
            selected_candidate_rank=best_run.candidate_rank,
            candidates=candidates,
            optimized_candidates=optimized_runs,
            epsilon_act=None if epsilon_act is None else float(epsilon_act.detach().cpu()),
            resolved_min_trigger_features=min_budget,
            resolved_max_trigger_features=max_budget,
            history=history,
        )

    def _random_candidate_without_stage0(
        self,
        lower: torch.Tensor,
        upper: torch.Tensor,
        center: torch.Tensor,
        min_budget: int,
        max_budget: int,
    ) -> list[TriggerCandidate]:
        cfg = self.config
        print(
            "Stage 0 ablation: generating the same candidate pool without TAP scoring, "
            "then selecting one candidate uniformly at random.",
            flush=True,
        )
        marginal_probs = compute_marginal_scores(
            self.x_train,
            self.y_train,
            cfg.target_label,
            cfg.eps,
        )
        pool = generate_candidates(
            marginal_probs=marginal_probs,
            lower=lower,
            upper=upper,
            center=center,
            min_budget=min_budget,
            max_budget=max_budget,
            num_candidates=cfg.num_candidates,
            seed=cfg.random_state,
        )
        generator = torch.Generator().manual_seed(cfg.random_state + 1)
        pool_index = int(torch.randint(len(pool), (1,), generator=generator).item())
        candidate = pool[pool_index]
        print(
            f"Stage 0 ablation: selected pool candidate {pool_index + 1}/{len(pool)} "
            f"(budget={candidate.budget}); no TAP/prototype evaluation was performed.",
            flush=True,
        )
        return [candidate]

    def _optimize_candidate(
        self,
        candidate_rank: int,
        candidate: TriggerCandidate,
        lower: torch.Tensor,
        upper: torch.Tensor,
        epsilon_act: torch.Tensor | None,
        min_budget: int,
    ) -> CandidateRun:
        cfg = self.config
        # Eq. (1): initialize trainable psi=(alpha, v) from the screened tau.
        alpha = initialize_logits_from_mask(
            candidate.mask,
            high=cfg.init_logit_high,
            low=cfg.init_logit_low,
        ).to(self.device).requires_grad_(True)
        values = candidate.values.to(self.device).clone().detach().requires_grad_(True)
        lower_d = lower.to(self.device)
        upper_d = upper.to(self.device)
        with torch.no_grad():
            values.copy_(self._clip_and_snap_values(values, lower_d, upper_d))

        lambda_act = float(cfg.lambda_act)
        rho = float(cfg.rho)
        history: list[dict] = []
        snapshot_steps = self._snapshot_steps(cfg.outer_steps)
        snapshots: list[dict] = []
        if 0 in snapshot_steps:
            snapshots.append(
                self._make_trigger_snapshot(
                    candidate_rank=candidate_rank,
                    candidate=candidate,
                    step=0,
                    state="initial",
                    alpha=alpha,
                    values=values,
                    lower=lower_d,
                    upper=upper_d,
                    min_budget=min_budget,
                )
            )
        candidate_start = time.perf_counter()
        source_filter = self.y_train != cfg.target_label
        best_alpha: torch.Tensor | None = None
        best_values: torch.Tensor | None = None
        best_checkpoint_score = float("-inf")
        best_checkpoint_step = 0
        best_checkpoint_metrics: dict = {}
        fallback_alpha = alpha.detach().clone()
        fallback_values = values.detach().clone()
        fallback_checkpoint_score = float("-inf")
        fallback_checkpoint_step = 0
        fallback_checkpoint_metrics: dict = {}
        last_accepted_repair_d: float | None = None
        balanced_refinement_steps = (
            math.ceil(cfg.outer_steps * cfg.balanced_refinement_reserve_ratio)
            if cfg.outer_steps > 0 and cfg.balanced_refinement_reserve_ratio > 0.0
            else 0
        )
        balanced_refinement_steps = min(cfg.outer_steps, max(0, balanced_refinement_steps))
        if not cfg.uses_adp_constraint:
            balanced_refinement_steps = 0
        elif not cfg.uses_state_diagnosis:
            balanced_refinement_steps = cfg.outer_steps
        balanced_refinement_start_step = cfg.outer_steps - balanced_refinement_steps + 1

        # Eqs. (4)-(5): alternate a fixed-trigger model update and a fixed-model
        # trigger update. Each iteration executes Figure 2 modules (1)-(4).
        for step in range(1, cfg.outer_steps + 1):
            step_start = time.perf_counter()
            force_balanced_refinement = (
                balanced_refinement_steps > 0 and step >= balanced_refinement_start_step
            )
            temperature = max(cfg.temperature_min, cfg.temperature * (cfg.temperature_decay ** (step - 1)))
            soft_mask = gumbel_sigmoid(alpha, temperature, sample=cfg.sample_gumbel, eps=cfg.eps)

            x_clean, y_clean = sample_batch(
                self.x_train, self.y_train, cfg.train_batch_size, self.device
            )
            x_source, y_source = sample_batch(
                self.x_train,
                self.y_train,
                cfg.train_batch_size,
                self.device,
                label_filter=source_filter,
            )

            # (1) Trigger-Guided Model Optimization, Eqs. (4) and (6).
            working_model = inner_train_from_clean(
                clean_model=self.clean_model,
                x_clean=x_clean,
                y_clean=y_clean,
                x_source=x_source,
                y_source=y_source,
                mask=soft_mask,
                values=values,
                target_label=cfg.target_label,
                beta_bd=cfg.beta_bd,
                steps=cfg.inner_steps,
                lr=cfg.inner_lr,
                weight_decay=cfg.inner_weight_decay,
                device=self.device,
            )

            # (2) Distribution-Utility Constraint Differentiation, Eqs. (7)-(9).
            attack_utility, attack_shortfall = difficulty_weighted_attack_signals(
                working_model=working_model,
                clean_model=self.clean_model,
                x_source=x_source,
                y_source=y_source,
                mask=soft_mask,
                values=values,
                target_label=cfg.target_label,
                mu_atk=cfg.mu_atk,
                eps=cfg.eps,
                weight_mode=cfg.difficulty_weight_mode,
                detach_weights=cfg.detach_difficulty_weights,
            )
            grad_u = grad_direction(attack_utility, alpha, values)
            if cfg.uses_adp_constraint:
                if epsilon_act is None:
                    raise RuntimeError("epsilon_act is required when the ADP constraint is enabled.")
                x_triggered = apply_trigger(x_source, soft_mask, values)
                # Paper difference: Eq. (8) compares triggered source against
                # clean target-class validation records. Here x_clean is an
                # unfiltered training mini-batch containing all labels.
                d_act = activation_distribution_discrepancy(
                    working_model, x_clean, x_triggered, cfg.act_layer_names
                )
                r_atk, r_adp = diagnostic_scores(
                    attack_shortfall=attack_shortfall,
                    d_act=d_act,
                    epsilon_act=epsilon_act,
                    eps=cfg.eps,
                )
                loss, c_act = adp_loss(
                    attack_utility=attack_utility,
                    d_act=d_act,
                    epsilon_act=epsilon_act,
                    lambda_act=lambda_act,
                    rho=rho,
                )
                grad_d = grad_direction(d_act, alpha, values)
                grad_loss = grad_direction(loss, alpha, values)

                # (3) Multi-Objective Gradient Calibration, Eqs. (10)-(16).
                if cfg.uses_state_diagnosis:
                    state = choose_state(
                        float(r_atk.detach().cpu()),
                        float(r_adp.detach().cpu()),
                        cfg.attack_diagnosis_tol,
                        cfg.diagnosis_tol,
                        force_balanced_refinement=force_balanced_refinement,
                    )
                else:
                    state = "balanced_refinement"
                    force_balanced_refinement = True

                if state == "attack_establishment":
                    # Code analogue of s_ATK; unlike Eq. (11), normalization is
                    # only applied later when the joint norm exceeds its cap.
                    base_direction = grad_u
                elif state == "adp_repair":
                    # Code analogue of s_ADP.
                    base_direction = negate(grad_d)
                else:
                    # Code analogue of s_BAL using d_0=-grad L_bal.
                    base_direction = negate(grad_loss)
            else:
                d_act = None
                r_atk = torch.relu(attack_shortfall)
                r_adp = None
                c_act = None
                grad_d = None
                state = "attack_only"
                force_balanced_refinement = False
                base_direction = grad_u

            current_d_float = None if d_act is None else self._safe_float(d_act)
            jump_guard_triggered = self._should_reject_repair_jump(
                state=state,
                current_d=current_d_float,
                reference_d=last_accepted_repair_d,
            )
            if jump_guard_triggered:
                with torch.no_grad():
                    alpha.copy_(fallback_alpha)
                    values.copy_(fallback_values)
                direction_norm = 0.0
                step_info = {
                    "step_scale": 0.0,
                    "adp_repair_accepted": False,
                    "attack_update_accepted": False,
                    "proposal_d_act": None,
                    "post_update_d_act": last_accepted_repair_d,
                    "proposal_attack_utility": None,
                    "post_update_attack_utility": float(attack_utility.detach().cpu()),
                    "proposal_attack_shortfall": None,
                    "post_update_attack_shortfall": float(attack_shortfall.detach().cpu()),
                    "jump_guard_triggered": True,
                    "jump_guard_reference_d": last_accepted_repair_d,
                }
            else:
                if state == "attack_only":
                    direction = base_direction
                else:
                    if grad_d is None:
                        raise RuntimeError("D_act gradient is required for ADP projection.")
                    direction = project_direction_for_state(
                        state=state,
                        base_direction=base_direction,
                        grad_u_atk=grad_u,
                        grad_d_act=grad_d,
                        delta=cfg.projection_delta,
                        preserve_attack=state != "adp_repair" or cfg.preserve_attack_in_adp_repair,
                    )
                direction, direction_norm = self._prepare_direction(direction)

                # (4) Model-Guided Trigger Optimization, Eq. (17), with
                # implementation-only acceptance/backtracking safeguards.
                step_info = self._apply_direction_update(
                    state=state,
                    direction=direction,
                    alpha=alpha,
                    values=values,
                    lower=lower_d,
                    upper=upper_d,
                    working_model=working_model,
                    x_clean=x_clean,
                    x_source=x_source,
                    y_source=y_source,
                    temperature=temperature,
                    current_attack_utility=attack_utility,
                    current_attack_shortfall=attack_shortfall,
                    current_d_act=d_act,
                )
                step_info["jump_guard_triggered"] = False
                step_info["jump_guard_reference_d"] = last_accepted_repair_d
                if c_act is not None:
                    # Eq. (13) updates lambda_act. Increasing rho is an
                    # additional implementation heuristic, not part of Eq. (13).
                    lambda_act = max(0.0, lambda_act + rho * float(c_act.detach().cpu()))
                    rho = min(cfg.rho_max, cfg.rho_eta * rho)

            checkpoint_d = step_info.get("post_update_d_act")
            if checkpoint_d is None and current_d_float is not None:
                checkpoint_d = current_d_float
            checkpoint_attack = step_info.get("post_update_attack_utility")
            checkpoint_attack_utility = (
                attack_utility
                if checkpoint_attack is None
                else torch.as_tensor(checkpoint_attack, device=self.device)
            )
            checkpoint_shortfall = step_info.get("post_update_attack_shortfall")
            checkpoint_attack_shortfall = (
                attack_shortfall
                if checkpoint_shortfall is None
                else torch.as_tensor(checkpoint_shortfall, device=self.device)
            )
            checkpoint = self._checkpoint_metrics(
                attack_utility=checkpoint_attack_utility,
                d_act=checkpoint_d,
                epsilon_act=epsilon_act,
                attack_shortfall=checkpoint_attack_shortfall,
            )
            checkpoint_fallback_selected = False
            if (not jump_guard_triggered) and checkpoint["checkpoint_score"] > fallback_checkpoint_score:
                fallback_checkpoint_score = checkpoint["checkpoint_score"]
                fallback_checkpoint_step = step
                fallback_checkpoint_metrics = dict(checkpoint)
                fallback_alpha = alpha.detach().clone()
                fallback_values = values.detach().clone()
                checkpoint_fallback_selected = True

            checkpoint_selected = False
            if (
                (not jump_guard_triggered)
                and checkpoint["checkpoint_attack_floor_met"]
                and checkpoint["checkpoint_score"] > best_checkpoint_score
            ):
                best_checkpoint_score = checkpoint["checkpoint_score"]
                best_checkpoint_step = step
                best_checkpoint_metrics = dict(checkpoint)
                best_alpha = alpha.detach().clone()
                best_values = values.detach().clone()
                checkpoint_selected = True
            if state == "adp_repair" and (not jump_guard_triggered):
                last_accepted_repair_d = checkpoint["checkpoint_d_act"]

            row = {
                "candidate_rank": candidate_rank,
                "step": step,
                "state": state,
                "balanced_refinement_forced": force_balanced_refinement,
                "balanced_refinement_reserved_steps": balanced_refinement_steps,
                "temperature": float(temperature),
                "soft_mask_sum": float(soft_mask.detach().sum().cpu()),
                "attack_utility": float(attack_utility.detach().cpu()),
                "mu_atk": float(cfg.mu_atk),
                "attack_shortfall": float(attack_shortfall.detach().cpu()),
                "d_act": None if d_act is None else float(d_act.detach().cpu()),
                "d_act_ratio": (
                    None
                    if d_act is None or epsilon_act is None
                    else float(d_act.detach().cpu())
                    / (float(epsilon_act.detach().cpu()) + cfg.eps)
                ),
                "r_atk": float(r_atk.detach().cpu()),
                "r_adp": None if r_adp is None else float(r_adp.detach().cpu()),
                "c_act": None if c_act is None else float(c_act.detach().cpu()),
                "epsilon_act": None if epsilon_act is None else float(epsilon_act.detach().cpu()),
                "lambda_act": lambda_act,
                "rho": rho,
                "direction_norm": direction_norm,
                "checkpoint_attack_utility": checkpoint["checkpoint_attack_utility"],
                "checkpoint_score": checkpoint["checkpoint_score"],
                "checkpoint_r_atk": checkpoint["checkpoint_r_atk"],
                "checkpoint_r_adp": checkpoint["checkpoint_r_adp"],
                "checkpoint_d_act": checkpoint["checkpoint_d_act"],
                "checkpoint_attack_floor_met": checkpoint["checkpoint_attack_floor_met"],
                "checkpoint_selected": checkpoint_selected,
                "checkpoint_fallback_selected": checkpoint_fallback_selected,
                "best_checkpoint_score": (
                    best_checkpoint_score if best_checkpoint_step > 0 else None
                ),
                "best_checkpoint_step": best_checkpoint_step,
                "fallback_checkpoint_score": fallback_checkpoint_score,
                "fallback_checkpoint_step": fallback_checkpoint_step,
                **step_info,
            }
            row["step_time_sec"] = time.perf_counter() - step_start
            row["candidate_elapsed_sec"] = time.perf_counter() - candidate_start
            history.append(row)
            if step in snapshot_steps:
                snapshots.append(
                    self._make_trigger_snapshot(
                        candidate_rank=candidate_rank,
                        candidate=candidate,
                        step=step,
                        state=state,
                        alpha=alpha,
                        values=values,
                        lower=lower_d,
                        upper=upper_d,
                        min_budget=min_budget,
                        metrics=row,
                    )
                )
            if cfg.log_interval > 0 and step % cfg.log_interval == 0:
                if row["d_act"] is None:
                    constraint_text = "D=disabled"
                    residual_text = f"r_atk={row['r_atk']:.4f}"
                else:
                    constraint_text = f"D={row['d_act']:.4f}/{row['epsilon_act']:.4f}"
                    residual_text = f"r=({row['r_atk']:.4f},{row['r_adp']:.4f})"
                print(
                    f"[cand {candidate_rank} | {step:03d}/{cfg.outer_steps}] "
                    f"state={state} U={row['attack_utility']:.4f}/{cfg.mu_atk:.4f} "
                    f"{constraint_text} {residual_text} "
                    f"|m~|={row['soft_mask_sum']:.2f}"
                    f"{self._format_step_info(row)} "
                    f"step_time={format_seconds(row['step_time_sec'])} "
                    f"elapsed={format_seconds(row['candidate_elapsed_sec'])}",
                    flush=True,
                )

            del working_model

        use_eligible_checkpoint = cfg.use_best_checkpoint and best_alpha is not None and best_values is not None
        if cfg.use_best_checkpoint:
            selected_alpha = best_alpha if use_eligible_checkpoint else fallback_alpha
            selected_values = best_values if use_eligible_checkpoint else fallback_values
            selected_checkpoint_step = best_checkpoint_step if use_eligible_checkpoint else fallback_checkpoint_step
            selected_checkpoint_score = (
                best_checkpoint_score if use_eligible_checkpoint else fallback_checkpoint_score
            )
            selected_checkpoint_metrics = (
                best_checkpoint_metrics if use_eligible_checkpoint else fallback_checkpoint_metrics
            )
        else:
            selected_alpha = alpha.detach()
            selected_values = values.detach()
            selected_checkpoint_step = cfg.outer_steps
            selected_checkpoint_score = None
            selected_checkpoint_metrics = {}

        # Recover the discrete trigger. This threshold-then-budget rule is the
        # implementation variant documented in trigger.py, not exact Top_b.
        hard_mask = discretize_threshold_then_budget(
            selected_alpha,
            threshold=cfg.mask_threshold,
            budget=candidate.budget,
            min_budget=min_budget,
        )
        final_values = self._clip_and_snap_values(selected_values, lower_d, upper_d)
        final_eval_start = time.perf_counter()
        final_metrics = self._evaluate_hard_trigger_proxy(hard_mask, final_values, epsilon_act)
        final_metrics["final_proxy_eval_time_sec"] = time.perf_counter() - final_eval_start
        final_proxy_selection_score = self._selection_score(final_metrics)
        final_proxy_attack_floor_met = final_metrics["final_attack_floor_met"]
        if cfg.use_best_checkpoint:
            selection_eligible = bool(use_eligible_checkpoint and final_proxy_attack_floor_met)
            selection_attack_utility = selected_checkpoint_metrics.get(
                "checkpoint_attack_utility",
                final_metrics["final_attack_utility"],
            )
            if not use_eligible_checkpoint:
                selection_ineligible_reason = "checkpoint_attack_floor"
            elif not final_proxy_attack_floor_met:
                selection_ineligible_reason = "final_attack_floor"
            else:
                selection_ineligible_reason = None
        else:
            selection_eligible = bool(final_proxy_attack_floor_met)
            selection_attack_utility = final_metrics["final_attack_utility"]
            selection_ineligible_reason = None if selection_eligible else "final_attack_floor"

        selection_score = (
            float(selected_checkpoint_score)
            if cfg.use_best_checkpoint
            else float(final_proxy_selection_score)
        )
        final_metrics["hard_mask_sum"] = int(hard_mask.sum().item())
        final_metrics["selection_score"] = selection_score
        final_metrics["selection_score_source"] = "checkpoint" if cfg.use_best_checkpoint else "final_proxy"
        final_metrics["selection_eligible"] = selection_eligible
        final_metrics["selection_ineligible_reason"] = selection_ineligible_reason
        final_metrics["selection_attack_utility"] = float(selection_attack_utility)
        final_metrics["selection_attack_floor"] = float(cfg.selection_attack_floor)
        final_metrics["selection_attack_weight"] = float(
            cfg.selection_attack_weight if cfg.uses_adp_constraint else 1.0
        )
        final_metrics["final_proxy_selection_score"] = float(final_proxy_selection_score)
        final_metrics["selected_checkpoint_step"] = int(selected_checkpoint_step)
        final_metrics["selected_checkpoint_score"] = float(
            selected_checkpoint_score if cfg.use_best_checkpoint else selection_score
        )
        final_metrics["selected_checkpoint_metrics"] = selected_checkpoint_metrics
        final_metrics["balanced_refinement_reserved_steps"] = int(balanced_refinement_steps)

        return CandidateRun(
            candidate_rank=candidate_rank,
            candidate=candidate,
            mask=hard_mask.detach().cpu(),
            values=final_values.detach().cpu(),
            logits=selected_alpha.detach().cpu(),
            snapshots=snapshots,
            history=history,
            final_metrics=final_metrics,
            selection_score=selection_score,
        )

    def _snapshot_steps(self, outer_steps: int) -> set[int]:
        requested = self.config.snapshot_trigger_steps or []
        steps: set[int] = set()
        for value in requested:
            step = int(value)
            if 0 <= step <= outer_steps:
                steps.add(step)
        return steps

    def _make_trigger_snapshot(
        self,
        candidate_rank: int,
        candidate: TriggerCandidate,
        step: int,
        state: str,
        alpha: torch.Tensor,
        values: torch.Tensor,
        lower: torch.Tensor,
        upper: torch.Tensor,
        min_budget: int,
        metrics: dict | None = None,
    ) -> dict:
        cfg = self.config
        hard_mask = discretize_threshold_then_budget(
            alpha.detach(),
            threshold=cfg.mask_threshold,
            budget=candidate.budget,
            min_budget=min_budget,
        )
        final_values = self._clip_and_snap_values(values.detach(), lower, upper)
        extra = {
            "step": int(step),
            "state": state,
            "candidate_rank": int(candidate_rank),
            "candidate_stage0_score": float(candidate.score),
            "candidate_stage0_tap": float(candidate.tap),
            "candidate_stage0_tap_norm": float(candidate.tap_norm),
            "candidate_budget": int(candidate.budget),
            "hard_mask_sum": int(hard_mask.sum().item()),
        }
        if metrics:
            for key in (
                "attack_utility",
                "attack_shortfall",
                "d_act",
                "d_act_ratio",
                "r_atk",
                "r_adp",
                "epsilon_act",
                "checkpoint_attack_utility",
                "checkpoint_score",
                "checkpoint_d_act",
                "checkpoint_r_atk",
                "checkpoint_r_adp",
            ):
                value = metrics.get(key)
                if value is None or isinstance(value, (bool, int, float, str)):
                    extra[key] = value
        return {
            "step": int(step),
            "candidate_rank": int(candidate_rank),
            "mask": hard_mask.detach().cpu(),
            "values": final_values.detach().cpu(),
            "logits": alpha.detach().cpu(),
            "extra": extra,
        }

    def _should_reject_repair_jump(
        self,
        state: str,
        current_d: float | None,
        reference_d: float | None,
    ) -> bool:
        if state != "adp_repair" or current_d is None or reference_d is None:
            return False
        if not torch.isfinite(torch.tensor(current_d)):
            return True
        cfg = self.config
        allowed_d = reference_d * (1.0 + cfg.adp_repair_max_d_jump_ratio) + cfg.adp_repair_max_d_jump_abs
        return current_d > allowed_d

    @staticmethod
    def _prepare_discrete_feature_values(
        discrete_feature_values: dict[int, torch.Tensor] | None,
    ) -> dict[int, torch.Tensor]:
        if not discrete_feature_values:
            return {}
        prepared = {}
        for idx, values in discrete_feature_values.items():
            allowed = values.detach().cpu().float().flatten()
            allowed = allowed[torch.isfinite(allowed)]
            if allowed.numel() == 0:
                continue
            prepared[int(idx)] = torch.unique(allowed).sort().values
        return prepared

    def _clip_and_snap_values(
        self,
        values: torch.Tensor,
        lower: torch.Tensor,
        upper: torch.Tensor,
    ) -> torch.Tensor:
        clipped = clip_values(values, lower, upper)
        if not self.discrete_feature_values:
            return clipped
        snapped = clipped.clone()
        for idx, allowed_cpu in self.discrete_feature_values.items():
            if idx < 0 or idx >= snapped.numel():
                continue
            allowed = allowed_cpu.to(snapped.device)
            nearest = torch.argmin((allowed - snapped[idx]).abs())
            snapped[idx] = allowed[nearest]
        return snapped

    def _checkpoint_metrics(
        self,
        attack_utility: torch.Tensor,
        d_act: float | None,
        epsilon_act: torch.Tensor | None,
        attack_shortfall: torch.Tensor | None = None,
    ) -> dict:
        cfg = self.config
        attack = self._safe_float(attack_utility)
        r_atk = self._safe_float(attack_shortfall) if attack_shortfall is not None else max(0.0, cfg.mu_atk - attack)
        if cfg.uses_adp_constraint:
            if d_act is None or epsilon_act is None:
                raise RuntimeError("ADP checkpoint scoring requires D_act and epsilon_act.")
            eps_act = self._safe_float(epsilon_act)
            r_adp = max(0.0, d_act / (eps_act + cfg.eps) - 1.0)
        else:
            r_adp = None
        score = self._weighted_selection_score(attack, r_atk, r_adp)
        floor_met = self._attack_floor_met(attack)
        if (
            cfg.uses_adp_constraint
            and r_adp is not None
            and r_atk <= cfg.attack_diagnosis_tol
            and r_adp <= cfg.diagnosis_tol
        ):
            score += cfg.feasibility_bonus
        return {
            "checkpoint_attack_utility": attack,
            "checkpoint_d_act": None if d_act is None else float(d_act),
            "checkpoint_r_atk": r_atk,
            "checkpoint_r_adp": r_adp,
            "checkpoint_attack_floor": float(cfg.selection_attack_floor),
            "checkpoint_attack_floor_met": floor_met,
            "checkpoint_selection_attack_weight": float(
                cfg.selection_attack_weight if cfg.uses_adp_constraint else 1.0
            ),
            "checkpoint_score": float(score),
        }

    def _weighted_selection_score(
        self,
        attack: float,
        r_atk: float,
        r_adp: float | None,
    ) -> float:
        cfg = self.config
        if not cfg.uses_adp_constraint:
            return float(attack)
        score = cfg.selection_attack_weight * attack
        score -= cfg.selection_attack_penalty * r_atk
        score -= cfg.selection_adp_penalty * float(r_adp or 0.0)
        return float(score)

    def _attack_floor_met(self, attack: float) -> bool:
        cfg = self.config
        return bool(attack + cfg.eps >= cfg.selection_attack_floor)

    def _prepare_direction(self, direction: Direction) -> tuple[Direction, float]:
        cfg = self.config
        alpha = torch.nan_to_num(direction.alpha, nan=0.0, posinf=0.0, neginf=0.0).clamp(-10.0, 10.0)
        values = torch.nan_to_num(direction.values, nan=0.0, posinf=0.0, neginf=0.0).clamp(-10.0, 10.0)
        norm = torch.sqrt((alpha * alpha).sum() + (values * values).sum())
        if torch.isfinite(norm) and float(norm.detach().cpu()) > cfg.max_direction_norm:
            scale = cfg.max_direction_norm / (norm + cfg.eps)
            alpha = alpha * scale
            values = values * scale
            norm = torch.sqrt((alpha * alpha).sum() + (values * values).sum())
        norm_float = float(norm.detach().cpu()) if torch.isfinite(norm) else 0.0
        return Direction(alpha, values), norm_float

    def _apply_direction_update(
        self,
        state: str,
        direction: Direction,
        alpha: torch.Tensor,
        values: torch.Tensor,
        lower: torch.Tensor,
        upper: torch.Tensor,
        working_model: torch.nn.Module,
        x_clean: torch.Tensor,
        x_source: torch.Tensor,
        y_source: torch.Tensor,
        temperature: float,
        current_attack_utility: torch.Tensor,
        current_attack_shortfall: torch.Tensor,
        current_d_act: torch.Tensor | None,
    ) -> dict:
        cfg = self.config
        step_scale = 1.0
        proposed_d_act = None
        post_update_d_act = None
        proposed_attack_utility = None
        post_update_attack_utility = None
        proposed_attack_shortfall = None
        post_update_attack_shortfall = None
        accepted = True
        attack_update_accepted = True
        current_attack = self._safe_float(current_attack_utility)
        current_shortfall = self._safe_float(current_attack_shortfall)

        # Backtracking and jump guards are numerical safeguards around the paper
        # direction; they are not additional Method objectives.
        if state == "adp_repair" and cfg.adp_repair_backtracking_steps > 0:
            if current_d_act is None:
                raise RuntimeError("ADP repair requires the current D_act value.")
            accepted = False
            attack_update_accepted = False
            current_d = self._safe_float(current_d_act)
            tries = cfg.adp_repair_backtracking_steps + 1
            for attempt in range(tries):
                scale = 0.5**attempt
                proposal_alpha, proposal_values = self._propose_parameters(
                    alpha,
                    values,
                    direction,
                    lower,
                    upper,
                    scale,
                    eta_alpha_scale=cfg.adp_repair_eta_alpha_scale,
                    eta_v_scale=cfg.adp_repair_eta_v_scale,
                )
                proposal_d = self._proposal_d_act(
                    working_model, x_clean, x_source, proposal_alpha, proposal_values, temperature
                )
                proposal_attack, proposal_shortfall = self._proposal_attack_signals(
                    working_model=working_model,
                    x_source=x_source,
                    y_source=y_source,
                    alpha=proposal_alpha,
                    values=proposal_values,
                    temperature=temperature,
                )
                proposed_d_act = proposal_d
                proposed_attack_utility = proposal_attack
                proposed_attack_shortfall = proposal_shortfall
                preserves_attack = proposal_attack >= current_attack - cfg.adp_repair_attack_tolerance
                allowed_increase = current_d * cfg.adp_repair_accept_tolerance + cfg.adp_repair_accept_tolerance
                required_drop = current_d * cfg.adp_repair_min_d_drop_ratio + cfg.adp_repair_min_d_drop_abs
                improves_d = proposal_d <= current_d + allowed_increase - required_drop
                if improves_d and preserves_attack:
                    step_scale = scale
                    post_update_d_act = proposal_d
                    post_update_attack_utility = proposal_attack
                    post_update_attack_shortfall = proposal_shortfall
                    accepted = True
                    attack_update_accepted = True
                    break
            if not accepted:
                step_scale = 0.0
                post_update_d_act = current_d
                post_update_attack_utility = current_attack
                post_update_attack_shortfall = current_shortfall

        elif state == "attack_establishment" and cfg.attack_backtracking_steps > 0:
            attack_update_accepted = False
            tries = cfg.attack_backtracking_steps + 1
            for attempt in range(tries):
                scale = 0.5**attempt
                proposal_alpha, proposal_values = self._propose_parameters(
                    alpha, values, direction, lower, upper, scale
                )
                proposal_attack, proposal_shortfall = self._proposal_attack_signals(
                    working_model=working_model,
                    x_source=x_source,
                    y_source=y_source,
                    alpha=proposal_alpha,
                    values=proposal_values,
                    temperature=temperature,
                )
                proposed_attack_utility = proposal_attack
                proposed_attack_shortfall = proposal_shortfall
                if proposal_attack >= current_attack - cfg.attack_accept_tolerance:
                    step_scale = scale
                    post_update_attack_utility = proposal_attack
                    post_update_attack_shortfall = proposal_shortfall
                    attack_update_accepted = True
                    break
            if not attack_update_accepted:
                step_scale = 0.0
                post_update_attack_utility = current_attack
                post_update_attack_shortfall = current_shortfall

        with torch.no_grad():
            # Eq. (17): alpha ascent and bounded v update; categorical features
            # are additionally snapped to legal observed values.
            eta_alpha_scale = cfg.adp_repair_eta_alpha_scale if state == "adp_repair" else 1.0
            eta_v_scale = cfg.adp_repair_eta_v_scale if state == "adp_repair" else 1.0
            alpha.add_(cfg.eta_alpha * eta_alpha_scale * step_scale * direction.alpha)
            values.add_(cfg.eta_v * eta_v_scale * step_scale * direction.values)
            alpha.copy_(torch.nan_to_num(alpha, nan=0.0, posinf=20.0, neginf=-20.0).clamp_(-20.0, 20.0))
            values.copy_(torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0))
            values.copy_(self._clip_and_snap_values(values, lower, upper))

        return {
            "step_scale": float(step_scale),
            "adp_repair_accepted": bool(accepted),
            "attack_update_accepted": bool(attack_update_accepted),
            "proposal_d_act": proposed_d_act,
            "post_update_d_act": post_update_d_act,
            "proposal_attack_utility": proposed_attack_utility,
            "post_update_attack_utility": post_update_attack_utility,
            "proposal_attack_shortfall": proposed_attack_shortfall,
            "post_update_attack_shortfall": post_update_attack_shortfall,
        }

    def _propose_parameters(
        self,
        alpha: torch.Tensor,
        values: torch.Tensor,
        direction: Direction,
        lower: torch.Tensor,
        upper: torch.Tensor,
        step_scale: float,
        eta_alpha_scale: float = 1.0,
        eta_v_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.config
        proposal_alpha = alpha.detach() + cfg.eta_alpha * eta_alpha_scale * step_scale * direction.alpha
        proposal_values = values.detach() + cfg.eta_v * eta_v_scale * step_scale * direction.values
        proposal_alpha = torch.nan_to_num(
            proposal_alpha, nan=0.0, posinf=20.0, neginf=-20.0
        ).clamp(-20.0, 20.0)
        proposal_values = torch.nan_to_num(proposal_values, nan=0.0, posinf=0.0, neginf=0.0)
        proposal_values = self._clip_and_snap_values(proposal_values, lower, upper)
        return proposal_alpha, proposal_values

    def _proposal_d_act(
        self,
        working_model: torch.nn.Module,
        x_clean: torch.Tensor,
        x_source: torch.Tensor,
        alpha: torch.Tensor,
        values: torch.Tensor,
        temperature: float,
    ) -> float:
        cfg = self.config
        with torch.no_grad():
            mask = gumbel_sigmoid(alpha, temperature, sample=False, eps=cfg.eps)
            x_triggered = apply_trigger(x_source, mask, values)
            d_act = activation_distribution_discrepancy(
                working_model, x_clean, x_triggered, cfg.act_layer_names
            )
        return self._safe_float(d_act)

    def _proposal_attack_signals(
        self,
        working_model: torch.nn.Module,
        x_source: torch.Tensor,
        y_source: torch.Tensor,
        alpha: torch.Tensor,
        values: torch.Tensor,
        temperature: float,
    ) -> tuple[float, float]:
        cfg = self.config
        with torch.no_grad():
            mask = gumbel_sigmoid(alpha, temperature, sample=False, eps=cfg.eps)
            attack_utility, attack_shortfall = difficulty_weighted_attack_signals(
                working_model=working_model,
                clean_model=self.clean_model,
                x_source=x_source,
                y_source=y_source,
                mask=mask,
                values=values,
                target_label=cfg.target_label,
                mu_atk=cfg.mu_atk,
                eps=cfg.eps,
                weight_mode=cfg.difficulty_weight_mode,
                detach_weights=True,
            )
        return self._safe_float(attack_utility), self._safe_float(attack_shortfall)

    def _proposal_attack_utility(
        self,
        working_model: torch.nn.Module,
        x_source: torch.Tensor,
        y_source: torch.Tensor,
        alpha: torch.Tensor,
        values: torch.Tensor,
        temperature: float,
    ) -> float:
        attack_utility, _ = self._proposal_attack_signals(
            working_model=working_model,
            x_source=x_source,
            y_source=y_source,
            alpha=alpha,
            values=values,
            temperature=temperature,
        )
        return attack_utility

    @staticmethod
    def _safe_float(value: torch.Tensor) -> float:
        detached = value.detach()
        if not torch.isfinite(detached):
            return float("inf")
        return float(detached.cpu())

    @staticmethod
    def _format_step_info(row: dict) -> str:
        if row["state"] != "adp_repair":
            if row["state"] == "attack_establishment" and not row.get("attack_update_accepted", True):
                return " attack_guard=held"
            return ""
        if row.get("jump_guard_triggered"):
            reference = row.get("jump_guard_reference_d")
            ref_text = "" if reference is None else f" ref={reference:.4f}"
            return f" jump_guard=rollback{ref_text}"
        post_update_d = row.get("post_update_d_act")
        d_text = "" if post_update_d is None else f" D_post={post_update_d:.4f}"
        post_update_u = row.get("post_update_attack_utility")
        u_text = "" if post_update_u is None else f" U_post={post_update_u:.4f}"
        if row["step_scale"] >= 0.999 and row["adp_repair_accepted"]:
            return d_text + u_text
        status = "accepted" if row["adp_repair_accepted"] else "held"
        return f" step_scale={row['step_scale']:.4f}({status}){d_text}{u_text}"

    def _evaluate_hard_trigger_proxy(
        self,
        mask: torch.Tensor,
        values: torch.Tensor,
        epsilon_act: torch.Tensor | None,
    ) -> dict:
        cfg = self.config
        source_filter = self.y_train != cfg.target_label
        x_clean, y_clean = sample_batch(self.x_train, self.y_train, cfg.train_batch_size, self.device)
        x_source, y_source = sample_batch(
            self.x_train, self.y_train, cfg.train_batch_size, self.device, label_filter=source_filter
        )
        mask_d = mask.to(self.device)
        values_d = values.to(self.device)
        # Re-run the inner adaptation for constrained candidate/checkpoint
        # selection after hard-mask recovery.
        working_model = inner_train_from_clean(
            clean_model=self.clean_model,
            x_clean=x_clean,
            y_clean=y_clean,
            x_source=x_source,
            y_source=y_source,
            mask=mask_d,
            values=values_d,
            target_label=cfg.target_label,
            beta_bd=cfg.beta_bd,
            steps=cfg.inner_steps,
            lr=cfg.inner_lr,
            weight_decay=cfg.inner_weight_decay,
            device=self.device,
        )
        with torch.enable_grad():
            attack_utility, attack_shortfall = difficulty_weighted_attack_signals(
                working_model=working_model,
                clean_model=self.clean_model,
                x_source=x_source,
                y_source=y_source,
                mask=mask_d,
                values=values_d,
                target_label=cfg.target_label,
                mu_atk=cfg.mu_atk,
                eps=cfg.eps,
                weight_mode=cfg.difficulty_weight_mode,
                detach_weights=True,
            )
            if cfg.uses_adp_constraint:
                if epsilon_act is None:
                    raise RuntimeError("Final ADP proxy evaluation requires epsilon_act.")
                x_triggered = apply_trigger(x_source, mask_d, values_d)
                d_act = activation_distribution_discrepancy(
                    working_model, x_clean, x_triggered, cfg.act_layer_names
                )
                r_atk, r_adp = diagnostic_scores(
                    attack_shortfall,
                    d_act,
                    epsilon_act,
                    cfg.eps,
                )
            else:
                d_act = None
                r_atk = torch.relu(attack_shortfall)
                r_adp = None
        attack_value = float(attack_utility.detach().cpu())
        metrics = {
            "final_attack_utility": attack_value,
            "final_attack_shortfall": float(attack_shortfall.detach().cpu()),
            "final_d_act": None if d_act is None else float(d_act.detach().cpu()),
            "final_r_atk": float(r_atk.detach().cpu()),
            "final_r_adp": None if r_adp is None else float(r_adp.detach().cpu()),
            "final_attack_floor": float(cfg.selection_attack_floor),
            "final_attack_floor_met": self._attack_floor_met(attack_value),
            "final_adp_feasible": (
                None
                if r_adp is None
                else bool(float(r_adp.detach().cpu()) <= cfg.diagnosis_tol)
            ),
            "final_attack_feasible": bool(float(r_atk.detach().cpu()) <= cfg.attack_diagnosis_tol),
        }
        del working_model
        return metrics

    def _selection_score(self, metrics: dict) -> float:
        cfg = self.config
        if not cfg.uses_adp_constraint:
            return float(metrics["final_attack_utility"])
        feasible = metrics["final_attack_feasible"] and metrics["final_adp_feasible"]
        score = self._weighted_selection_score(
            metrics["final_attack_utility"],
            metrics["final_r_atk"],
            metrics["final_r_adp"],
        )
        if feasible:
            score += cfg.feasibility_bonus
        return float(score)

    def _print_stage0_table(self, candidates: list[TriggerCandidate]) -> None:
        print("Stage 0 top-K candidates:")
        for idx, candidate in enumerate(candidates, start=1):
            selected_idx = torch.where(candidate.mask > 0.5)[0].tolist()
            names = [self.feature_names[j] if j < len(self.feature_names) else f"feature_{j}" for j in selected_idx]
            print(
                f"  #{idx}: score={candidate.score:.4f}, "
                f"TAP={candidate.tap:.4f}, TAP_norm={candidate.tap_norm:.4f}, "
                f"budget={candidate.budget}, "
                f"features={names}"
            )

    def _print_candidate_final(self, run: CandidateRun) -> None:
        metrics = run.final_metrics
        if metrics["final_d_act"] is None:
            constraint_text = "D=disabled"
            residual_text = f"r_atk={metrics['final_r_atk']:.4f}"
        else:
            constraint_text = f"D={metrics['final_d_act']:.4f}"
            residual_text = (
                f"r=({metrics['final_r_atk']:.4f},{metrics['final_r_adp']:.4f})"
            )
        print(
            f"Candidate {run.candidate_rank} final hard-trigger proxy: "
            f"selection_score={run.selection_score:.4f}, "
            f"eligible={metrics.get('selection_eligible', True)}, "
            f"proxy_score={metrics.get('final_proxy_selection_score', run.selection_score):.4f}, "
            f"U={metrics['final_attack_utility']:.4f}/{self.config.mu_atk:.4f}, "
            f"floor={self.config.selection_attack_floor:.4f}, "
            f"{constraint_text}, "
            f"{residual_text}, "
            f"|m|={metrics['hard_mask_sum']}, "
            f"ckpt_step={metrics.get('selected_checkpoint_step', 'last')}"
        )

    def _print_trigger_details(self, mask: torch.Tensor, values: torch.Tensor) -> None:
        selected_idx = torch.where(mask.detach().cpu() > 0.5)[0].tolist()
        print("Final trigger details:")
        for idx in selected_idx:
            name = self.feature_names[idx] if idx < len(self.feature_names) else f"feature_{idx}"
            print(f"  feature[{idx}] {name}: v={float(values[idx]):.6f}")
