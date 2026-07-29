# Paper module (1): Trigger-Guided Model Optimization, the inner problem in
# Eqs. (4) and (6). The current trigger is fixed while a clone of theta_0 is
# adapted on clean and triggered non-target mini-batches.
import torch
import torch.nn as nn
from torch.nn.modules.batchnorm import _BatchNorm

from .model_interface import clone_model_core, model_logits
from .trigger import apply_trigger


def _freeze_batch_norm_stats(model: torch.nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, _BatchNorm):
            module.eval()


def _sanitize_model_parameters(model: torch.nn.Module) -> None:
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(
                torch.nan_to_num(parameter, nan=0.0, posinf=1e4, neginf=-1e4).clamp_(-1e4, 1e4)
            )


# Approximate theta*_k from the clean reference parameters for one outer step.
def inner_train_from_clean(
    clean_model: torch.nn.Module,
    x_clean: torch.Tensor,
    y_clean: torch.Tensor,
    x_source: torch.Tensor,
    y_source: torch.Tensor,
    mask: torch.Tensor,
    values: torch.Tensor,
    target_label: int,
    beta_bd: float,
    steps: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
) -> torch.nn.Module:
    # Restart from theta_0 at every outer iteration, as stated in the Method.
    model = clone_model_core(clean_model, device)
    model.train()
    _freeze_batch_norm_stats(model)
    if steps <= 0:
        model.eval()
        return model

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    y_target = torch.full_like(y_source, fill_value=target_label, device=device)

    for _ in range(steps):
        _sanitize_model_parameters(model)
        optimizer.zero_grad(set_to_none=True)
        clean_logits = model_logits(model, x_clean)
        x_triggered = apply_trigger(x_source, mask.detach(), values.detach())
        x_triggered = torch.nan_to_num(x_triggered, nan=0.0, posinf=1e6, neginf=-1e6)
        bd_logits = model_logits(model, x_triggered)
        loss_clean = criterion(clean_logits, y_clean)
        loss_bd = criterion(bd_logits, y_target)
        # Eq. (6): clean CE + beta times triggered-source target-label CE.
        loss = loss_clean + beta_bd * loss_bd
        if not torch.isfinite(loss):
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        _sanitize_model_parameters(model)

    model.eval()
    return model
