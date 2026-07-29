# Legacy FTT-only activation adapter retained for compatibility. The active
# multi-model S_act interface used by Eqs. (3), (8), and (9) is implemented in
# model_interface.py.
import copy

import torch
from einops import repeat


def empty_categories(batch_size: int, device: torch.device) -> torch.Tensor:
    return torch.empty(batch_size, 0, dtype=torch.long, device=device)


def ftt_logits(model: torch.nn.Module, x_num: torch.Tensor) -> torch.Tensor:
    x_cat = empty_categories(x_num.shape[0], x_num.device)
    return model(x_cat, x_num)


def ftt_forward_with_activations(
    model: torch.nn.Module,
    x_num: torch.Tensor,
    layer_names: list[str] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    layer_names = layer_names or ["cls", "penultimate"]
    x_cat = empty_categories(x_num.shape[0], x_num.device)

    if x_cat.shape[-1] != model.num_categories:
        raise ValueError(
            f"FTTransformer expects {model.num_categories} categorical inputs, "
            f"but converted ADP path provides {x_cat.shape[-1]}."
        )

    pieces = []
    if model.num_unique_categories > 0:
        x_cat = x_cat + model.categories_offset
        pieces.append(model.categorical_embeds(x_cat))
    if model.num_continuous > 0:
        pieces.append(model.numerical_embedder(x_num))

    if not pieces:
        raise ValueError("FTTransformer received no categorical or continuous tokens.")

    tokens = torch.cat(pieces, dim=1)
    cls_tokens = repeat(model.cls_token, "1 1 d -> b 1 d", b=tokens.shape[0])
    tokens = torch.cat((cls_tokens, tokens), dim=1)
    tokens, _ = model.transformer(tokens, return_attn=True)

    cls = tokens[:, 0]
    penultimate = cls
    to_logits_layers = list(model.to_logits)
    for layer in to_logits_layers[:-1]:
        penultimate = layer(penultimate)
    logits = to_logits_layers[-1](penultimate)

    activations = {}
    if "cls" in layer_names:
        activations["cls"] = cls
    if "penultimate" in layer_names:
        activations["penultimate"] = penultimate
    if "token_mean" in layer_names:
        activations["token_mean"] = tokens[:, 1:].mean(dim=1)
    if "tokens_flat" in layer_names:
        activations["tokens_flat"] = tokens[:, 1:].flatten(start_dim=1)
    return logits, activations


def clone_ftt_core(model: torch.nn.Module, device: torch.device) -> torch.nn.Module:
    cloned = copy.deepcopy(model)
    cloned.to(device)
    return cloned
