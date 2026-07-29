# Activation adapters for the monitored layer set S_act in Eqs. (3), (8), and
# (9). These wrappers expose comparable named representations for FTT, TabNet,
# and SAINT without changing their architectures or inference pipelines.
import copy

import torch
import torch.nn as nn
from einops import repeat


def empty_categories(batch_size: int, device: torch.device) -> torch.Tensor:
    return torch.empty(batch_size, 0, dtype=torch.long, device=device)


def _input_for_activation(x: torch.Tensor) -> torch.Tensor:
    if x.requires_grad:
        return x
    return x.detach().requires_grad_(True)


# FTT activation taps: final CLS and the representation before the last
# classifier layer, matching the paper's implementation details.
class ConvertedFTTCore(nn.Module):
    model_name = "ftt"

    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_num = x.float()
        x_cat = empty_categories(x_num.shape[0], x_num.device)
        return self.core(x_cat, x_num)

    def forward_with_activations(
        self,
        x: torch.Tensor,
        layer_names: list[str] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        layer_names = layer_names or ["cls", "penultimate"]
        x_num = _input_for_activation(x.float())
        x_cat = empty_categories(x_num.shape[0], x_num.device)

        if x_cat.shape[-1] != self.core.num_categories:
            raise ValueError(
                f"FTTransformer expects {self.core.num_categories} categorical inputs, "
                f"but converted ADP path provides {x_cat.shape[-1]}."
            )

        pieces = []
        if self.core.num_unique_categories > 0:
            x_cat = x_cat + self.core.categories_offset
            pieces.append(self.core.categorical_embeds(x_cat))
        if self.core.num_continuous > 0:
            pieces.append(self.core.numerical_embedder(x_num))

        if not pieces:
            raise ValueError("FTTransformer received no categorical or continuous tokens.")

        tokens = torch.cat(pieces, dim=1)
        cls_tokens = repeat(self.core.cls_token, "1 1 d -> b 1 d", b=tokens.shape[0])
        tokens = torch.cat((cls_tokens, tokens), dim=1)
        tokens, _ = self.core.transformer(tokens, return_attn=True)

        cls = tokens[:, 0]
        penultimate = cls
        to_logits_layers = list(self.core.to_logits)
        for layer in to_logits_layers[:-1]:
            penultimate = layer(penultimate)
        logits = to_logits_layers[-1](penultimate)

        available = {
            "input": x_num,
            "cls": cls,
            "penultimate": penultimate,
            "token_mean": tokens[:, 1:].mean(dim=1),
            "tokens_flat": tokens[:, 1:].flatten(start_dim=1),
            "logits": logits,
        }
        return logits, _select_activations(available, layer_names, fallback="penultimate")


# Original-feature-space FTT adapter used when categorical columns remain
# separate rather than passing through the converted numerical path.
class OriginalFTTCore(nn.Module):
    model_name = "ftt_original"

    def __init__(self, core: nn.Module, data_obj):
        super().__init__()
        self.core = core
        self.cat_idxs = [int(idx) for idx in getattr(data_obj, "cat_cols_idx", [])]
        self.num_idxs = [int(idx) for idx in getattr(data_obj, "num_cols_idx", [])]
        self.category_sizes = list(getattr(data_obj, "FTT_n_categories", ()))

    def _split_full_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        device = x.device
        if self.cat_idxs:
            cat_idx = torch.as_tensor(self.cat_idxs, dtype=torch.long, device=device)
            x_cat = x.index_select(1, cat_idx).round().long()
            for col_idx, size in enumerate(self.category_sizes):
                x_cat[:, col_idx].clamp_(0, int(size) - 1)
        else:
            x_cat = torch.empty(x.shape[0], 0, dtype=torch.long, device=device)

        if self.num_idxs:
            num_idx = torch.as_tensor(self.num_idxs, dtype=torch.long, device=device)
            x_num = x.index_select(1, num_idx).float()
        else:
            x_num = torch.empty(x.shape[0], 0, dtype=torch.float32, device=device)
        return x_cat, x_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_cat, x_num = self._split_full_features(x.float())
        return self.core(x_cat, x_num)

    def forward_with_activations(
        self,
        x: torch.Tensor,
        layer_names: list[str] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        layer_names = layer_names or ["cls", "penultimate"]
        x_full = _input_for_activation(x.float())
        x_cat, x_num = self._split_full_features(x_full)

        if x_cat.shape[-1] != self.core.num_categories:
            raise ValueError(
                f"FTTransformer expects {self.core.num_categories} categorical inputs, "
                f"but original CatBack path provides {x_cat.shape[-1]}."
            )

        pieces = []
        if self.core.num_unique_categories > 0:
            x_cat = x_cat + self.core.categories_offset
            pieces.append(self.core.categorical_embeds(x_cat))
        if self.core.num_continuous > 0:
            pieces.append(self.core.numerical_embedder(x_num))

        if not pieces:
            raise ValueError("FTTransformer received no categorical or continuous tokens.")

        tokens = torch.cat(pieces, dim=1)
        cls_tokens = repeat(self.core.cls_token, "1 1 d -> b 1 d", b=tokens.shape[0])
        tokens = torch.cat((cls_tokens, tokens), dim=1)
        tokens, _ = self.core.transformer(tokens, return_attn=True)

        cls = tokens[:, 0]
        penultimate = cls
        to_logits_layers = list(self.core.to_logits)
        for layer in to_logits_layers[:-1]:
            penultimate = layer(penultimate)
        logits = to_logits_layers[-1](penultimate)

        available = {
            "input": x_full,
            "cls": cls,
            "penultimate": penultimate,
            "token_mean": tokens[:, 1:].mean(dim=1),
            "tokens_flat": tokens[:, 1:].flatten(start_dim=1),
            "logits": logits,
        }
        return logits, _select_activations(available, layer_names, fallback="penultimate")


# TabNet exposes its summed decision representation as the penultimate layer
# monitored by D_act in the paper's implementation details.
class TabNetCore(nn.Module):
    model_name = "tabnet"

    def __init__(self, network: nn.Module):
        super().__init__()
        self.network = network

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self._forward_tabnet(x.float(), layer_names=[])
        return logits

    def forward_with_activations(
        self,
        x: torch.Tensor,
        layer_names: list[str] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        layer_names = layer_names or ["penultimate"]
        x_model = _input_for_activation(x.float())
        logits, internals = self._forward_tabnet(x_model, layer_names=layer_names)
        available = {
            "input": x_model,
            **internals,
            "logits": logits,
        }
        return logits, _select_activations(available, layer_names, fallback="penultimate")

    def _forward_tabnet(
        self,
        x: torch.Tensor,
        layer_names: list[str],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x = _sanitize_tensor(x.float())
        embedded = self.network.embedder(x)
        tabnet = self.network.tabnet

        normalized = tabnet.encoder.initial_bn(embedded)
        batch_size = normalized.shape[0]
        prior = torch.ones((batch_size, tabnet.encoder.attention_dim), device=normalized.device)
        att = tabnet.encoder.initial_splitter(normalized)[:, tabnet.encoder.n_d :]

        steps_output = []
        masks = []
        for step in range(tabnet.encoder.n_steps):
            mask = tabnet.encoder.att_transformers[step](prior, att)
            masks.append(mask)
            prior = torch.mul(tabnet.encoder.gamma - mask, prior)
            feature_mask = torch.matmul(mask, tabnet.encoder.group_attention_matrix)
            masked_x = torch.mul(feature_mask, normalized)
            out = tabnet.encoder.feat_transformers[step](masked_x)
            decision = torch.relu(out[:, : tabnet.encoder.n_d])
            steps_output.append(decision)
            att = out[:, tabnet.encoder.n_d :]

        step_tensor = torch.stack(steps_output, dim=1)
        penultimate = step_tensor.sum(dim=1)
        if tabnet.is_multi_task:
            raise ValueError("ADP TabNet adapter does not support multi-task TabNet outputs.")
        logits = tabnet.final_mapping(penultimate)

        internals = {
            "cls": penultimate,
            "penultimate": penultimate,
            "decision": penultimate,
            "token_mean": step_tensor.mean(dim=1),
            "tokens_flat": step_tensor.flatten(start_dim=1),
        }
        if "mask_mean" in layer_names and masks:
            internals["mask_mean"] = torch.stack(masks, dim=1).mean(dim=1)
        return logits, internals


# SAINT activation taps: CLS and penultimate representations in S_act.
class SAINTCore(nn.Module):
    model_name = "saint"

    def __init__(self, core: nn.Module, cat_idxs: list[int], con_idxs: list[int]):
        super().__init__()
        self.core = core
        self.cat_idxs = list(cat_idxs)
        self.con_idxs = list(con_idxs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_activations(x, ["penultimate"])
        return logits

    def forward_with_activations(
        self,
        x: torch.Tensor,
        layer_names: list[str] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        layer_names = layer_names or ["cls", "penultimate"]
        x_model = _input_for_activation(x.float())
        x_categ, x_cont, cat_mask, con_mask = self._split_and_mask(x_model)
        _, x_categ_enc, x_cont_enc = self._embed_data_mask(
            x_categ=x_categ,
            x_cont=x_cont,
            cat_mask=cat_mask,
            con_mask=con_mask,
        )
        reps = self.core.transformer(x_categ_enc, x_cont_enc)
        cls = reps[:, 0, :]
        logits = self.core.mlpfory(cls)

        available = {
            "input": x_model,
            "cls": cls,
            "penultimate": cls,
            "token_mean": reps.mean(dim=1),
            "tokens_flat": reps.flatten(start_dim=1),
            "logits": logits,
        }
        return logits, _select_activations(available, layer_names, fallback="penultimate")

    def _split_and_mask(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        device = x.device
        x_mask = (~x.isnan()).int()

        if self.cat_idxs:
            cat_idx = torch.as_tensor(self.cat_idxs, dtype=torch.long, device=device)
            x_categ = x.index_select(1, cat_idx).long()
            cat_mask = x_mask.index_select(1, cat_idx).long()
        else:
            x_categ = torch.empty(x.shape[0], 0, dtype=torch.long, device=device)
            cat_mask = torch.empty(x.shape[0], 0, dtype=torch.long, device=device)

        if self.con_idxs:
            con_idx = torch.as_tensor(self.con_idxs, dtype=torch.long, device=device)
            x_cont = x.index_select(1, con_idx).float()
            con_mask = x_mask.index_select(1, con_idx).long()
        else:
            x_cont = torch.empty(x.shape[0], 0, dtype=torch.float32, device=device)
            con_mask = torch.empty(x.shape[0], 0, dtype=torch.long, device=device)

        cls_token = torch.zeros((x.shape[0], 1), dtype=torch.long, device=device)
        cls_mask = torch.ones((x.shape[0], 1), dtype=torch.long, device=device)
        x_categ = torch.cat([cls_token, x_categ], dim=1)
        cat_mask = torch.cat([cls_mask, cat_mask], dim=1)
        return x_categ, x_cont, cat_mask, con_mask

    def _embed_data_mask(
        self,
        x_categ: torch.Tensor,
        x_cont: torch.Tensor,
        cat_mask: torch.Tensor,
        con_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = x_cont.device if x_cont.numel() else x_categ.device
        model = self.core

        x_categ = x_categ + model.categories_offset.type_as(x_categ)
        x_categ_enc = model.embeds(x_categ)

        n_rows, n_cont = x_cont.shape
        if model.cont_embeddings != "MLP":
            raise ValueError("SAINT ADP adapter expects MLP continuous embeddings.")
        x_cont_enc = torch.empty(n_rows, n_cont, model.dim, device=device)
        for idx in range(model.num_continuous):
            x_cont_enc[:, idx, :] = model.simple_MLP[idx](x_cont[:, idx])

        cat_mask_temp = cat_mask + model.cat_mask_offset.type_as(cat_mask)
        con_mask_temp = con_mask + model.con_mask_offset.type_as(con_mask)
        cat_mask_temp = model.mask_embeds_cat(cat_mask_temp)
        con_mask_temp = model.mask_embeds_cont(con_mask_temp)

        x_categ_enc = x_categ_enc.clone()
        x_cont_enc = x_cont_enc.clone()
        x_categ_enc[cat_mask == 0] = cat_mask_temp[cat_mask == 0]
        x_cont_enc[con_mask == 0] = con_mask_temp[con_mask == 0]
        return x_categ, x_categ_enc, x_cont_enc


# Select only the representations requested by S_0 or S_act.
def _select_activations(
    available: dict[str, torch.Tensor],
    layer_names: list[str],
    fallback: str,
) -> dict[str, torch.Tensor]:
    activations = {}
    for name in layer_names:
        activations[name] = available.get(name, available[fallback])
    return activations


def _sanitize_tensor(x: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)


def make_core_adapter(model_wrapper, model_name: str, model_space: str = "converted") -> nn.Module:
    name = model_name.lower()
    if name == "ftt":
        if model_space == "original":
            return OriginalFTTCore(model_wrapper.get_model("original"), model_wrapper.data_obj)
        return ConvertedFTTCore(model_wrapper.get_model("converted"))
    if name == "tabnet":
        tabnet_core = model_wrapper.get_model()
        if not hasattr(tabnet_core, "network") or tabnet_core.network is None:
            raise ValueError("TabNet network is not initialized. Train or load the model before ADP optimization.")
        return TabNetCore(tabnet_core.network)
    if name == "saint":
        return SAINTCore(model_wrapper.get_model(), model_wrapper.cat_idxs, model_wrapper.con_idxs)
    raise ValueError(f"Unsupported ADP model: {model_name}")


def model_logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if isinstance(x, (tuple, list)):
        return model(*x)
    return model(_sanitize_tensor(x.float()))


# Uniform entry point used by candidate proximity and D_act calculations.
def model_forward_with_activations(
    model: nn.Module,
    x: torch.Tensor,
    layer_names: list[str] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if hasattr(model, "forward_with_activations"):
        if isinstance(x, (tuple, list)):
            return model.forward_with_activations(*x, layer_names=layer_names)
        return model.forward_with_activations(x.float(), layer_names)
    logits = model_logits(model, x)
    activations = {"input": x.float(), "logits": logits}
    names = layer_names or ["input"]
    return logits, _select_activations(activations, names, fallback="input")


def clone_model_core(model: nn.Module, device: torch.device) -> nn.Module:
    cloned = copy.deepcopy(model)
    cloned.to(device)
    return cloned


def default_layer_names(model_name: str) -> str:
    name = model_name.lower()
    if name == "tabnet":
        return "penultimate"
    return "cls,penultimate"
