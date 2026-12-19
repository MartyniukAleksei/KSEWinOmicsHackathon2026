"""Inference branch for the fine-tuned RNA-FM (M4 v2 / v3).

The branch contract is the one `src/predict.py` defines: given a list of
sequences it returns ``{cell: np.ndarray}`` in **log2** scale. Composition
across branches and the shared calibration (`s = 0.20`) stay in `predict.py`;
nothing here touches them.

`torch` and `multimolecule` are imported **inside** the methods, never at module
scope, because `environment.yml` deliberately omits them: a laptop without a GPU
stack must still be able to run `src/predict.py` on the LightGBM branch. Asking
for this branch without the packages raises a readable error; *not* asking for
it costs nothing, and `available()` is a pure filesystem check.

Checkpoint layout (written by `work/ft/train_v3.py`, one directory per fold):

    artifacts/rnafm/<protocol>_s<seed>_f<fold>/model.pt

Each `model.pt` holds only the trainable weights (top `unfreeze_top` backbone
layers + ScalarMix + head) plus the per-fold target standardisation (`mu`,
`sd`) and scalar-feature standardisation (`sc_mu`, `sc_sd`). The frozen bottom
of the backbone comes from the pretrained `multimolecule/rnafm` snapshot, so the
checkpoints stay small. Predictions are averaged over every checkpoint found,
in sorted path order, which makes the result independent of directory order.
"""

from __future__ import annotations

import glob
import math
import os
from typing import Sequence

import numpy as np

MODEL_ID = "multimolecule/rnafm"
DEFAULT_CKPT_DIR = "artifacts/rnafm"
MAX_TOKENS = 1026
BATCH_SIZE = 8

_TORCH_HINT = (
    "The rnafm branch needs PyTorch and multimolecule, which environment.yml "
    "deliberately does not install (inference must stay runnable on a laptop). "
    "Install them with\n"
    "    .venv/bin/pip install torch multimolecule\n"
    "or drop the branch from the branch config and run the LightGBM branch alone."
)


def _import_torch():
    try:
        import torch  # noqa: F401
        from torch import nn  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(f"{_TORCH_HINT}\n\nunderlying error: {exc}") from exc
    return torch, nn


def _import_multimolecule():
    try:
        from multimolecule import RnaFmModel, RnaTokenizer
    except ImportError as exc:  # pragma: no cover
        raise ImportError(f"{_TORCH_HINT}\n\nunderlying error: {exc}") from exc
    return RnaFmModel, RnaTokenizer


def find_checkpoints(ckpt_dir: str) -> list[str]:
    """Every `model.pt` under `ckpt_dir`, in sorted order (determinism)."""
    if not os.path.isdir(ckpt_dir):
        return []
    found = set(glob.glob(os.path.join(ckpt_dir, "model.pt")))
    found |= set(glob.glob(os.path.join(ckpt_dir, "*", "model.pt")))
    found |= set(glob.glob(os.path.join(ckpt_dir, "*", "*", "model.pt")))
    return sorted(found)


# ------------------------------------------------------------------ model
# Mirror of work/ft/train_v3.PredictorV3 (and v2, same module names). The class
# is duplicated rather than imported because work/ft/ is M4's training code,
# pinned to Colab paths; the state_dict key check in `_load_state` below fails
# loudly if the two ever drift apart.

def _build_predictor_cls():
    torch, nn = _import_torch()

    class PredictorV3(nn.Module):
        def __init__(self, backbone, n_cells: int, n_scalars: int = 2,
                     unfreeze_top: int = 4):
            super().__init__()
            self.backbone = backbone
            n_layers = backbone.config.num_hidden_layers + 1
            h = backbone.config.hidden_size
            self.layer_logits = nn.Parameter(torch.zeros(n_layers))
            self.attn_score = nn.Sequential(
                nn.Linear(h, h // 4),
                nn.Tanh(),
                nn.Linear(h // 4, 1),
            )
            feat_dim = 5 * h + n_scalars
            self.trunk = nn.Sequential(
                nn.LayerNorm(feat_dim),
                nn.Dropout(0.25),
                nn.Linear(feat_dim, 512),
                nn.GELU(),
                nn.Dropout(0.20),
            )
            self.reg_head = nn.Linear(512, n_cells)
            self.clf_head = nn.Linear(512, n_cells)

        def forward(self, x, mask, scalars):
            out = self.backbone(input_ids=x, attention_mask=mask,
                                output_hidden_states=True)
            hs = torch.stack(out.hidden_states, dim=0)
            w = torch.softmax(self.layer_logits, dim=0).view(-1, 1, 1, 1)
            hidden = (hs * w).sum(dim=0)

            lengths = mask.sum(dim=1)
            pos = torch.arange(hidden.size(1), device=x.device).unsqueeze(0)
            nuc_mask = (pos >= 1) & (pos < (lengths.unsqueeze(1) - 1))
            nuc_f = nuc_mask.float().unsqueeze(-1)

            mean_pool = (hidden * nuc_f).sum(dim=1) / nuc_f.sum(dim=1).clamp(min=1.0)
            max_pool = hidden.masked_fill(~nuc_mask.unsqueeze(-1), -1e4).max(dim=1).values

            attn_logits = self.attn_score(hidden).squeeze(-1).masked_fill(~nuc_mask, -1e4)
            attn_w = torch.softmax(attn_logits, dim=1).unsqueeze(-1)
            attn_pool = (hidden * attn_w).sum(dim=1)

            m5_f = (nuc_mask & (pos <= 100)).float().unsqueeze(-1)
            pool_5p = (hidden * m5_f).sum(dim=1) / m5_f.sum(dim=1).clamp(min=1.0)

            m3_f = (nuc_mask & (pos >= (lengths.unsqueeze(1) - 101))).float().unsqueeze(-1)
            pool_3p = (hidden * m3_f).sum(dim=1) / m3_f.sum(dim=1).clamp(min=1.0)

            feats = torch.cat([mean_pool, max_pool, attn_pool, pool_5p, pool_3p,
                               scalars], dim=-1)
            z = self.trunk(feats)
            return self.reg_head(z), self.clf_head(z)

    return PredictorV3


# ----------------------------------------------------------------- branch

class RnaFmBranch:
    """One registered branch; see `src/predict.py` for how it is wired in."""

    def __init__(self, name: str = "rnafm", ckpt_dir: str = DEFAULT_CKPT_DIR,
                 device: str = "cpu", batch_size: int = BATCH_SIZE,
                 model_id: str = MODEL_ID, **_ignored):
        self.name = name
        self.ckpt_dir = ckpt_dir
        self.device = device
        self.batch_size = int(batch_size)
        self.model_id = model_id

    # -- availability -----------------------------------------------------

    def available(self) -> bool:
        return bool(find_checkpoints(self.ckpt_dir))

    def why_unavailable(self) -> str:
        return (f"no RNA-FM checkpoint under {self.ckpt_dir}/ "
                f"(expected <protocol>_s<seed>_f<fold>/model.pt)")

    # -- inference --------------------------------------------------------

    def predict_log2(self, sequences: Sequence[str],
                     cells: Sequence[str]) -> dict[str, np.ndarray]:
        torch, _ = _import_torch()
        RnaFmModel, RnaTokenizer = _import_multimolecule()

        paths = find_checkpoints(self.ckpt_dir)
        if not paths:
            raise FileNotFoundError(self.why_unavailable())

        torch.manual_seed(0)
        device = torch.device(self.device)

        tokenizer = RnaTokenizer.from_pretrained(self.model_id)
        pad_id = tokenizer.pad_token_id
        ids = [tokenizer(str(s).upper().replace("T", "U"),
                         add_special_tokens=True)["input_ids"]
               for s in sequences]
        longest = max(len(i) for i in ids)
        if longest > MAX_TOKENS:
            raise ValueError(
                f"sequence tokenises to {longest} > {MAX_TOKENS} positions; "
                f"RNA-FM would truncate it silently")

        raw_scalars = np.array(
            [[math.log(len(s) / 600.0),
              (str(s).upper().count("G") + str(s).upper().count("C")) / max(len(s), 1)]
             for s in sequences], dtype=np.float32)

        backbone = RnaFmModel.from_pretrained(self.model_id)
        predictor_cls = _build_predictor_cls()
        first = torch.load(paths[0], map_location="cpu", weights_only=False)
        model = predictor_cls(backbone, n_cells=len(first["cells"]),
                              n_scalars=raw_scalars.shape[1],
                              unfreeze_top=int(first.get("unfreeze_top", 4)))
        model.to(device).eval()
        pristine = {k: v.clone() for k, v in model.state_dict().items()}

        total = np.zeros((len(sequences), len(first["cells"])), dtype=np.float64)
        for path in paths:
            ck = first if path == paths[0] else torch.load(
                path, map_location="cpu", weights_only=False)
            ck_cells = list(ck["cells"])
            if ck_cells != list(first["cells"]):
                raise ValueError(f"{path} has cells {ck_cells}, expected "
                                 f"{list(first['cells'])}")
            model.load_state_dict(pristine, strict=True)
            self._load_state(model, ck["trainable_state"], path)

            sc_mu = np.asarray(ck["sc_mu"], dtype=np.float32).reshape(1, -1)
            sc_sd = np.asarray(ck["sc_sd"], dtype=np.float32).reshape(1, -1)
            scalars = ((raw_scalars - sc_mu) / sc_sd).astype(np.float32)
            mu = np.asarray(ck["mu"], dtype=np.float64)
            sd = np.asarray(ck["sd"], dtype=np.float64)

            total += self._forward_all(torch, model, device, ids, scalars,
                                       pad_id) * sd + mu

        mean = total / float(len(paths))
        order = {c: i for i, c in enumerate(first["cells"])}
        missing = [c for c in cells if c not in order]
        if missing:
            raise ValueError(f"RNA-FM checkpoints have no head for {missing}; "
                             f"they cover {list(first['cells'])}")
        return {c: np.ascontiguousarray(mean[:, order[c]]) for c in cells}

    # -- helpers ----------------------------------------------------------

    @staticmethod
    def _load_state(model, trainable_state, path: str) -> None:
        own = set(model.state_dict().keys())
        unexpected = sorted(set(trainable_state) - own)
        if unexpected:
            raise ValueError(
                f"{path} carries weights this branch has no slot for, e.g. "
                f"{unexpected[:5]}. src/branch_rnafm.PredictorV3 has drifted "
                f"from work/ft/train_v3.PredictorV3 — reconcile them.")
        model.load_state_dict(trainable_state, strict=False)

    def _forward_all(self, torch, model, device, ids, scalars, pad_id) -> np.ndarray:
        n_cells = model.reg_head.out_features
        out = np.zeros((len(ids), n_cells), dtype=np.float64)
        with torch.no_grad():
            for start in range(0, len(ids), self.batch_size):
                chunk = list(range(start, min(start + self.batch_size, len(ids))))
                width = max(len(ids[j]) for j in chunk)
                x = torch.full((len(chunk), width), pad_id, dtype=torch.long)
                mask = torch.zeros_like(x)
                for row, j in enumerate(chunk):
                    x[row, : len(ids[j])] = torch.as_tensor(ids[j])
                    mask[row, : len(ids[j])] = 1
                sc = torch.as_tensor(scalars[chunk], dtype=torch.float32)
                reg, _ = model(x.to(device), mask.to(device), sc.to(device))
                out[chunk] = reg.double().cpu().numpy()
        return out


def make_branch(**spec) -> RnaFmBranch:
    """Factory registered under the kind `rnafm` in `src/predict.py`."""
    return RnaFmBranch(**spec)
