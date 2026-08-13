#!/usr/bin/env python3
"""Unified, cached protein-LM embedding extraction with a pluggable pooling registry.

One entry point (:func:`extract_to_npz`) that:
- dedupes sequences
- reuses any already-cached vectors in the target npz (so re-runs are cheap)
- computes only the missing sequences with the right backend
- applies one or more *poolings* to the per-residue states
- writes the standard ``{embeddings, sequences, seq_to_index}`` npz schema

Backends yield a :class:`ResidueStack` per sequence instead of a pooled vector, so a
single forward pass can produce several pooling variants at once. Each variant is
written to its own ``.npz`` — and since the training framework treats every ``.npz``
as an independent feature source, the Optuna search can then pick the best pooling
(or the best *combination*) for you.

Backends: ``esm`` (fair-esm), ``esmc`` (EvolutionaryScale SDK), ``t5`` / ``ankh`` /
``bert`` / ``hf_auto`` (HF transformers), ``carp`` (sequence-models).
ProSST extraction needs structure tokens and is intentionally not auto-run here
(use the precomputed bank or ``scripts/embeds_scripts/extract_prosst_embeddings.py``).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..registry import PLM_REGISTRY, PLMSpec


def _device(force_cpu: bool = False) -> str:
    if force_cpu:
        return "cpu"
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


# --------------------------------------------------------------------------- #
# Residue stacks
# --------------------------------------------------------------------------- #


@dataclass
class ResidueStack:
    """Per-residue hidden states for one sequence.

    ``H`` is the span the *legacy* mean pooling used, which is backend-specific and
    may include a leading prompt token (ProstT5) or the special tokens a masked mean
    covered (ESM++). ``res_offset`` says where real residue 0 lives inside ``H``, so
    position-aware poolers can index residues correctly without changing what
    ``mean`` returns.
    """

    H: np.ndarray                      # (T, D) float32
    res_offset: int = 0                # residue p of the sequence == H[res_offset + p]
    cls: Optional[np.ndarray] = None   # BOS/CLS vector, if the backend has one

    def residues(self, seq_len: Optional[int] = None) -> np.ndarray:
        """The rows of ``H`` that correspond to real residues."""
        start = self.res_offset
        stop = self.H.shape[0] if seq_len is None else min(self.H.shape[0], start + seq_len)
        return self.H[start:stop]


@dataclass
class PoolContext:
    """Everything a pooler may need beyond the stack itself."""

    sequence: str
    wt_sequence: Optional[str] = None
    wt_residues: Optional[np.ndarray] = None    # (L_wt, D) real residues of the WT
    mut_sites: Optional[List[int]] = None       # 0-based, positions differing from WT
    sites: Optional[List[int]] = None           # 0-based, explicit fixed positions
    window: int = 5
    region: Optional[Tuple[int, int]] = None    # 0-based, half-open [start, stop)
    lse_tau: float = 1.0
    notes: Dict[str, int] = field(default_factory=dict)

    def flag(self, key: str) -> None:
        self.notes[key] = self.notes.get(key, 0) + 1


# --------------------------------------------------------------------------- #
# Pooling registry
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PoolSpec:
    name: str
    fn: Callable[[ResidueStack, PoolContext], np.ndarray]
    needs_wt: bool = False
    needs_cls: bool = False
    needs_sites: bool = False
    needs_region: bool = False
    params: Tuple[str, ...] = ()   # extra PoolContext fields that change the output
    doc: str = ""

    def recipe_keys(self, ctx: "PoolContext") -> Dict[str, object]:
        keys: Dict[str, object] = {}
        if self.needs_wt:
            keys["wt"] = ctx.wt_sequence
        if self.needs_sites:
            keys["sites"] = ctx.sites
        if self.needs_region:
            keys["region"] = list(ctx.region) if ctx.region else None
        for p in self.params:
            keys[p] = getattr(ctx, p)
        return keys


POOLERS: Dict[str, PoolSpec] = {}


def pooler(name: str, **kwargs):
    def deco(fn):
        POOLERS[name] = PoolSpec(name=name, fn=fn, doc=(fn.__doc__ or "").strip(), **kwargs)
        return fn

    return deco


def available_poolings() -> List[str]:
    return list(POOLERS)


# --- tier 0: parameter-free, whole-sequence ------------------------------- #


@pooler("mean")
def _p_mean(stack: ResidueStack, ctx: PoolContext) -> np.ndarray:
    """Global average over the backend's pooling span (the historical default)."""
    return stack.H.mean(0)


@pooler("max")
def _p_max(stack: ResidueStack, ctx: PoolContext) -> np.ndarray:
    """Per-channel maximum activation."""
    return stack.H.max(0)


@pooler("meanmax")
def _p_meanmax(stack: ResidueStack, ctx: PoolContext) -> np.ndarray:
    """Mean concatenated with max (2D)."""
    return np.concatenate([stack.H.mean(0), stack.H.max(0)])


@pooler("meanmaxmin")
def _p_meanmaxmin(stack: ResidueStack, ctx: PoolContext) -> np.ndarray:
    """Mean concatenated with max and min (3D). Cheapest real upgrade over mean."""
    return np.concatenate([stack.H.mean(0), stack.H.max(0), stack.H.min(0)])


@pooler("meanstd")
def _p_meanstd(stack: ResidueStack, ctx: PoolContext) -> np.ndarray:
    """Mean concatenated with the per-channel std across positions (2D)."""
    return np.concatenate([stack.H.mean(0), stack.H.std(0)])


@pooler("sum")
def _p_sum(stack: ResidueStack, ctx: PoolContext) -> np.ndarray:
    """Sum over positions — length-sensitive by construction."""
    return stack.H.sum(0)


@pooler("lse", params=("lse_tau",))
def _p_lse(stack: ResidueStack, ctx: PoolContext) -> np.ndarray:
    """Log-sum-exp pooling: a smooth interpolation between mean (large tau) and max."""
    tau = max(1e-6, float(ctx.lse_tau))
    z = stack.H / tau
    m = z.max(0, keepdims=True)
    return (tau * (m + np.log(np.exp(z - m).mean(0, keepdims=True)))).ravel()


@pooler("cls", needs_cls=True)
def _p_cls(stack: ResidueStack, ctx: PoolContext) -> np.ndarray:
    """The BOS/CLS token vector."""
    if stack.cls is None:
        raise ValueError("this backend produces no CLS/BOS token; drop the 'cls' pooling")
    return stack.cls


# --- tier 1: position-aware ------------------------------------------------ #


def _residues(stack: ResidueStack, ctx: PoolContext) -> np.ndarray:
    return stack.residues(len(ctx.sequence))


@pooler("region", needs_region=True)
def _p_region(stack: ResidueStack, ctx: PoolContext) -> np.ndarray:
    """Mean over a user-supplied residue range (active site, interface, …)."""
    R = _residues(stack, ctx)
    start, stop = ctx.region
    sub = R[max(0, start) : min(len(R), stop)]
    if len(sub) == 0:
        ctx.flag("region_empty")
        return R.mean(0)
    return sub.mean(0)


@pooler("mutpos", needs_wt=True)
def _p_mutpos(stack: ResidueStack, ctx: PoolContext) -> np.ndarray:
    """Mean over positions that differ from WT. Falls back to the global mean when
    there are none (the WT row itself) or the sequence is not WT-alignable."""
    R = _residues(stack, ctx)
    if not ctx.mut_sites:
        ctx.flag("mutpos_fallback_mean")
        return R.mean(0)
    return R[ctx.mut_sites].mean(0)


@pooler("mutdelta", needs_wt=True)
def _p_mutdelta(stack: ResidueStack, ctx: PoolContext) -> np.ndarray:
    """Residue-level delta at mutated sites: mean_i (h_i - h_i^WT).

    Unlike the framework's pooled ``delta`` feature mode, subtraction happens
    *before* pooling, so the local signal survives.
    """
    R = _residues(stack, ctx)
    if not ctx.mut_sites or ctx.wt_residues is None:
        ctx.flag("mutdelta_zero")
        return np.zeros(R.shape[1], dtype=np.float32)
    return (R[ctx.mut_sites] - ctx.wt_residues[ctx.mut_sites]).mean(0)


@pooler("mutglobal", needs_wt=True)
def _p_mutglobal(stack: ResidueStack, ctx: PoolContext) -> np.ndarray:
    """Mutated-site mean concatenated with the global mean (2D): local + context."""
    return np.concatenate([_p_mutpos(stack, ctx), stack.H.mean(0)])


@pooler("window", needs_wt=True, params=("window",))
def _p_window(stack: ResidueStack, ctx: PoolContext) -> np.ndarray:
    """Mean over a +/- w window around every mutated site."""
    R = _residues(stack, ctx)
    if not ctx.mut_sites:
        ctx.flag("window_fallback_mean")
        return R.mean(0)
    w = max(0, int(ctx.window))
    idx = sorted({j for p in ctx.mut_sites for j in range(max(0, p - w), min(len(R), p + w + 1))})
    return R[idx].mean(0)


def _check_sites(R: np.ndarray, ctx: PoolContext) -> None:
    over = [p for p in ctx.sites if p < 0 or p >= len(R)]
    if over:
        raise ValueError(
            f"site position(s) {over} (0-based) fall outside a sequence of length {len(R)}"
        )


@pooler("sitecat", needs_sites=True)
def _p_sitecat(stack: ResidueStack, ctx: PoolContext) -> np.ndarray:
    """Concatenated residue vectors at fixed positions — keeps site identity."""
    R = _residues(stack, ctx)
    _check_sites(R, ctx)
    return np.concatenate([R[p] for p in ctx.sites])


@pooler("sitedelta", needs_sites=True, needs_wt=True)
def _p_sitedelta(stack: ResidueStack, ctx: PoolContext) -> np.ndarray:
    """Concatenated (h_p - h_p^WT) at fixed positions."""
    R = _residues(stack, ctx)
    if ctx.wt_residues is None:
        raise ValueError("'sitedelta' needs a WT sequence")
    _check_sites(R, ctx)
    _check_sites(ctx.wt_residues, ctx)
    return np.concatenate([R[p] - ctx.wt_residues[p] for p in ctx.sites])


# --------------------------------------------------------------------------- #
# Backends: each yields one ResidueStack per input sequence, in order
# --------------------------------------------------------------------------- #


def _resolve_layer(layer: Optional[int], n_layers: int) -> int:
    """Map a user layer index onto ``0..n_layers`` (0 = embedding output)."""
    if layer is None or layer == -1:
        return n_layers
    if not (0 <= layer <= n_layers):
        raise ValueError(f"layer {layer} out of range for this model (0..{n_layers}, or -1 for last)")
    return int(layer)


def _embed_esm(spec: PLMSpec, sequences: List[str], batch_size: int, device: str,
               layer: Optional[int] = None) -> Iterator[ResidueStack]:
    import esm
    import torch

    load_fn = getattr(esm.pretrained, spec.model_id)
    model, alphabet = load_fn()
    model = model.eval().to(device)
    layer_idx = _resolve_layer(layer, model.num_layers)
    batch_converter = alphabet.get_batch_converter()
    with torch.no_grad():
        for i in range(0, len(sequences), batch_size):
            batch = sequences[i : i + batch_size]
            data = [(f"seq_{j}", s) for j, s in enumerate(batch)]
            _, _, tokens = batch_converter(data)
            tokens = tokens.to(device)
            reps = model(tokens, repr_layers=[layer_idx], return_contacts=False)["representations"][layer_idx]
            for j, seq in enumerate(batch):
                yield ResidueStack(
                    H=reps[j, 1 : 1 + len(seq)].float().cpu().numpy(),
                    res_offset=0,
                    cls=reps[j, 0].float().cpu().numpy(),
                )


def _embed_t5(spec: PLMSpec, sequences: List[str], batch_size: int, device: str,
              layer: Optional[int] = None) -> Iterator[ResidueStack]:
    import torch
    from transformers import T5EncoderModel, T5Tokenizer

    tokenizer = T5Tokenizer.from_pretrained(spec.model_id, do_lower_case=False)
    model = T5EncoderModel.from_pretrained(spec.model_id).eval().to(device)
    is_prostt5 = "prostt5" in spec.model_id.lower()
    prefix = "<AA2fold> " if is_prostt5 else ""
    # ProstT5 prepends a prompt token, so real residue 0 sits one row in.
    res_offset = 1 if is_prostt5 else 0
    want_hidden = layer is not None and layer != -1
    with torch.no_grad():
        for i in range(0, len(sequences), batch_size):
            batch = sequences[i : i + batch_size]
            spaced = [prefix + " ".join(re.sub(r"[UZOB]", "X", s)) for s in batch]
            enc = tokenizer(spaced, add_special_tokens=True, padding="longest", return_tensors="pt")
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            res = model(input_ids=ids, attention_mask=mask, output_hidden_states=want_hidden)
            if want_hidden:
                reps = res.hidden_states[_resolve_layer(layer, len(res.hidden_states) - 1)]
            else:
                reps = res.last_hidden_state
            for j, seq in enumerate(batch):
                length = int(mask[j].sum().item())
                # drop trailing EOS/special token; pooling span over real residues
                yield ResidueStack(
                    H=reps[j, : max(1, length - 1)].float().cpu().numpy(),
                    res_offset=res_offset,
                    cls=None,
                )


def _embed_bert(spec: PLMSpec, sequences: List[str], batch_size: int, device: str,
                layer: Optional[int] = None) -> Iterator[ResidueStack]:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(spec.model_id, do_lower_case=False)
    model = AutoModel.from_pretrained(spec.model_id).eval().to(device)
    want_hidden = layer is not None and layer != -1
    with torch.no_grad():
        for i in range(0, len(sequences), batch_size):
            batch = sequences[i : i + batch_size]
            spaced = [" ".join(re.sub(r"[UZOB]", "X", s)) for s in batch]
            enc = tokenizer(spaced, add_special_tokens=True, padding="longest", return_tensors="pt")
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            res = model(input_ids=ids, attention_mask=mask, output_hidden_states=want_hidden)
            if want_hidden:
                reps = res.hidden_states[_resolve_layer(layer, len(res.hidden_states) - 1)]
            else:
                reps = res.last_hidden_state
            for j in range(len(batch)):
                length = int(mask[j].sum().item())
                yield ResidueStack(  # skip CLS and trailing SEP
                    H=reps[j, 1 : max(2, length - 1)].float().cpu().numpy(),
                    res_offset=0,
                    cls=reps[j, 0].float().cpu().numpy(),
                )


def _embed_ankh(spec: PLMSpec, sequences: List[str], batch_size: int, device: str,
                layer: Optional[int] = None) -> Iterator[ResidueStack]:
    import torch
    from transformers import AutoTokenizer, T5EncoderModel

    tokenizer = AutoTokenizer.from_pretrained(spec.model_id)
    model = T5EncoderModel.from_pretrained(spec.model_id).eval().to(device)
    want_hidden = layer is not None and layer != -1
    with torch.no_grad():
        for i in range(0, len(sequences), batch_size):
            batch = [list(s) for s in sequences[i : i + batch_size]]
            enc = tokenizer.batch_encode_plus(
                batch, add_special_tokens=True, padding=True, is_split_into_words=True, return_tensors="pt"
            )
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            res = model(input_ids=ids, attention_mask=mask, output_hidden_states=want_hidden)
            if want_hidden:
                reps = res.hidden_states[_resolve_layer(layer, len(res.hidden_states) - 1)]
            else:
                reps = res.last_hidden_state
            for j in range(len(batch)):
                length = int(mask[j].sum().item())
                yield ResidueStack(
                    H=reps[j, : max(1, length - 1)].float().cpu().numpy(),
                    res_offset=0,
                    cls=None,
                )


def _find_esmc_python() -> Optional[str]:
    """Scan conda/venv prefixes for a Python that has the EvolutionaryScale ESM SDK."""
    import subprocess as _sp
    import os

    probe = (
        "from esm.models.esmc import ESMC; "
        "from esm.sdk.api import ESMProtein, LogitsConfig; "
        "print('ok')"
    )
    # common conda roots
    roots = [
        os.path.expanduser("~/miniconda3/envs"),
        os.path.expanduser("~/anaconda3/envs"),
        "/opt/anaconda3/envs",
        "/opt/miniconda3/envs",
    ]
    candidates: List[str] = []
    for root in roots:
        if not Path(root).is_dir():
            continue
        for entry in sorted(Path(root).iterdir()):
            py = entry / "bin" / "python3"
            if py.exists():
                candidates.append(str(py))
    # also check current env's python (may already have it)
    import sys
    candidates.insert(0, sys.executable)

    for py in candidates:
        try:
            r = _sp.run([py, "-c", probe], capture_output=True, timeout=10)
            if r.returncode == 0 and b"ok" in r.stdout:
                return py
        except Exception:
            continue
    return None


_ESMC_WORKER = r'''
import json, sys, numpy as np, torch
from pathlib import Path
from esm.models.esmc import ESMC
from esm.sdk.api import ESMProtein, LogitsConfig

sequences = json.loads(Path(sys.argv[1]).read_text())
model_id, device, out_dir, chunk = sys.argv[2], sys.argv[3], Path(sys.argv[4]), int(sys.argv[5])

client = ESMC.from_pretrained(model_id).to(device).eval()
cfg = LogitsConfig(sequence=True, return_embeddings=True)
buf, part = [], 0
with torch.no_grad():
    for seq in sequences:
        tensor = client.encode(ESMProtein(sequence=seq))
        emb = client.logits(tensor, cfg).embeddings[0].float().cpu().numpy()
        buf.append(emb.astype(np.float16))          # row 0 = BOS, row -1 = EOS
        if len(buf) >= chunk:
            np.savez(out_dir / f"part_{part:06d}.npz", **{str(i): a for i, a in enumerate(buf)})
            buf, part = [], part + 1
if buf:
    np.savez(out_dir / f"part_{part:06d}.npz", **{str(i): a for i, a in enumerate(buf)})
    part += 1
print(json.dumps({"parts": part}))
'''


def _embed_esmc(spec: PLMSpec, sequences: List[str], batch_size: int, device: str,
                layer: Optional[int] = None) -> Iterator[ResidueStack]:
    """ESM C / Cambrian via the EvolutionaryScale `esm` SDK (per-sequence).

    If the current Python doesn't have the SDK, auto-detects a conda env that
    does and runs extraction via subprocess — so ESM-C works transparently
    even when fair-esm is installed in the active env (they conflict). The
    subprocess streams residue stacks back through chunked .npz files rather
    than JSON, so memory and disk stay bounded.
    """
    if layer not in (None, -1):
        raise ValueError("the ESM-C SDK only exposes the final layer; use layer=-1")

    # --- try direct import first ---
    try:
        import torch
        from esm.models.esmc import ESMC
        from esm.sdk.api import ESMProtein, LogitsConfig
        _esmc_direct = True
    except (ImportError, ModuleNotFoundError):
        _esmc_direct = False

    if _esmc_direct:
        client = ESMC.from_pretrained(spec.model_id).to(device).eval()
        cfg = LogitsConfig(sequence=True, return_embeddings=True)
        with torch.no_grad():
            for seq in sequences:
                tensor = client.encode(ESMProtein(sequence=seq))
                emb = client.logits(tensor, cfg).embeddings
                yield ResidueStack(
                    H=emb[0, 1:-1].float().cpu().numpy(),
                    res_offset=0,
                    cls=emb[0, 0].float().cpu().numpy(),
                )
        return

    # --- subprocess fallback: find a Python that has the SDK ---
    esmc_py = _find_esmc_python()
    if esmc_py is None:
        raise RuntimeError(
            "ESM-C SDK not found in any conda env. "
            "Install it in a Python ≥3.10 environment:\n"
            "  conda create -n esmc python=3.10 -y\n"
            "  conda activate esmc\n"
            "  pip install esm httpx\n"
            "Then re-run — this tool will find it automatically."
        )

    import subprocess as _sp
    import tempfile

    print(f"[ESM-C] SDK not in current env, using: {esmc_py}")
    chunk = max(1, int(batch_size) * 8)
    with tempfile.TemporaryDirectory(prefix="esmc_") as tmp:
        tmp_path = Path(tmp)
        script_path = tmp_path / "worker.py"
        script_path.write_text(_ESMC_WORKER)
        seq_path = tmp_path / "sequences.json"
        seq_path.write_text(json.dumps(sequences))
        out_dir = tmp_path / "parts"
        out_dir.mkdir()

        r = _sp.run(
            [esmc_py, str(script_path), str(seq_path), spec.model_id, device, str(out_dir), str(chunk)],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"ESM-C subprocess failed:\n{r.stderr[-2000:]}")

        for part in sorted(out_dir.glob("part_*.npz")):
            data = np.load(part)
            for key in sorted(data.files, key=int):
                emb = np.asarray(data[key], dtype=np.float32)
                yield ResidueStack(H=emb[1:-1], res_offset=0, cls=emb[0])
            data.close()
            part.unlink(missing_ok=True)


def _embed_hf_auto(spec: PLMSpec, sequences: List[str], batch_size: int, device: str,
                   layer: Optional[int] = None) -> Iterator[ResidueStack]:
    """Generic HF model (e.g. ESM++ / Synthyra). The pooling span is every non-pad
    token, matching the attention-masked mean this backend has always used.

    Robust to models (like ESM++) that bundle their tokenizer as ``model.tokenizer``
    and aren't resolvable via ``AutoTokenizer.from_pretrained``.
    """
    import torch
    from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

    try:
        model = AutoModel.from_pretrained(spec.model_id, trust_remote_code=True)
    except Exception:
        model = AutoModelForMaskedLM.from_pretrained(spec.model_id, trust_remote_code=True)
    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(spec.model_id, trust_remote_code=True)
    model = model.eval().to(device)

    lead_ids = {i for i in (getattr(tokenizer, "cls_token_id", None),
                            getattr(tokenizer, "bos_token_id", None)) if i is not None}

    with torch.no_grad():
        for i in range(0, len(sequences), batch_size):
            batch = [re.sub(r"[UZOB]", "X", s) for s in sequences[i : i + batch_size]]
            enc = tokenizer(batch, add_special_tokens=True, padding=True, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items() if hasattr(v, "to")}
            res = model(**enc, output_hidden_states=True)
            if layer is not None and layer != -1:
                reps = res.hidden_states[_resolve_layer(layer, len(res.hidden_states) - 1)]
            else:
                reps = getattr(res, "last_hidden_state", None)
                if reps is None:
                    reps = res.hidden_states[-1]
            mask = enc["attention_mask"]
            ids = enc["input_ids"]
            for j in range(len(batch)):
                n_valid = int(mask[j].sum().item())
                n_lead = 1 if int(ids[j, 0]) in lead_ids else 0
                yield ResidueStack(
                    H=reps[j, :n_valid].float().cpu().numpy(),
                    res_offset=n_lead,
                    cls=reps[j, 0].float().cpu().numpy() if n_lead else None,
                )


def _embed_carp(spec: PLMSpec, sequences: List[str], batch_size: int, device: str,
                layer: Optional[int] = None) -> Iterator[ResidueStack]:
    """CARP via Microsoft sequence-models."""
    import torch
    from sequence_models.pretrained import load_model_and_alphabet

    if layer not in (None, -1):
        raise ValueError("layer selection is not wired up for the CARP backend; use layer=-1")

    model, collater = load_model_and_alphabet(spec.model_id)
    model = model.eval().to(device)
    with torch.no_grad():
        for i in range(0, len(sequences), batch_size):
            chunk = sequences[i : i + batch_size]
            batch = [[s] for s in chunk]
            x, = collater(batch)[:1]
            x = x.to(device)
            reps = model(x, repr_layers=[model.n_layers] if hasattr(model, "n_layers") else None)["representations"]
            rep = reps[max(reps)] if isinstance(reps, dict) else reps
            for j, s in enumerate(chunk):
                yield ResidueStack(H=rep[j, : len(s)].float().cpu().numpy(), res_offset=0, cls=None)


_BACKENDS: Dict[str, Callable[..., Iterator[ResidueStack]]] = {
    "esm": _embed_esm,
    "esmc": _embed_esmc,
    "t5": _embed_t5,
    "bert": _embed_bert,
    "ankh": _embed_ankh,
    "hf_auto": _embed_hf_auto,
    "carp": _embed_carp,
}


# --------------------------------------------------------------------------- #
# Cache-aware driver
# --------------------------------------------------------------------------- #


def _recipe(pooling: str, layer: Optional[int], ctx_keys: Dict[str, object]) -> str:
    """A stable string identifying how a bank's vectors were produced."""
    payload = {"pooling": pooling, "layer": -1 if layer is None else int(layer), **ctx_keys}
    return json.dumps(payload, sort_keys=True, default=str)


# Banks written before the pooling registry existed are mean over the final layer.
_LEGACY_RECIPE = _recipe("mean", -1, {})


def _load_cache(npz_path: Path, recipe: str) -> Dict[str, np.ndarray]:
    """Load a bank, but only reuse it when it was built with the same recipe.

    Banks written before pooling existed carry no ``recipe`` key; those are mean
    pooling over the final layer, so they are reused only for that recipe.
    """
    if not npz_path.exists():
        return {}
    try:
        data = np.load(npz_path, allow_pickle=True)
        stored = data["recipe"].item() if "recipe" in data.files else _LEGACY_RECIPE
        if str(stored) != recipe:
            print(f"[cache] {npz_path.name} was built with a different recipe — recomputing")
            return {}
        seqs = [str(s).strip() for s in data["sequences"].tolist()]
        emb = np.asarray(data["embeddings"], dtype=np.float32)
        return {s: emb[i] for i, s in enumerate(seqs)}
    except Exception:
        return {}


def _save(npz_path: Path, seq_to_vec: Dict[str, np.ndarray], recipe: str) -> None:
    sequences = list(seq_to_vec.keys())
    embeddings = np.asarray([seq_to_vec[s] for s in sequences], dtype=np.float32)
    seq_to_index = json.dumps({s: i for i, s in enumerate(sequences)})
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path, embeddings=embeddings,
        sequences=np.array(sequences, dtype=object), seq_to_index=seq_to_index,
        recipe=np.array(recipe, dtype=object),
    )


def resolve_output_path(output_npz: str | Path, pooling: str, n_poolings: int) -> Path:
    """One pooling keeps the requested filename; several get a ``__<pooling>`` suffix."""
    output_npz = Path(output_npz)
    if n_poolings == 1:
        return output_npz
    return output_npz.with_name(f"{output_npz.stem}__{pooling}{output_npz.suffix or '.npz'}")


def _parse_poolings(poolings: str | Sequence[str] | None) -> List[str]:
    if poolings is None:
        names = ["mean"]
    elif isinstance(poolings, str):
        names = [p.strip() for p in poolings.split(",") if p.strip()]
    else:
        names = [str(p).strip() for p in poolings if str(p).strip()]
    if not names:
        names = ["mean"]
    unknown = [n for n in names if n not in POOLERS]
    if unknown:
        raise ValueError(
            f"Unknown pooling(s): {', '.join(unknown)}. Available: {', '.join(POOLERS)}"
        )
    return list(dict.fromkeys(names))


def _mutated_sites(seq: str, wt: str) -> Optional[List[int]]:
    """0-based positions where ``seq`` differs from ``wt``; ``None`` if not alignable."""
    if len(seq) != len(wt):
        return None
    return [i for i, (a, b) in enumerate(zip(seq, wt)) if a != b]


def extract_to_npz(
    plm_name: str,
    sequences: List[str],
    output_npz: str | Path,
    batch_size: int = 8,
    force_cpu: bool = False,
    poolings: str | Sequence[str] | None = None,
    wt_sequence: Optional[str] = None,
    layer: Optional[int] = None,
    sites: Optional[Sequence[int]] = None,
    window: int = 5,
    region: Optional[Tuple[int, int]] = None,
    lse_tau: float = 1.0,
) -> Tuple[List[Path], int, int]:
    """Compute (with caching) embeddings for ``sequences`` and write one npz per pooling.

    ``sites`` and ``region`` are 0-based here; the CLI converts from 1-based input.
    Returns ``(paths, n_computed, n_from_cache)`` — ``n_from_cache`` counts unique
    sequences that were already present in *every* requested pooling's npz.
    """
    spec = PLM_REGISTRY.get(plm_name)
    if spec is None:
        raise ValueError(f"Unknown pLM '{plm_name}'. Known: {sorted(PLM_REGISTRY)}")
    backend = _BACKENDS.get(spec.backend)
    if backend is None:
        raise NotImplementedError(
            f"Backend '{spec.backend}' for '{plm_name}' is not auto-runnable here. "
            "Use a precomputed bank or the dedicated script in scripts/embeds_scripts/."
        )

    names = _parse_poolings(poolings)
    specs = [POOLERS[n] for n in names]
    site_list = sorted({int(p) for p in sites}) if sites else None

    if any(s.needs_wt for s in specs) and not wt_sequence:
        need = [s.name for s in specs if s.needs_wt]
        raise ValueError(f"pooling(s) {', '.join(need)} require wt_sequence")
    if any(s.needs_sites for s in specs) and not site_list:
        need = [s.name for s in specs if s.needs_sites]
        raise ValueError(f"pooling(s) {', '.join(need)} require sites")
    if any(s.needs_region for s in specs) and region is None:
        need = [s.name for s in specs if s.needs_region]
        raise ValueError(f"pooling(s) {', '.join(need)} require region")

    paths = {n: resolve_output_path(output_npz, n, len(names)) for n in names}
    if len(set(paths.values())) != len(paths):
        raise ValueError("pooling output paths collide; pass a path without a '__' suffix")

    wt_clean = str(wt_sequence).strip() if wt_sequence else None
    recipe_ctx = PoolContext(
        sequence="", wt_sequence=wt_clean, sites=site_list,
        window=window, region=region, lse_tau=lse_tau,
    )
    recipes = {s.name: _recipe(s.name, layer, s.recipe_keys(recipe_ctx)) for s in specs}

    clean = [str(s).strip() for s in sequences]
    unique = list(dict.fromkeys(clean))
    caches = {n: _load_cache(paths[n], recipes[n]) for n in names}

    missing_set = {s for s in unique if any(s not in caches[n] for n in names)}
    n_from_cache = len(unique) - len(missing_set)
    needs_wt_stack = any(s.needs_wt for s in specs)
    # The WT stack is needed to build deltas for *other* sequences, so recompute it
    # even when its own pooled vectors are already cached.
    to_compute = sorted(missing_set)
    if needs_wt_stack and wt_clean:
        to_compute = [wt_clean] + [s for s in to_compute if s != wt_clean]

    notes: Dict[str, int] = {}
    n_unalignable = 0
    if to_compute:
        device = _device(force_cpu=force_cpu)
        wt_residues: Optional[np.ndarray] = None
        for seq, stack in zip(to_compute, backend(spec, to_compute, batch_size, device, layer)):
            if needs_wt_stack and wt_clean and seq == wt_clean and wt_residues is None:
                wt_residues = stack.residues(len(seq))

            mut_sites = None
            if wt_clean:
                mut_sites = _mutated_sites(seq, wt_clean)
                if mut_sites is None:
                    n_unalignable += 1

            ctx = PoolContext(
                sequence=seq, wt_sequence=wt_clean, wt_residues=wt_residues,
                mut_sites=mut_sites, sites=site_list, window=window,
                region=region, lse_tau=lse_tau, notes=notes,
            )
            for pool_spec in specs:
                if seq in caches[pool_spec.name]:
                    continue
                vec = np.asarray(pool_spec.fn(stack, ctx), dtype=np.float32).ravel()
                caches[pool_spec.name][seq] = vec

        if needs_wt_stack and wt_clean and wt_residues is None:
            raise RuntimeError("WT residue stack was never produced — check that wt_sequence is valid")

    for name in names:
        dims = {v.shape[0] for v in caches[name].values()}
        if len(dims) > 1:
            raise RuntimeError(
                f"pooling '{name}' produced inconsistent dimensions {sorted(dims)}. "
                "This usually means an existing npz was built with different settings — "
                "delete it and re-extract."
            )
        _save(paths[name], caches[name], recipes[name])

    if n_unalignable:
        print(f"[warn] {n_unalignable} sequence(s) differ in length from WT; "
              "position-aware poolings fell back for those rows")
    for key, count in sorted(notes.items()):
        # counted per (sequence, pooler) pair, so composite poolers add their own tally
        print(f"[note] {key}: {count}")

    return [paths[n] for n in names], len(to_compute), n_from_cache


def extract_from_csv(
    plm_name: str,
    input_csv: str | Path,
    seq_col: str,
    output_npz: str | Path,
    batch_size: int = 8,
    force_cpu: bool = False,
    poolings: str | Sequence[str] | None = None,
    wt_sequence: Optional[str] = None,
    layer: Optional[int] = None,
    sites: Optional[Sequence[int]] = None,
    window: int = 5,
    region: Optional[Tuple[int, int]] = None,
    lse_tau: float = 1.0,
) -> Tuple[List[Path], int, int]:
    df = pd.read_csv(input_csv)
    if seq_col not in df.columns:
        raise ValueError(f"Sequence column '{seq_col}' not found in {input_csv}")
    sequences = df[seq_col].dropna().astype(str).tolist()
    return extract_to_npz(
        plm_name=plm_name, sequences=sequences, output_npz=output_npz,
        batch_size=batch_size, force_cpu=force_cpu, poolings=poolings,
        wt_sequence=wt_sequence, layer=layer, sites=sites, window=window,
        region=region, lse_tau=lse_tau,
    )
