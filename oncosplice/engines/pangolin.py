"""Pangolin (Zeng & Li 2022) splice-site predictor adapter.

Self-contained: the network is an MIT-clean re-implementation of the published
Pangolin architecture (see :mod:`oncosplice.engines._pangolin_arch`), and the
trained weights are fetched into the oncosplice weight cache.

What Pangolin predicts — and why this adapter changed in 3.3.0
--------------------------------------------------------------
Each network emits 12 channels: four tissues (heart, liver, brain, testis) ×
(a 2-way splice softmax, then a usage sigmoid). Channel ``3t+1`` is
P(splice site) in tissue ``t`` and channel ``3t+2`` is splice-site *usage*.
**Pangolin does not distinguish donors from acceptors.** Up to 3.2.x this
adapter labelled channels ``[1,4,7,10]`` "acceptor" and ``[2,5,8,11]`` "donor",
so the "donor" track was really usage, and every acceptor showed up as a strong
donor.

The released weights are 40 files ``final.{j}.{i}.3``: index ``i`` is the head
the model was fine-tuned for (``i = 2t`` → P(splice) of tissue ``t``,
``i = 2t+1`` → usage of tissue ``t``) and ``j ∈ 1..5`` are replicate
checkpoints. Following the upstream scorer, P(splice) for tissue ``t`` is the
mean over ``j`` of channel ``3t+1`` from the ``i = 2t`` models only (other
models' outputs on that channel come from heads they were not trained for).
The per-position score is the max over tissues.

Site type is then assigned from the sequence (``site_types="motif"``, default):
the score goes to the **donor** track where the base is the last exonic base
before a ``GT``/``GC`` intron start, and to the **acceptor** track where it is the
first exonic base after an ``AG`` intron end — the SpliceAI labelling convention
that oncosplice's annotation sets use. ``site_types="both"`` instead copies
P(splice) into both tracks (type-agnostic), and ``metric="usage"`` reports the
usage heads instead of P(splice).

Input sequences are transcript-oriented (seqmat reverse-complements minus-strand
genes), so the motif check is always done on the sense strand.
"""
from __future__ import annotations

import functools
import warnings
from pathlib import Path
from typing import List, Literal, Sequence

import numpy as np

from ._common import encode, pick_device, predict_tiled, torch_ensemble_forward
from .base import SplicingPrediction, SplicingPredictor

N_TISSUES = 4
_CHECKPOINTS = range(1, 6)


def _model_index(tissue: int, metric: str) -> int:
    return 2 * tissue + (1 if metric == "usage" else 0)


def _channel(tissue: int, metric: str) -> int:
    return 3 * tissue + (2 if metric == "usage" else 1)


@functools.lru_cache(maxsize=4)
def _load_models(weights_dir: str, device: str, metric: str) -> tuple:
    """Return ``((tissue, model), ...)`` for the heads of ``metric``."""
    import torch

    from ._pangolin_arch import build_pangolin_class

    Pangolin_cls = build_pangolin_class()
    out, missing = [], []
    for t in range(N_TISSUES):
        i = _model_index(t, metric)
        for j in _CHECKPOINTS:
            wp = Path(weights_dir) / f"final.{j}.{i}.3"
            if not wp.exists():
                missing.append(wp.name)
                continue
            m = Pangolin_cls().to(device)
            m.load_state_dict(torch.load(wp, map_location=device, weights_only=True))
            m.eval()
            out.append((t, m))
    if not out:
        raise RuntimeError(f"No Pangolin weight files (final.j.i.3) found in {weights_dir}.")
    if missing:
        warnings.warn(
            f"Pangolin: missing {len(missing)} weight file(s) for metric={metric!r}: "
            f"{missing[:5]}{'...' if len(missing) > 5 else ''}; tissue averages use "
            f"the checkpoints that exist.",
            RuntimeWarning, stacklevel=3,
        )
    return tuple(out)


def assign_site_types(seq: str, cl: int, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a type-agnostic splice score into (acceptor, donor) by motif.

    ``seq`` is the padded input (``cl`` context each side); ``score`` covers the
    biological region. Position ``p`` (biological index) sits at ``cl + p`` in
    ``seq``.

    - donor:    ``seq[x+1:x+3]`` is ``GT`` or ``GC`` (last exonic base before the intron)
    - acceptor: ``seq[x-2:x]``   is ``AG``          (first exonic base after the intron)
    """
    codes = encode(seq)                       # A=1 C=2 G=3 T=4
    n = len(score)
    x = np.arange(cl, cl + n)
    nxt1, nxt2 = codes[x + 1], codes[x + 2]
    prv2, prv1 = codes[x - 2], codes[x - 1]
    is_donor = (nxt1 == 3) & ((nxt2 == 4) | (nxt2 == 2))   # G then T|C
    is_acceptor = (prv2 == 1) & (prv1 == 3)                 # A then G
    acceptor = np.where(is_acceptor, score, 0.0).astype(np.float32)
    donor = np.where(is_donor, score, 0.0).astype(np.float32)
    return acceptor, donor


class Pangolin(SplicingPredictor):
    """Pangolin (multi-tissue) adapter. See the module docstring for semantics."""

    name = "pangolin"
    _CONTEXT = 5000  # network crops CL=10000 → 5,000 bp each side

    def __init__(
        self,
        weights_dir: str | None = None,
        device: str | None = None,
        n_ensemble: int | None = None,
        *,
        metric: Literal["splice", "usage"] = "splice",
        site_types: Literal["motif", "both"] = "motif",
        max_tiles: int = 16,
    ):
        if metric not in ("splice", "usage"):
            raise ValueError(f"metric must be 'splice' or 'usage', got {metric!r}")
        if site_types not in ("motif", "both"):
            raise ValueError(f"site_types must be 'motif' or 'both', got {site_types!r}")
        self._dir_override = Path(weights_dir) if weights_dir else None
        self._device_override = device
        # n_ensemble=k → first k replicate checkpoints per tissue (None → all 5).
        self._n_ensemble = n_ensemble
        self._metric = metric
        self._site_types = site_types
        self._max_tiles = int(max_tiles)

    @property
    def context_length(self) -> int:
        return self._CONTEXT

    def is_available(self) -> bool:
        try:
            import torch  # noqa: F401
        except ImportError:
            return False
        return self._resolve_weights_dir() is not None

    def _resolve_weights_dir(self) -> Path | None:
        if self._dir_override is not None and self._dir_override.exists():
            return self._dir_override
        from ..weights import resolve_dir as _resolve
        d = _resolve("pangolin")
        return Path(d) if d is not None else None

    def _ensure_loaded(self):
        weights_dir = self._resolve_weights_dir()
        if weights_dir is None and self._dir_override is None:
            from ..weights import ensure_dir
            weights_dir = ensure_dir("pangolin")  # auto-downloads on a miss
        if weights_dir is None:
            raise RuntimeError(
                "Pangolin weights not found and could not be downloaded from "
                "the Hub. Check network / HF access, or run "
                "`oncosplice-download-weights pangolin`."
            )
        device = pick_device(self._device_override)
        models = _load_models(str(weights_dir), str(device), self._metric)
        if self._n_ensemble is not None:
            kept, seen = [], {}
            for t, m in models:
                if seen.get(t, 0) < self._n_ensemble:
                    kept.append((t, m))
                    seen[t] = seen.get(t, 0) + 1
            models = tuple(kept)
        return models, device

    def _tissue_scores(self, sequences: Sequence[str], models, device) -> List[np.ndarray]:
        """Per-sequence ``(L_bio, 4)`` tissue scores for the chosen metric."""
        per_tissue: List[List[np.ndarray]] = []
        for t in range(N_TISSUES):
            ms = [m for tt, m in models if tt == t]
            ch = _channel(t, self._metric)
            fwd = torch_ensemble_forward(ms, device, select=lambda _m, out, ch=ch: out[:, ch:ch + 1, :])
            per_tissue.append(predict_tiled(sequences, fwd, cl=self._CONTEXT, max_tiles=self._max_tiles))
        return [np.concatenate([per_tissue[t][k] for t in range(N_TISSUES)], axis=1)
                for k in range(len(sequences))]

    def predict_one(self, sequence: str) -> SplicingPrediction:
        return self.predict_batch([sequence])[0]

    def predict_batch(self, sequences: Sequence[str]) -> List[SplicingPrediction]:
        if not sequences:
            return []
        models, device = self._ensure_loaded()
        results: List[SplicingPrediction] = []
        for seq, tissues in zip(sequences, self._tissue_scores(sequences, models, device)):
            score = tissues.max(axis=1).astype(np.float32)
            if self._site_types == "both":
                results.append(SplicingPrediction(acceptor=score, donor=score.copy()))
            else:
                acc, don = assign_site_types(seq, self._CONTEXT, score)
                results.append(SplicingPrediction(acceptor=acc, donor=don))
        return results
