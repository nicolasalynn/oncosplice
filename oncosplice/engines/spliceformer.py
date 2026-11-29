"""Spliceformer (Jónsson et al., Comms Bio 2024) adapter.

Spliceformer is a transformer-based splice-site predictor with a 40 kb input
context (CL_max=40000 → 20,000 bp on each side of the prediction region).

Self-contained: the model definition is vendored (MIT) at
:mod:`oncosplice.engines._vendor.spliceformer`, and the released checkpoint
ensemble is fetched into the oncosplice weight cache. No GitHub clone or
``SPLICEFORMER_REPO_DIR`` is required.

This adapter:

1. Resolves the weight directory via the oncosplice weight resolver
   (``~/.oncosplice/weights/spliceformer/`` etc.).
2. Loads the transformer-encoder checkpoint ensemble (files matching
   ``transformer_encoder_45k_*``) using the vendored ``SpliceFormer`` class.
3. Returns ``(acceptor, donor)`` probability arrays sliced to the biological
   region, matching the contract of the other adapters.
"""
from __future__ import annotations

import functools
import os
import warnings
from pathlib import Path
from typing import List, Optional, Sequence

from ._common import pick_device, predict_tiled, torch_ensemble_forward
from .base import SplicingPrediction, SplicingPredictor

# Pin to the base 45k ensemble only. The upstream repo also ships task-finetuned
# checkpoints (e.g. transformer_encoder_45k_finetune_rnasplice-blood_*); a looser
# glob would silently average those into the general-purpose ensemble.
_DEFAULT_GLOB = "transformer_encoder_45k_171022_*"

_CL_MAX = 40000


def _torch_load(path: Path, device: str):
    """Prefer the safe tensor-only unpickler; fall back loudly for old pickles."""
    import torch
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except Exception:  # noqa: BLE001 — older checkpoints pickle extra objects
        warnings.warn(
            f"Spliceformer checkpoint {path.name} could not be loaded with "
            f"weights_only=True; falling back to full unpickling. Only do this "
            f"for checkpoints from a source you trust.",
            RuntimeWarning, stacklevel=3,
        )
        return torch.load(path, map_location=device, weights_only=False)


@functools.lru_cache(maxsize=2)
def _load_models(weights_dir: str, device: str, model_glob: str) -> tuple:
    from ._vendor.spliceformer import SpliceFormer

    weight_paths = sorted(Path(weights_dir).glob(model_glob))
    models = []
    for wp in weight_paths:
        m = SpliceFormer(CL_max=_CL_MAX, determenistic=True).to(device)
        state = _torch_load(wp, device)
        # Strip "module." prefix if checkpoint came from DataParallel
        cleaned = {k.removeprefix("module."): v for k, v in state.items()}
        try:
            m.load_state_dict(cleaned, strict=True)
        except RuntimeError:
            # Some checkpoints carry an extra policy/value head the strict load
            # rejects. Fall back to non-strict, but surface exactly what didn't
            # match — a mismatch in the *prediction* head means garbage output.
            incompat = m.load_state_dict(cleaned, strict=False)
            serious = [
                k for k in (list(incompat.missing_keys) + list(incompat.unexpected_keys))
                if not k.startswith("policy")
            ]
            if serious:
                warnings.warn(
                    f"Spliceformer checkpoint {wp.name}: non-strict load with "
                    f"prediction-head key mismatches {serious[:8]}"
                    f"{'...' if len(serious) > 8 else ''} — output may be unreliable.",
                    RuntimeWarning, stacklevel=3,
                )
        m.eval()
        models.append(m)
    if not models:
        raise RuntimeError(f"No Spliceformer weights matched {model_glob} in {weights_dir}")
    return tuple(models)


class Spliceformer(SplicingPredictor):
    """Spliceformer 40k-context transformer ensemble.

    Attention makes the output depend on the whole 45-kb input tile, not just a
    fixed ±context window, so this model is **not translation-equivariant**:
    the engine therefore never slices a shared reference prediction for it
    (see :attr:`SplicingPredictor.translation_equivariant`).
    """

    name = "spliceformer"
    _CONTEXT = _CL_MAX // 2  # 20,000 bp each side
    translation_equivariant = False

    def __init__(
        self,
        weights_dir: Optional[str | os.PathLike] = None,
        device: Optional[str] = None,
        model_glob: str = _DEFAULT_GLOB,
        n_ensemble: int | None = None,
        max_tiles: int = 4,
    ):
        self._dir_override = Path(weights_dir) if weights_dir else None
        self._device_override = device
        self._model_glob = model_glob
        self._n_ensemble = n_ensemble     # k → first k checkpoints of the glob
        self._max_tiles = int(max_tiles)

    @property
    def context_length(self) -> int:
        return self._CONTEXT

    def is_available(self) -> bool:
        try:
            import einops  # noqa: F401  (required by SpliceFormer)
            import torch  # noqa: F401
        except ImportError:
            return False
        return self._resolve_weights_dir() is not None

    def _resolve_weights_dir(self) -> Path | None:
        if self._dir_override is not None and self._dir_override.exists():
            return self._dir_override
        from ..weights import resolve_dir as _resolve
        d = _resolve("spliceformer")
        if d is not None and any(Path(d).glob(self._model_glob)):
            return Path(d)
        return None

    def _ensure_loaded(self):
        weights_dir = self._resolve_weights_dir()
        if weights_dir is None and self._dir_override is None:
            from ..weights import ensure_dir
            weights_dir = ensure_dir("spliceformer")  # auto-downloads on a miss
        if weights_dir is None:
            raise RuntimeError(
                "Spliceformer weights not found. Run "
                "`oncosplice-download-weights spliceformer` or set "
                "ONCOSPLICE_WEIGHTS_DIR. Expected checkpoint files matching "
                f"{self._model_glob!r} in the spliceformer weight directory."
            )
        device = pick_device(self._device_override)
        models = _load_models(str(weights_dir), str(device), self._model_glob)
        return models[:self._n_ensemble], device

    def predict_one(self, sequence: str) -> SplicingPrediction:
        return self.predict_batch([sequence])[0]

    def predict_batch(self, sequences: Sequence[str]) -> List[SplicingPrediction]:
        # Tiled in 5-kb blocks with 20 kb of real flank each side — the 45-kb
        # layout the released `transformer_encoder_45k_*` checkpoints were
        # trained on — and batched across sequences.
        if not sequences:
            return []
        models, device = self._ensure_loaded()
        forward = torch_ensemble_forward(models, device)
        ys = predict_tiled(sequences, forward, cl=self._CONTEXT, max_tiles=self._max_tiles)
        return [SplicingPrediction(acceptor=y[:, 1], donor=y[:, 2]) for y in ys]
