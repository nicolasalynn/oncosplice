"""OpenSpliceAI (MANE-retrained PyTorch SpliceAI) adapter.

Model definitions and weight loading come from the upstream ``openspliceai``
package (its model class applies the 3-way softmax in ``forward``). Inference —
tiling, batching across sequences, ensemble averaging — goes through the shared
:func:`~oncosplice.engines._common.predict_tiled`, the same path every other
adapter uses, so all engines are tiled identically.
"""
from __future__ import annotations

import contextlib
import functools
import io
import warnings
from typing import List, Sequence

from ._common import pick_device, predict_tiled, torch_ensemble_forward
from .base import SplicingPrediction, SplicingPredictor

_CL_MAX = 10000


@functools.lru_cache(maxsize=4)
def _load_models(model_dir: str, device: str) -> tuple:
    """Load the ensemble once per ``(model_dir, device)``.

    The upstream ``openspliceai.predict.predict()`` reloads all five models from
    disk on every call (~2 s); caching here removes that, and keying the cache on
    its inputs means a second engine with another ``model_dir`` or ``device``
    really gets its own models.
    """
    import torch
    from openspliceai.predict import utils as _osa_utils
    from openspliceai.predict.predict import load_pytorch_models

    consts = _osa_utils.initialize_constants(_CL_MAX)
    with contextlib.redirect_stdout(io.StringIO()):     # upstream prints on load
        models, _params = load_pytorch_models(
            model_dir, torch.device(device), consts["SL"], _CL_MAX,
        )
    if len(models) != 5:
        warnings.warn(
            f"OpenSpliceAI expected a 5-model ensemble but loaded {len(models)} "
            f"from {model_dir}; results will differ from the canonical 5-model average.",
            RuntimeWarning, stacklevel=3,
        )
    for m in models:
        m.eval()
    return tuple(models)


class OpenSpliceAI(SplicingPredictor):
    """OpenSpliceAI PyTorch ensemble predictor (5-model ensemble)."""

    name = "openspliceai"
    _CONTEXT = _CL_MAX // 2  # 5,000 bp on each side of the prediction region

    def __init__(self, device: str | None = None, model_dir: str | None = None,
                 n_ensemble: int | None = None, max_tiles: int = 32):
        self._device_override = device
        self._model_dir_override = model_dir
        # n_ensemble=None → full 5-model ensemble (default); k → first k models.
        self._n_ensemble = n_ensemble
        self._max_tiles = int(max_tiles)

    @property
    def context_length(self) -> int:
        return self._CONTEXT

    def is_available(self) -> bool:
        try:
            import openspliceai  # noqa: F401
            import torch  # noqa: F401
            return True
        except ImportError:
            return False

    def _model_dir(self) -> str:
        if self._model_dir_override is not None:
            return str(self._model_dir_override)
        from ..weights import ensure_dir
        d = ensure_dir("openspliceai")       # env override → cache → Hub download
        if d is None:
            raise RuntimeError(
                "OpenSpliceAI weights not found and could not be downloaded "
                "from the Hub. Check network / HF access, or run "
                "`oncosplice-download-weights openspliceai`."
            )
        return str(d)

    def predict_one(self, sequence: str) -> SplicingPrediction:
        return self.predict_batch([sequence])[0]

    def predict_batch(self, sequences: Sequence[str]) -> List[SplicingPrediction]:
        if not sequences:
            return []
        device = pick_device(self._device_override)
        models = _load_models(self._model_dir(), str(device))[:self._n_ensemble]
        forward = torch_ensemble_forward(models, device)
        ys = predict_tiled(sequences, forward, cl=self._CONTEXT, max_tiles=self._max_tiles)
        return [SplicingPrediction(acceptor=y[:, 1], donor=y[:, 2]) for y in ys]
