"""SpliceAI weights, PyTorch architecture — Keras→PyTorch translated path.

This adapter runs the original Jaganathan-2019 SpliceAI weights inside a
PyTorch model class with plain ReLU activations (matching the Keras
architecture). It is *not* the same as :class:`OpenSpliceAI`:

- :class:`OpenSpliceAI` uses the *OpenSpliceAI* PyTorch model class
  (LeakyReLU) trained on MANE. Different training run.
- :class:`SpliceAIPyTorch` uses the *original SpliceAI* weights loaded into
  a plain-ReLU PyTorch architecture. Numerically equivalent to running the
  original Keras model (to within a few × 10⁻⁵), just on PyTorch.

Weights are ``spliceai{1..5}_torch.pt`` (the Keras→PyTorch translation),
resolved via the central weight resolver: ``$ONCOSPLICE_WEIGHTS_DIR`` override →
``~/.oncosplice/weights/spliceai_pytorch/`` cache → HuggingFace auto-download.
"""
from __future__ import annotations

import functools
import warnings
from pathlib import Path
from typing import List, Sequence

import numpy as np

from ._common import pick_device, predict_tiled, torch_ensemble_forward
from .base import SplicingPrediction, SplicingPredictor

# ----------------------------------------------------------------------------
# Model architecture — plain ReLU SpliceAI 10k
# ----------------------------------------------------------------------------

def _arch_10000():
    """Return (L, W, AR) for the 10000-nt SpliceAI architecture."""
    L = 32
    W = np.asarray([11, 11, 11, 11, 11, 11, 11, 11,
                    21, 21, 21, 21, 41, 41, 41, 41])
    AR = np.asarray([1, 1, 1, 1, 4, 4, 4, 4,
                     10, 10, 10, 10, 25, 25, 25, 25])
    return L, W, AR


def _build_model_class():
    """Return the SpliceAI_ReLU model class. Imports torch lazily."""
    import torch.nn as nn
    import torch.nn.functional as F

    class _ReLUResidualUnit(nn.Module):
        def __init__(self, l, w, ar):
            super().__init__()
            self.batchnorm1 = nn.BatchNorm1d(l, eps=1e-3)
            self.batchnorm2 = nn.BatchNorm1d(l, eps=1e-3)
            self.relu1 = nn.ReLU()
            self.relu2 = nn.ReLU()
            self.conv1 = nn.Conv1d(l, l, w, dilation=ar, padding=(w - 1) * ar // 2)
            self.conv2 = nn.Conv1d(l, l, w, dilation=ar, padding=(w - 1) * ar // 2)

        def forward(self, x, y):
            out = self.conv1(self.relu1(self.batchnorm1(x)))
            out = self.conv2(self.relu2(self.batchnorm2(out)))
            return x + out, y

    class _Cropping1D(nn.Module):
        def __init__(self, cropping):
            super().__init__()
            self.cropping = cropping

        def forward(self, x):
            c0, c1 = self.cropping
            return x[:, :, c0:-c1] if c1 > 0 else x[:, :, c0:]

    class _Skip(nn.Module):
        def __init__(self, l):
            super().__init__()
            self.conv = nn.Conv1d(l, l, 1)

        def forward(self, x, y):
            return x, self.conv(x) + y

    class SpliceAI_ReLU(nn.Module):
        """SpliceAI architecture with plain ReLU (matches Jaganathan 2019)."""

        def __init__(self, L, W, AR):
            super().__init__()
            self.initial_conv = nn.Conv1d(4, L, 1)
            self.initial_skip = _Skip(L)
            self.residual_units = nn.ModuleList()
            for i, (w, r) in enumerate(zip(W, AR)):
                self.residual_units.append(_ReLUResidualUnit(L, w, r))
                if (i + 1) % 4 == 0:
                    self.residual_units.append(_Skip(L))
            self.final_conv = nn.Conv1d(L, 3, 1)
            self.CL = int(2 * np.sum(AR * (W - 1)))
            self.crop = _Cropping1D((self.CL // 2, self.CL // 2))

        def forward(self, x):
            x = self.initial_conv(x)
            x, skip = self.initial_skip(x, 0)
            for m in self.residual_units:
                x, skip = m(x, skip)
            return F.softmax(self.final_conv(self.crop(skip)), dim=1)

    return SpliceAI_ReLU


# ----------------------------------------------------------------------------
# Model loading — cached per (weights_dir, device), not per class
# ----------------------------------------------------------------------------

@functools.lru_cache(maxsize=4)
def _load_models(weights_dir: str, device: str) -> tuple:
    """Load the 5-model ensemble once per ``(weights_dir, device)``.

    Keying the cache on its inputs matters: the previous class-level cache
    handed the *first* instance's models to every later instance, silently
    ignoring a different ``weights_dir`` or ``device``.
    """
    import torch

    SpliceAI_ReLU = _build_model_class()
    L, W, AR = _arch_10000()
    weight_files = sorted(Path(weights_dir).glob("*.pt"))
    if len(weight_files) != 5:
        warnings.warn(
            f"SpliceAI-PyTorch expected a 5-model ensemble but found "
            f"{len(weight_files)} *.pt file(s) in {weights_dir}; results will "
            f"differ from the canonical 5-model average.",
            RuntimeWarning, stacklevel=3,
        )
    models = []
    for f in weight_files:
        m = SpliceAI_ReLU(L, W, AR).to(device)
        m.load_state_dict(torch.load(f, map_location=device, weights_only=True))
        m.eval()
        models.append(m)
    if not models:
        raise RuntimeError(f"No SpliceAI-PyTorch *.pt weights found in {weights_dir}.")
    return tuple(models)


# ----------------------------------------------------------------------------
# Adapter
# ----------------------------------------------------------------------------

class SpliceAIPyTorch(SplicingPredictor):
    """SpliceAI weights (Keras→PyTorch translation) in plain-ReLU PyTorch architecture."""

    name = "spliceai_pytorch"
    _CONTEXT = 5000  # CL_max=10000 → 5,000 each side

    def __init__(self, weights_dir: str | None = None, device: str | None = None,
                 n_ensemble: int | None = None, max_tiles: int = 32):
        self._dir_override = Path(weights_dir) if weights_dir else None
        self._device_override = device
        # n_ensemble=None → full 5-model ensemble (default, most accurate).
        # n_ensemble=k    → use the first k models (faster/cheaper, noisier).
        self._n_ensemble = n_ensemble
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

    # ------------------------------------------------------------------
    def _resolve_weights_dir(self) -> Path | None:
        if self._dir_override is not None and self._dir_override.exists():
            return self._dir_override
        from ..weights import resolve_dir as _resolve
        d = _resolve("spliceai_pytorch")
        return Path(d) if d is not None else None

    def _ensure_loaded(self):
        weights_dir = self._resolve_weights_dir()
        if weights_dir is None and self._dir_override is None:
            from ..weights import ensure_dir
            weights_dir = ensure_dir("spliceai_pytorch")  # auto-downloads on a miss
        if weights_dir is None:
            raise RuntimeError(
                "SpliceAI-PyTorch weights not found and could not be downloaded "
                "from the Hub. Check network / HF access, or run "
                "`oncosplice-download-weights spliceai_pytorch`."
            )
        device = pick_device(self._device_override)
        models = _load_models(str(weights_dir), str(device))
        return models[:self._n_ensemble], device

    # ------------------------------------------------------------------
    def predict_one(self, sequence: str) -> SplicingPrediction:
        return self.predict_batch([sequence])[0]

    def predict_batch(self, sequences: Sequence[str]) -> List[SplicingPrediction]:
        if not sequences:
            return []
        models, device = self._ensure_loaded()
        forward = torch_ensemble_forward(models, device)
        ys = predict_tiled(sequences, forward, cl=self._CONTEXT, max_tiles=self._max_tiles)
        # channels: 0 = no site, 1 = acceptor, 2 = donor
        return [SplicingPrediction(acceptor=y[:, 1], donor=y[:, 2]) for y in ys]
