"""Shared helpers for the torch-based predictor adapters.

Everything here is torch-free at import time so that ``oncosplice.engines``
stays importable without torch installed.

Three pieces:

- :func:`encode` / :func:`one_hot` — vectorised ACGTN encoding. A 256-entry
  lookup table indexed by the raw bytes of the sequence replaces the old
  ``np.fromiter(map(int, seq.translate(...)))`` loop (a Python-level loop per
  base, ~50× slower on long sequences).
- :func:`pick_device` — one device-selection policy for every adapter.
- :func:`predict_tiled` — the SpliceAI-style tiling used by every model here,
  batched *across* sequences. Each input sequence is laid out as
  ``[cl real context | biological region | cl real context]``; we cut the
  biological region into ``block``-bp tiles, give each tile its ``cl`` bp of
  real flank on both sides, stack the tiles of *all* sequences into one
  tensor and run the model in memory-bounded chunks.

Why tiling is exact for the convolutional models: SpliceAI/OpenSpliceAI/Pangolin
are stacks of dilated convolutions whose receptive field is exactly ±``cl`` bp
(the architecture crops ``CL = 2·Σ AR·(W−1) = 10 000`` bp). So the output at a
position depends only on the ``2·cl + 1`` bp around it — where the tile
boundaries fall cannot change the answer. Spliceformer was trained on the same
5 000-bp-block + flank layout, so tiling also matches how it is meant to run.
"""
from __future__ import annotations

from typing import Callable, List, Sequence

import numpy as np

#: SpliceAI-family tile size (bp of output per tile).
BLOCK = 5000

# A..T → 1..4, everything else (N, IUPAC codes, gaps) → 0 (all-zero one-hot).
_LUT = np.zeros(256, dtype=np.int8)
for _i, _b in enumerate(b"ACGT", start=1):
    _LUT[_b] = _i
    _LUT[ord(chr(_b).lower())] = _i

#: Row 0 = N (all zeros), rows 1..4 = A, C, G, T.
ONE_HOT = np.asarray(
    [[0, 0, 0, 0],
     [1, 0, 0, 0],
     [0, 1, 0, 0],
     [0, 0, 1, 0],
     [0, 0, 0, 1]],
    dtype=np.float32,
)


def encode(seq: str) -> np.ndarray:
    """ACGTN string → int8 codes (A=1, C=2, G=3, T=4, other=0)."""
    raw = np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)
    return _LUT[raw]


def one_hot(seq: str) -> np.ndarray:
    """ACGTN string → ``(L, 4)`` float32 one-hot (unknown bases all-zero)."""
    return ONE_HOT[encode(seq)]


def pick_device(override: str | None = None):
    """CUDA if available, then Apple MPS, else CPU — unless ``override`` is set."""
    import sys

    import torch
    if override:
        return torch.device(override)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if sys.platform == "darwin" and mps is not None and mps.is_available():
        try:
            torch.tensor([1.0], device="mps")
            return torch.device("mps")
        except Exception:  # noqa: BLE001 — MPS present but unusable
            pass
    return torch.device("cpu")


def _tile(codes: np.ndarray, cl: int, block: int) -> np.ndarray:
    """Cut one encoded sequence into ``(n_tiles, block + 2*cl)`` windows.

    ``codes`` already carries ``cl`` bp of real context on each side; the last
    tile is right-padded with N (code 0) and its surplus output is cropped by
    the caller.
    """
    n_bio = len(codes) - 2 * cl
    n_tiles = -(-n_bio // block)                       # ceil division
    width = block + 2 * cl
    padded = np.zeros(n_tiles * block + 2 * cl, dtype=np.int8)
    padded[: len(codes)] = codes
    # Strided view: tile k starts at k*block. Copy so the result is contiguous.
    view = np.lib.stride_tricks.sliding_window_view(padded, width)[::block]
    return np.ascontiguousarray(view[:n_tiles])


def predict_tiled(
    sequences: Sequence[str],
    forward: Callable[[np.ndarray], np.ndarray],
    *,
    cl: int,
    block: int = BLOCK,
    max_tiles: int = 32,
) -> List[np.ndarray]:
    """Run ``forward`` over every sequence, batching tiles across sequences.

    Parameters
    ----------
    sequences
        Each is ``cl`` bp context + biological region + ``cl`` bp context.
    forward
        ``(n, 4, block + 2*cl)`` float32 one-hot → ``(n, C, block)`` numpy
        array of per-position outputs (the model crops its own context).
    max_tiles
        Tiles per forward call — the memory knob (a SpliceAI tile is
        15 kb × 32 channels; 32 tiles fit comfortably on a laptop GPU).

    Returns
    -------
    One ``(len(seq) - 2*cl, C)`` array per input sequence.
    """
    if not sequences:
        return []
    tiles, n_tiles, n_bio = [], [], []
    for s in sequences:
        t = _tile(encode(s), cl, block)
        tiles.append(t)
        n_tiles.append(len(t))
        n_bio.append(len(s) - 2 * cl)
    all_tiles = np.concatenate(tiles, axis=0)              # (T, width) int8

    outs = []
    for start in range(0, len(all_tiles), max_tiles):
        chunk = ONE_HOT[all_tiles[start:start + max_tiles]]   # (n, width, 4)
        outs.append(forward(np.ascontiguousarray(chunk.transpose(0, 2, 1))))
    y = np.concatenate(outs, axis=0)                       # (T, C, block)

    results: List[np.ndarray] = []
    offset = 0
    for k, b in zip(n_tiles, n_bio):
        per_seq = y[offset:offset + k]                     # (k, C, block)
        offset += k
        results.append(per_seq.transpose(0, 2, 1).reshape(-1, y.shape[1])[:b])
    return results


def torch_ensemble_forward(models, device, *, select=None):
    """Build a ``forward`` for :func:`predict_tiled` that averages an ensemble.

    ``select`` optionally post-processes each model's raw ``(n, C, block)``
    output before averaging (Pangolin uses it to pick per-tissue heads).
    The running sum avoids stacking every model's output in memory at once.
    """
    import torch

    def forward(x: np.ndarray) -> np.ndarray:
        xt = torch.from_numpy(x).to(device)
        total = None
        with torch.inference_mode():
            for m in models:
                out = m(xt)
                if isinstance(out, (tuple, list)):     # Spliceformer returns a tuple
                    out = out[0]
                out = out.float().cpu().numpy()
                if select is not None:
                    out = select(m, out)
                total = out if total is None else total + out
        return total / len(models)

    return forward
