"""Self-contained-engine guards.

Two things these tests pin down after moving Pangolin/Spliceformer off external
checkouts:

1. The vendored (MIT) Spliceformer model imports and runs a forward pass with no
   weights and no cloned repo.
2. The independent (MIT) Pangolin re-implementation is numerically identical to
   the established `geney` aggregation — *when* the upstream `pangolin` package
   and its weights happen to be installed (otherwise skipped).
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_vendored_spliceformer_forward_runs():
    pytest.importorskip("einops")
    from oncosplice.engines._vendor.spliceformer import SpliceFormer

    cl = 200
    model = SpliceFormer(CL_max=cl, determenistic=True).eval()
    length = cl + 64
    x = torch.zeros(1, 4, length)
    x[0, 0, :] = 1.0
    with torch.no_grad():
        out, *_ = model(x)
    assert out.shape == (1, 3, length - cl)
    # 3-way softmax over (none, acceptor, donor) sums to 1 per position.
    assert torch.allclose(out.sum(1), torch.ones(1, length - cl), atol=1e-4)


def _upstream_pangolin_dir():
    try:
        from importlib.resources import files
        from pathlib import Path
        d = Path(str(files("pangolin") / "models"))
        return d if d.exists() and any(d.glob("final.*.3")) else None
    except Exception:
        return None


@pytest.mark.skipif(
    _upstream_pangolin_dir() is None,
    reason="upstream pangolin package/weights not installed",
)
def test_pangolin_matches_upstream_per_tissue_scoring():
    """Ground truth is upstream Pangolin's own scoring rule, not geney's legacy
    aggregation (which mislabelled usage as 'donor'): for tissue t, P(splice) =
    mean over checkpoints j of channel 3t+1 from models final.j.(2t).3; the
    per-position score is the max over tissues."""
    import torch
    from pangolin.model import AR, L, W
    from pangolin.model import Pangolin as UpstreamPangolin

    from oncosplice.engines import get_predictor

    cl = 5000
    rng = np.random.default_rng(7)
    seq = "".join(rng.choice(list("ACGT"), size=2 * cl + 101))
    d = _upstream_pangolin_dir()

    from oncosplice.engines._common import one_hot
    x = torch.from_numpy(one_hot(seq).T[None].copy())
    per_tissue = []
    for t in range(4):
        outs = []
        for j in range(1, 6):
            m = UpstreamPangolin(L, W, AR)
            m.load_state_dict(torch.load(d / f"final.{j}.{2 * t}.3", map_location="cpu", weights_only=True))
            m.eval()
            with torch.no_grad():
                outs.append(m(x)[0, 3 * t + 1].numpy())
        per_tissue.append(np.mean(outs, axis=0))
    expected = np.max(per_tissue, axis=0)

    pred = get_predictor("pangolin", weights_dir=str(d), site_types="both").predict(seq)
    np.testing.assert_allclose(pred.acceptor, expected, atol=1e-5)
