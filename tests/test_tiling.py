"""The shared tiler must reproduce a whole-sequence forward pass exactly.

Uses randomly initialised networks (no weights needed): the claim under test is
architectural — a dilated-conv stack with receptive field ±cl gives the same
output whether a sequence is run whole or cut into tiles with real flanks.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from oncosplice.engines._common import (  # noqa: E402
    one_hot,
    predict_tiled,
    torch_ensemble_forward,
)

CL = 5000


def _random_seq(n: int, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    return "".join(rng.choice(list("ACGT"), size=n))


def _whole(model, seq: str) -> np.ndarray:
    x = torch.from_numpy(one_hot(seq).T[None].copy())
    with torch.inference_mode():
        return model(x)[0].numpy().T          # (L - 2cl, C)


@pytest.fixture(scope="module")
def spliceai_model():
    from oncosplice.engines.spliceai_pytorch import _arch_10000, _build_model_class
    torch.manual_seed(0)
    m = _build_model_class()(*_arch_10000()).eval()
    # Randomise BN statistics so the test isn't trivially near-constant.
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm1d):
            mod.running_mean.uniform_(-0.5, 0.5)
            mod.running_var.uniform_(0.5, 1.5)
    return m


def test_tiled_equals_whole_spliceai(spliceai_model):
    seqs = [_random_seq(2 * CL + 7_321, seed=1), _random_seq(2 * CL + 12_000, seed=2)]
    fwd = torch_ensemble_forward([spliceai_model], torch.device("cpu"))
    tiled = predict_tiled(seqs, fwd, cl=CL, max_tiles=3)   # small chunks: exercise chunking
    for s, t in zip(seqs, tiled):
        np.testing.assert_allclose(t, _whole(spliceai_model, s), atol=1e-5)


def test_tiled_equals_whole_pangolin():
    from oncosplice.engines._pangolin_arch import build_pangolin_class
    torch.manual_seed(1)
    m = build_pangolin_class()().eval()
    seq = _random_seq(2 * CL + 6_100, seed=3)
    fwd = torch_ensemble_forward([m], torch.device("cpu"))
    (tiled,) = predict_tiled([seq], fwd, cl=CL, max_tiles=2)
    np.testing.assert_allclose(tiled, _whole(m, seq), atol=1e-5)


def test_output_length_and_n_handling(spliceai_model):
    seq = "N" * CL + "acgtNNRY" * 10 + "N" * CL     # lowercase + IUPAC → N
    fwd = torch_ensemble_forward([spliceai_model], torch.device("cpu"))
    (y,) = predict_tiled([seq], fwd, cl=CL)
    assert y.shape == (80, 3)
    np.testing.assert_allclose(y.sum(axis=1), 1.0, atol=1e-5)   # softmax rows


def test_pangolin_motif_assignment():
    from oncosplice.engines.pangolin import assign_site_types
    cl = 3
    #        ctx  | bio: e x o n G T i n t r o n A G e x o n | ctx
    bio = "CCAGGTAAACAGGCC"
    seq = "NNN" + bio + "NNN"
    score = np.ones(len(bio), dtype=np.float32)
    acc, don = assign_site_types(seq, cl, score)
    # donor = last exonic base before GT/GC: 'GT' at 4,5 → 3 ; 'GC' at 12,13 → 11
    assert set(np.flatnonzero(don)) == {3, 11}
    # acceptor = first base after AG: AG at bio[2:4] → 4 ; AG at bio[10:12] → 12
    assert set(np.flatnonzero(acc)) == {4, 12}
