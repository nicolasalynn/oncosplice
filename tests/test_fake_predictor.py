"""Smoke tests for the FakePredictor substrate itself.

If these pass, the fake correctly implements the SplicingPredictor contract and
can stand in for a real model everywhere downstream tests need predictions.
"""
from __future__ import annotations

from conftest import FakePredictor, peaks


def test_fake_predictor_output_length_matches_contract():
    cl = 100
    pred = FakePredictor(context_length=cl)
    seq = "A" * (2 * cl + 51)          # 51 bp of biological region
    out = pred.predict(seq)             # public entry point (validates length)
    assert out.length == 51
    assert out.acceptor.shape == out.donor.shape == (51,)


def test_fake_predictor_places_peaks_where_asked():
    cl = 100
    pred = FakePredictor(context_length=cl,
                         profile=peaks(cl, donor_at=[10], acceptor_at=[20], height=0.8))
    seq = "A" * (2 * cl + 51)
    out = pred.predict(seq)
    assert out.donor[10] == 0.8 and out.acceptor[20] == 0.8
    assert out.donor[0] == 0.0 and out.acceptor[0] == 0.0


def test_fake_predictor_is_available_and_named():
    pred = FakePredictor()
    assert pred.is_available() is True
    assert pred.name == "fake"
