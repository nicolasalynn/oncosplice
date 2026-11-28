"""Shared test substrate.

The star here is :class:`FakePredictor` — a stand-in for a real splice-site
model. It implements the exact same interface (:class:`SplicingPredictor`) but
returns probabilities **you control** instead of running a neural net.

Why: it lets us test the *pipeline* (windowing, mutation application, site-table
assembly, residuals, classification) without torch, weights, a GPU, or a genome
file — in milliseconds, deterministically, against a known ground truth. The
real models are exercised separately by the slow ``integration`` tests.
"""
from __future__ import annotations

import numpy as np
import pytest

from oncosplice.engines.base import SplicingPredictor, SplicingPrediction


class FakePredictor(SplicingPredictor):
    """Deterministic splice-site predictor whose output you dictate.

    Pass a ``profile`` callable that maps a padded sequence to
    ``(acceptor, donor)`` probability arrays for the *biological* region
    (length ``len(sequence) - 2*context_length``). The default profile is
    flat zeros — i.e. "nothing splices" — which every test can override.
    """

    name = "fake"

    def __init__(self, context_length: int = 5000, profile=None):
        self._cl = int(context_length)
        self._profile = profile

    @property
    def context_length(self) -> int:
        return self._cl

    def is_available(self) -> bool:
        return True

    def predict_one(self, sequence: str) -> SplicingPrediction:
        n = len(sequence) - 2 * self._cl
        if self._profile is None:
            acceptor = np.zeros(n, dtype=float)
            donor = np.zeros(n, dtype=float)
        else:
            acceptor, donor = self._profile(sequence)
            acceptor = np.asarray(acceptor, dtype=float)
            donor = np.asarray(donor, dtype=float)
        return SplicingPrediction(acceptor=acceptor, donor=donor)


# ── Profile helpers — build the (acceptor, donor) arrays a test wants ────────

def flat(context_length: int, value: float = 0.0):
    """Profile: the same probability at every position (both site types)."""
    def _profile(sequence):
        n = len(sequence) - 2 * context_length
        return np.full(n, value), np.full(n, value)
    return _profile


def peaks(context_length: int, acceptor_at=None, donor_at=None, height: float = 0.9):
    """Profile: place probability spikes at given *biological-region offsets*.

    ``acceptor_at`` / ``donor_at`` are indices into the returned array
    (0 = first biological base). Everything else is 0. Use this to assert
    "a donor at offset k is detected / lost / rescued".
    """
    acceptor_at = set(acceptor_at or [])
    donor_at = set(donor_at or [])

    def _profile(sequence):
        n = len(sequence) - 2 * context_length
        a = np.zeros(n, dtype=float)
        d = np.zeros(n, dtype=float)
        for i in acceptor_at:
            if 0 <= i < n:
                a[i] = height
        for i in donor_at:
            if 0 <= i < n:
                d[i] = height
        return a, d

    return _profile


@pytest.fixture
def make_engine():
    """Factory: build an OncospliceEngine wired to a FakePredictor.

    Usage::

        def test_x(make_engine):
            eng = make_engine(profile=peaks(5000, donor_at=[100]))
    """
    from oncosplice.engine import OncospliceEngine

    def _make(context_length: int = 5000, profile=None, **kwargs):
        return OncospliceEngine(
            splicing_engine=FakePredictor(context_length, profile),
            **kwargs,
        )

    return _make
