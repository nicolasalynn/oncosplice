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

from oncosplice.engines.base import SplicingPrediction, SplicingPredictor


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


# ── Fake genome: test the whole engine without seqmat data files ─────────────

class LocalHashPredictor(SplicingPredictor):
    """A deterministic, *translation-equivariant* stand-in for a CNN.

    The output at each position is a function of the bases within ±``width``
    of it only (like a dilated CNN's receptive field), so it exercises the
    same exactness assumptions the engine's planner relies on. ``width`` must
    be ≤ ``context_length``.
    """

    name = "localhash"

    def __init__(self, context_length: int = 200, width: int = 150, equivariant: bool = True):
        assert width <= context_length
        self._cl, self._w = context_length, width
        self.translation_equivariant = equivariant
        self.seen_lengths: list[int] = []

    @property
    def context_length(self) -> int:
        return self._cl

    def is_available(self) -> bool:
        return True

    def predict_one(self, sequence: str) -> SplicingPrediction:
        from oncosplice.engines._common import encode
        self.seen_lengths.append(len(sequence))
        codes = encode(sequence).astype(np.int64)
        csum = np.concatenate([[0], np.cumsum(codes * (codes + 3))])
        n = len(sequence) - 2 * self._cl
        i = np.arange(n) + self._cl
        win = csum[i + self._w + 1] - csum[i - self._w]
        donor = ((win * 0.6180339) % 1.0) ** 6           # mostly small, some high
        acceptor = ((win * 0.4142135) % 1.0) ** 6
        # Make annotated-looking strong sites where a motif sits.
        gt = (codes[i + 1] == 3) & (codes[i + 2] == 4)
        ag = (codes[i - 2] == 1) & (codes[i - 1] == 3)
        donor = np.where(gt, np.maximum(donor, 0.9 * ((win % 7) > 2)), donor * 0.05)
        acceptor = np.where(ag, np.maximum(acceptor, 0.9 * ((win % 5) > 1)), acceptor * 0.05)
        return SplicingPrediction(acceptor=acceptor.astype(np.float32), donor=donor.astype(np.float32))


G0, G1 = 1_000_000, 1_300_000


@pytest.fixture(scope="session")
def genome():
    rng = np.random.default_rng(7)
    return "".join(rng.choice(list("ACGT"), G1 - G0 + 1))


class FakeTranscript:
    def __init__(self, genome: str, tid: str = "ENST_FAKE", start: int = G0 + 1000,
                 end: int = G1 - 1000, all_n: bool = False):
        self.genome, self.transcript_id = genome, tid
        self.transcript_start, self.transcript_end = start, end
        self.rev, self.all_n = False, all_n
        self.protein = ""
        self.pre_mrna = None
        # Annotated sites at real motif positions inside the gene.
        g = genome
        self.donors = [G0 + k - 1 for k in range(5000, len(g) - 5000, 9973) if g[k:k + 2] == "GT"][:20]
        self.acceptors = [G0 + k + 2 for k in range(5000, len(g) - 5000, 7919) if g[k:k + 2] == "AG"][:20]

    def clone(self):
        t = FakeTranscript.__new__(FakeTranscript)
        t.__dict__.update(self.__dict__)
        t.pre_mrna = None
        return t

    def generate_mature_mrna(self):
        return self

    def generate_protein(self):
        return self

    def generate_pre_mrna(self, region_start, region_end):
        from seqmat import SeqMat
        s, e = max(region_start, G0), min(region_end, G1)
        seq = "N" * (e - s + 1) if self.all_n else self.genome[s - G0:e - G0 + 1]
        self.pre_mrna = SeqMat(seq, indices=np.arange(s, e + 1))
        return self


class FakeGene:
    def __init__(self, transcripts):
        self._t = {t.transcript_id: t for t in transcripts}
        self.primary_transcript = transcripts[0].transcript_id
        self.transcripts = dict.fromkeys(self._t)
        self.gene_name = "FAKE"

    def transcript(self, tid):
        return self._t[tid].clone()


@pytest.fixture
def fake_engine(genome):
    """Factory → OncospliceEngine on a 300-kb random 'FAKE' gene (chr 1)."""
    from oncosplice.engine import OncospliceEngine

    def _make(predictor=None, gene=None, **kwargs):
        eng = OncospliceEngine(splicing_engine=predictor or LocalHashPredictor(), **kwargs)
        g = gene or FakeGene([FakeTranscript(genome)])
        eng._load_gene = lambda name: g
        return eng

    return _make


def ref_at(genome: str, p: int) -> str:
    return genome[p - G0]


def snv(genome: str, p: int, alt: str | None = None) -> str:
    r = ref_at(genome, p)
    alt = alt or {"A": "C", "C": "G", "G": "T", "T": "A"}[r]
    return f"FAKE:1:{p}:{r}:{alt}"
