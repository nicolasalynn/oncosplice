"""End-to-end engine tests on a fake genome (no seqmat data, no torch).

Each block pins a bug from the 3.2.2 audit so it cannot come back.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import G0, FakeGene, FakeTranscript, LocalHashPredictor, ref_at, snv

from oncosplice.engine import (
    GenomeUnavailableError,
    RefMismatchError,
    canonical_construct_id,
)

P = G0 + 150_000          # a position well inside the fake gene


def _wrong_ref(genome, p):
    r = ref_at(genome, p)
    wrong = {"A": "C", "C": "G", "G": "T", "T": "A"}[r]
    return f"FAKE:1:{p}:{wrong}:{r}"


# ── C1: REF mismatches fail loudly ────────────────────────────────────────────

def test_ref_mismatch_raises(fake_engine, genome):
    eng = fake_engine()
    with pytest.raises(RefMismatchError):
        eng.analyze_pair(_wrong_ref(genome, P), snv(genome, P + 40), protein=False)


def test_ref_mismatch_warn_mode_substitutes(fake_engine, genome):
    eng = fake_engine(on_ref_mismatch="warn")
    with pytest.warns(RuntimeWarning, match="mismatch"):
        r = eng.analyze_single(_wrong_ref(genome, P), protein=False)
    assert r.site_table is not None


def test_ref_mismatch_is_a_scan_error_not_a_negative(fake_engine, genome):
    eng = fake_engine()
    good = f"{snv(genome, P)}|{snv(genome, P + 30)}"
    bad = f"{_wrong_ref(genome, P + 60)}|{snv(genome, P + 90)}"
    out = eng.scan([good, bad], progress=False).set_index("construct_id")
    assert out.loc[canonical_construct_id(good), "error"] is None or pd.isna(out.loc[canonical_construct_id(good), "error"])
    assert "RefMismatchError" in out.loc[canonical_construct_id(bad), "error"]
    assert pd.isna(out.loc[canonical_construct_id(bad), "pair_classification"])


# ── C4: missing genome is an error, not all-N predictions ────────────────────

def test_all_n_genome_raises(fake_engine, genome):
    eng = fake_engine(gene=FakeGene([FakeTranscript(genome, all_n=True)]))
    with pytest.raises(GenomeUnavailableError):
        eng.analyze_single(snv(genome, P), protein=False)


# ── C3: classify_dataframe ───────────────────────────────────────────────────

def _pair(genome, a, b):
    return f"{snv(genome, a)}|{snv(genome, b)}"


def test_classify_dataframe_duplicates_case_order_and_index(fake_engine, genome):
    eng = fake_engine()
    pid = _pair(genome, P, P + 25)
    m1, m2 = pid.split("|")
    g, c, pos, r, a = m2.split(":")
    swapped_lower = f"{g}:{c}:{pos}:{r.lower()}:{a.lower()} | {m1}"   # reversed + lowercase alleles + spaces
    df = pd.DataFrame({"eid": [pid, pid, swapped_lower, "not-an-id"]}, index=[7, 7, 8, 9])
    out = eng.classify_dataframe(df, epistasis_id_col="eid", progress=False)
    assert list(out.index) == [7, 7, 8, 9]
    assert out["construct_id"].iloc[0] == out["construct_id"].iloc[2] == canonical_construct_id(pid)
    assert out["pair_classification"].iloc[:3].notna().all()
    assert out["pair_classification"].iloc[0] == out["pair_classification"].iloc[2]
    assert "unparseable" in out["error"].iloc[3]


def test_classify_dataframe_resume_returns_finished_rows(fake_engine, genome, tmp_path):
    eng = fake_engine()
    cp = tmp_path / "cp.csv"
    a, b = _pair(genome, P, P + 25), _pair(genome, P + 900, P + 930)
    first = eng.classify_dataframe(pd.DataFrame({"eid": [a]}), epistasis_id_col="eid",
                                   checkpoint_path=cp, progress=False)
    calls = []
    orig = eng.predictor.predict_many
    eng.predictor.predict_many = lambda seqs: (calls.append(len(seqs)), orig(seqs))[1]
    out = eng.classify_dataframe(pd.DataFrame({"eid": [a, b]}), epistasis_id_col="eid",
                                 checkpoint_path=cp, progress=False)
    assert out["pair_classification"].notna().all()
    assert out["pair_classification"].iloc[0] == first["pair_classification"].iloc[0]
    assert sum(calls) > 0
    assert len(pd.read_csv(cp)) == 2                   # a was not recomputed/re-written


def test_classify_dataframe_multi_gene_errors_isolated(fake_engine, genome):
    eng = fake_engine()
    df = pd.DataFrame({"eid": [_pair(genome, P, P + 25), "OTHER:2:100:A:C|OTHER:2:200:G:T"]})
    out = eng.classify_dataframe(df, epistasis_id_col="eid", progress=False)
    assert out["pair_classification"].iloc[0] in {
        "non-epistatic", "rescue", "cryptic_rescue", "deletion_synergy", "cryptic_synergy"}
    assert isinstance(out["error"].iloc[1], str)


# ── E1/E2: windows stay local; shortcuts are exact ───────────────────────────

def test_scan_windows_are_local(fake_engine, genome):
    pred = LocalHashPredictor()
    eng = fake_engine(predictor=pred)
    eng.scan([_pair(genome, G0 + 20_000, G0 + 20_030),
              _pair(genome, G0 + 280_000, G0 + 280_030)], progress=False)
    # 3.2.2 built every sequence across the full 260-kb span.
    assert max(pred.seen_lengths) < 40_000


@pytest.mark.parametrize("gap", [40, 3_000, 20_000])
def test_shared_reference_matches_naive_per_construct(fake_engine, genome, gap):
    """The equivariant fast path (shared ref, reused singles, far-pair
    shortcut) must equal predicting every context on the construct window."""
    pid = _pair(genome, P, P + gap)
    fast = fake_engine(predictor=LocalHashPredictor(equivariant=True)).analyze_pair(pid, protein=False)
    slow = fake_engine(predictor=LocalHashPredictor(equivariant=False)).analyze_pair(pid, protein=False)
    a = fast.site_residuals.set_index(["position", "site_type"]).sort_index()
    b = slow.site_residuals.set_index(["position", "site_type"]).sort_index()
    np.testing.assert_allclose(a[["ref", "mut1", "mut2", "event"]], b[["ref", "mut1", "mut2", "event"]], atol=1e-6)
    assert fast.pair_classification == slow.pair_classification
    assert fast.epistasis_summary["interaction_possible"] == (gap <= 2 * 200)


def test_scan_matches_analyze_pair(fake_engine, genome):
    eng = fake_engine()
    pids = [_pair(genome, P, P + 25), _pair(genome, P + 2_000, P + 2_100)]
    out = eng.scan(pids, progress=False).set_index("construct_id")
    for pid in pids:
        r = eng.analyze_pair(pid, protein=False)
        row = out.loc[r.epistasis_id]
        assert row.pair_classification == r.pair_classification
        assert row.max_abs_residual == pytest.approx(r.max_abs_residual)


# ── Indels ────────────────────────────────────────────────────────────────────

def test_indels_run_and_deleted_bases_score_zero(fake_engine, genome):
    eng = fake_engine()
    d = P + 500
    deletion = f"FAKE:1:{d}:{genome[d - G0:d - G0 + 3]}:-"
    insertion = f"FAKE:1:{P + 520}:-:GGTAAG"
    r = eng.analyze_pair(deletion, insertion, protein=False)
    st = r.site_table
    gone = st[(st.context == "mut1") & st.position.between(d, d + 2)]
    assert (gone.prob == 0).all()


# ── Overlapping variants are rejected ────────────────────────────────────────

def test_overlapping_variants_rejected(fake_engine, genome):
    eng = fake_engine()
    r = ref_at(genome, P)
    other = "A" if r != "A" else "C"
    second = f"FAKE:1:{P}:{r}:{other}" if other != snv(genome, P)[-1] else f"FAKE:1:{P}:{r}:T"
    with pytest.raises(ValueError, match="overlapping"):
        eng.analyze_pair(snv(genome, P), second, protein=False)


# ── Transcript selection warns instead of silently switching ─────────────────

def test_transcript_fallback_warns(fake_engine, genome):
    short = FakeTranscript(genome, tid="ENST_SHORT", start=G0 + 1000, end=G0 + 5000)
    full = FakeTranscript(genome)
    eng = fake_engine(gene=FakeGene([full, short]))
    with pytest.warns(RuntimeWarning, match="does not span"):
        r = eng.analyze_single(snv(genome, P), transcript_id="ENST_SHORT", protein=False)
    assert r.transcript_id == "ENST_FAKE"
