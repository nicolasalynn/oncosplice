"""Unit tests for the pure-numerical scoring layer.

These tests do not touch the splicing engines or seqmat — they exercise the
math given hand-built site_table inputs.
"""
import numpy as np
import pandas as pd
import pytest

from oncosplice.scoring.epistasis import (
    classify_pair,
    compute_site_residuals,
    summarize_residuals,
)
from oncosplice.scoring.splicing import (
    classify_missplicing,
    extract_site_table,
    max_splicing_delta,
    missplicing_to_dict,
)


def make_wide_splicing_df():
    """Build a synthetic splicing_results DataFrame with all four contexts.

    Schema mirrors what geney's adjoin_splicing_outcomes produces:
    columns are MultiIndex (site_type, metric).
    """
    positions = [100, 105, 200, 205]
    cols = pd.MultiIndex.from_tuples([
        ("donors",    "annotated"),
        ("donors",    "ref_prob"),
        ("donors",    "mut1_prob"),
        ("donors",    "mut2_prob"),
        ("donors",    "event_prob"),
        ("acceptors", "annotated"),
        ("acceptors", "ref_prob"),
        ("acceptors", "mut1_prob"),
        ("acceptors", "mut2_prob"),
        ("acceptors", "event_prob"),
    ])
    data = np.array([
        # pos 100: annotated donor that survives
        [True,  0.95, 0.92, 0.94, 0.91,   False, 0.0, 0.0, 0.0, 0.0],
        # pos 105: cryptic donor discovered jointly (cryptic_synergy):
        # absent in ref AND in either single (≤ LOW_BAND), created only in the joint.
        [False, 0.05, 0.03, 0.04, 0.85,   False, 0.0, 0.0, 0.0, 0.0],
        # pos 200: annotated acceptor — antagonism (each mut breaks it, joint rescues)
        [False, 0.0, 0.0, 0.0, 0.0,        True,  0.90, 0.30, 0.30, 0.85],
        # pos 205: cryptic acceptor — additive (no epistasis)
        [False, 0.0, 0.0, 0.0, 0.0,        False, 0.05, 0.30, 0.30, 0.55],
    ])
    return pd.DataFrame(data, index=positions, columns=cols)


def test_extract_site_table_yields_long_format():
    df = make_wide_splicing_df()
    long = extract_site_table(df, contexts=["ref", "mut1", "mut2", "event"])
    expected_rows = 4 * 2 * 4   # 4 positions * 2 site_types * 4 contexts
    assert len(long) == expected_rows
    assert set(long.columns) == {"position", "site_type", "context", "prob", "annotated"}
    # ref, mut1, mut2, event are all represented
    assert set(long.context.unique()) == {"ref", "mut1", "mut2", "event"}


def test_classify_missplicing_finds_discovered_donor_and_missed_acceptor():
    df = make_wide_splicing_df()
    long = extract_site_table(df, contexts=["ref", "event"])
    events = classify_missplicing(long, context="event", threshold=0.25)
    types = {(e.position, e.event_type) for e in events}
    # pos 105 should be a discovered_donor (cryptic gain ≥ 0.25)
    assert (105, "discovered_donor") in types
    # pos 200 (annotated acceptor) should NOT be missed in event (rescued)
    # pos 205 (cryptic acceptor) should be discovered in event
    assert (205, "discovered_acceptor") in types


def test_compute_site_residuals_signs_and_classifications():
    df = make_wide_splicing_df()
    long = extract_site_table(df, contexts=["ref", "mut1", "mut2", "event"])
    res = compute_site_residuals(long, threshold=0.25)

    # Pos 105: cryptic donor created only in the joint context.
    # ref=0.05, mut1=0.03, mut2=0.04 (both ≤ LOW_BAND ⇒ site absent in singles),
    # event=0.85 ⇒ expected=0.02, residual=0.83 ⇒ cryptic_synergy.
    row_105 = res[(res.position == 105) & (res.site_type == "donor")].iloc[0]
    assert row_105.classification == "cryptic_synergy"
    assert abs(row_105.residual) > 0.25

    # Pos 200: rescue at the annotated acceptor.
    # ref=0.90, mut1=0.30, mut2=0.30, event=0.85 — both singles strongly disrupt
    # (d1=d2=-0.60), but joint stays near WT (de=-0.05). Mutual-cancellation rescue.
    row_200 = res[(res.position == 200) & (res.site_type == "acceptor")].iloc[0]
    assert row_200.classification == "rescue"

    # Pos 205: additive (cv1 + cv2 ≈ joint), should be non-epistatic.
    row_205 = res[(res.position == 205) & (res.site_type == "acceptor")].iloc[0]
    assert row_205.classification == "non-epistatic"
    assert abs(row_205.residual) < 0.25


def test_classify_pair_and_summary():
    df = make_wide_splicing_df()
    long = extract_site_table(df, contexts=["ref", "mut1", "mut2", "event"])
    res = compute_site_residuals(long, threshold=0.25)
    pair_cls = classify_pair(res)
    # 4-class mechanism classifier picks the top-priority epistatic site
    # (here pos 105 = cryptic_synergy, pos 200 = rescue).
    assert pair_cls in {"rescue", "cryptic_rescue", "deletion_synergy", "cryptic_synergy"}
    summary = summarize_residuals(res)
    assert summary["n_sites"] == len(res)
    assert summary["pair_classification"] == pair_cls
    assert summary["max_abs_residual"] > 0.25


def test_max_splicing_delta_picks_largest_signed_change():
    df = make_wide_splicing_df()
    long = extract_site_table(df, contexts=["ref", "event"])
    delta = max_splicing_delta(long, context="event")
    # Largest absolute change is the donor at 105: 0.85 - 0.05 = +0.80
    assert pytest.approx(delta, abs=1e-6) == 0.80


def test_missplicing_to_dict_round_trip():
    df = make_wide_splicing_df()
    long = extract_site_table(df, contexts=["ref", "event"])
    events = classify_missplicing(long, context="event", threshold=0.25)
    bucketed = missplicing_to_dict(events)
    expected_keys = {"missed_donors", "missed_acceptors",
                     "discovered_donors", "discovered_acceptors"}
    assert set(bucketed.keys()) == expected_keys
    n_total = sum(len(v) for v in bucketed.values())
    assert n_total == len(events)


# ── 3.3.0 additions ──────────────────────────────────────────────────────────

def _random_long_table(n=400, n_variants=2, seed=0):
    rng = np.random.default_rng(seed)
    ctxs = ["ref"] + [f"mut{i}" for i in range(1, n_variants + 1)] + ["event"]
    rows = []
    for st in ("donor", "acceptor"):
        ann = rng.random(n) < 0.3
        base = np.where(ann, rng.uniform(0.4, 1.0, n), rng.uniform(0, 0.08, n))
        for c in ctxs:
            p = base if c == "ref" else np.clip(base + rng.normal(0, 0.35, n) * (rng.random(n) < 0.4), 0, 1)
            rows.append(pd.DataFrame({"position": np.arange(n), "site_type": st,
                                      "context": c, "prob": p, "annotated": ann}))
    return pd.concat(rows, ignore_index=True)


@pytest.mark.parametrize("n_variants", [2, 3])
def test_vectorized_classifier_matches_scalar_reference(n_variants):
    from oncosplice.scoring.epistasis import (
        _classify_site_full,
        compute_site_residuals_multi,
    )
    res = compute_site_residuals_multi(_random_long_table(n_variants=n_variants, seed=n_variants), n_variants)
    assert res.classification.ne("non-epistatic").any()       # the test data exercises the rules
    for row in res.itertuples():
        muts = [getattr(row, f"mut{i}") for i in range(1, n_variants + 1)]
        assert _classify_site_full(row.ref, muts, row.event, row.annotated)[0] == row.classification


def test_logit_residual_is_bounded_where_probability_residual_saturates():
    from oncosplice.scoring.epistasis import compute_site_residuals_multi
    long = pd.DataFrame({
        "position": [1] * 4, "site_type": ["donor"] * 4,
        "context": ["ref", "mut1", "mut2", "event"],
        "prob": [0.0, 0.9, 0.9, 0.95], "annotated": [False] * 4,
    })
    r = compute_site_residuals_multi(long, 2).iloc[0]
    assert r.expected == pytest.approx(1.8)            # probability-scale null leaves [0, 1]
    assert 0 < r.expected_logit <= 1
    assert abs(r.residual_logit) < abs(r.residual)


def test_legacy_kwargs_warn_and_unknown_kwargs_raise():
    long = _random_long_table(n=20)
    with pytest.warns(DeprecationWarning):
        compute_site_residuals(long, total_effect_threshold=0.3)
    with pytest.raises(TypeError):
        compute_site_residuals(long, not_a_param=1)


def test_classify_pair_tie_break_prefers_synergy():
    df = pd.DataFrame({
        "classification": ["rescue", "deletion_synergy"],
        "rescue_residual": [0.4, 0.0], "deletion_synergy_residual": [0.0, 0.4],
        "cryptic_rescue_residual": [0.0, 0.0], "cryptic_synergy_residual": [0.0, 0.0],
    })
    assert classify_pair(df) == "deletion_synergy"
