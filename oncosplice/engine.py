"""OncospliceEngine — single entry point for splicing-epistasis analysis.

The engine wires together:

- a :class:`SplicingPredictor` from :mod:`oncosplice.engines` (SpliceAI,
  OpenSpliceAI, Pangolin, Spliceformer, or any ensemble)
- ``seqmat`` for gene / transcript / pre-mRNA handling
- (optional) ``geney``'s ``SpliceSimulator`` for alternative-isoform
  enumeration — the protein-library step from the Oncosplice paper
- the scoring primitives in :mod:`oncosplice.scoring`

Public API:

- :meth:`analyze_single`  — one mutation → :class:`SingleVariantResult`
- :meth:`analyze_pair`    — two mutations → :class:`DoubleVariantResult`
- :meth:`analyze_multi`   — N mutations → :class:`MultiVariantResult`
- :meth:`scan`            — batched residual scan over many constructs (one gene)
- :meth:`classify_dataframe` — bulk classification of a DataFrame (any genes)
- :meth:`score_pairs_dataframe` — per-pair :meth:`analyze_pair` over a DataFrame

How predictions are planned (3.3.0)
-----------------------------------
Every construct (1..N variants) gets a *biological window*: its variants ±
``margin`` bp (``margin = 7500 − context_length``, 2 500 bp for SpliceAI-family
models). Within that window we need the reference, each single mutant, and the
joint mutant, aligned by genomic coordinate.

For translation-equivariant models (all dilated CNNs) three exact shortcuts
apply, because the output at a position depends only on the sequence within
±``context_length`` of it:

1. **Shared reference.** The reference is predicted once per cluster of nearby
   windows and sliced — the slice equals a local prediction.
2. **Reusable singles.** Each unique variant is predicted once on its own
   ±``max(margin, context_length)`` window. Outside that window its prediction
   equals the reference exactly, so it can be reused by every construct.
3. **Far-apart variants.** If no two variants of a construct lie within
   ``2·context_length`` of each other, no splice site "sees" two variants, so
   the joint prediction equals ``ref + Σ (mut_i − ref)`` exactly; it is
   computed instead of predicted, and the construct is reported with
   ``interaction_possible = False``.

Models with global context (``translation_equivariant = False``, e.g.
Spliceformer) get every context of a construct predicted on that construct's
own window, with no sharing.
"""
from __future__ import annotations

import csv as _csv
import logging
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .engines import SplicingPredictor, get_predictor
from .results import (
    DoubleVariantResult,
    MissplicingProfile,
    MultiVariantResult,
    SingleVariantResult,
)
from .scoring.epistasis import (
    DEFAULT_RESIDUAL_THRESHOLD,
    compute_site_residuals_multi,
    summarize_residuals,
)
from .scoring.oncosplice import aggregate_isoform_scores, oncosplice_score
from .scoring.site_query import (
    IntronQueryResult,
    SiteQueryResult,
    auto_derive_intron,
    query_intron_from_table,
    query_site_from_table,
)
from .scoring.splicing import (
    DEFAULT_DELTA_THRESHOLD,
    classify_missplicing,
    max_splicing_delta,
    missplicing_to_dict,
    site_table_wide,
)
from .variants import Variant

logger = logging.getLogger(__name__)

SPLICING_CONTEXT_BP = 7500  # legacy half-window; margin = this − context_length
MAX_N_FRACTION = 0.5        # above this, the genome sequence is treated as missing

Mut = Tuple[int, str, str]
RefMismatchPolicy = Literal["raise", "warn", "force"]

_SITE_TABLE_COLUMNS = ["position", "site_type", "context", "prob", "annotated"]


class RefMismatchError(ValueError):
    """A variant's REF allele does not match the reference genome."""


class GenomeUnavailableError(RuntimeError):
    """The reference sequence came back (mostly) as ``N`` — genome not configured."""


# ---------------------------------------------------------------------------
# Mutation application
# ---------------------------------------------------------------------------

def _apply_mutation(pre_mrna, pos: int, ref: str, alt: str,
                    on_ref_mismatch: RefMismatchPolicy = "raise") -> None:
    """Apply one ``(pos, ref, alt)`` to a seqmat pre-mRNA — or fail loudly.

    Up to 3.2.x this silently fell through three fallbacks, the last of which
    swallowed every exception, so a variant whose REF did not match the genome
    was *not applied at all* and the prediction equalled the reference (a
    zero-delta, "non-epistatic" call nobody could tell from a true negative).

    ``on_ref_mismatch``:
      - ``"raise"`` (default): raise :class:`RefMismatchError`.
      - ``"warn"``: warn, then substitute anyway (``permissive_ref=True``).
      - ``"force"``: substitute anyway, silently.
    """
    idx = pre_mrna.index
    lo, hi = int(np.min(idx)), int(np.max(idx))
    if not lo <= pos <= hi:
        # seqmat silently skips out-of-window mutations; never let that happen.
        raise ValueError(f"mutation at {pos} lies outside the sequence window [{lo}, {hi}]")
    n_before = len(getattr(pre_mrna, "mutations", []) or [])
    try:
        pre_mrna.apply_mutations((pos, ref, alt))
    except ValueError as exc:
        if "mismatch" not in str(exc).lower():
            raise
        msg = f"REF allele mismatch at {pos}: variant says {ref!r}, reference genome differs"
        if on_ref_mismatch == "raise":
            raise RefMismatchError(
                msg + " (wrong genome build or minus-strand allele? pass "
                "on_ref_mismatch='warn' to substitute anyway)"
            ) from exc
        if on_ref_mismatch == "warn":
            warnings.warn(msg + "; substituting anyway.", RuntimeWarning, stacklevel=4)
        pre_mrna.apply_mutations((pos, ref, alt), permissive_ref=True)
    if ref != alt and len(getattr(pre_mrna, "mutations", []) or []) == n_before:
        raise RuntimeError(f"seqmat did not apply mutation {pos}:{ref}>{alt}")


def _variant_span(v: Variant) -> Tuple[int, int]:
    """Genomic interval touched by a variant (REF bases; insertions → one base)."""
    n_ref = 0 if v.ref == "-" else len(v.ref)
    return v.pos, v.pos + max(n_ref, 1) - 1


def _canonical_variants(mut_ids: Iterable[str]) -> List[Variant]:
    """Parse, sort by (pos, ref, alt) and validate one construct."""
    vs = sorted((Variant.from_id(m) for m in mut_ids), key=lambda v: (v.pos, v.ref, v.alt))
    if not vs:
        raise ValueError("empty construct")
    gene, chrom = vs[0].gene, vs[0].chrom
    for v in vs[1:]:
        if v.gene != gene or v.chrom != chrom:
            raise ValueError(
                f"all variants of a construct must share gene and chromosome; got "
                f"{[(x.gene, x.chrom) for x in vs]}"
            )
    for a, b in zip(vs, vs[1:]):
        if _variant_span(b)[0] <= _variant_span(a)[1]:
            raise ValueError(f"overlapping variants in one construct: {a.mut_id} and {b.mut_id}")
    return vs


def canonical_construct_id(construct: Union[str, Sequence[str]]) -> str:
    """Canonical ``|``-joined id: normalised alleles, sorted by position.

    ``"KRAS:12:200:g:t | KRAS:12:100:A:C"`` → ``"KRAS:12:100:A:C|KRAS:12:200:G:T"``.
    This is the key used by :meth:`OncospliceEngine.scan` output and checkpoints.
    """
    parts = construct.split("|") if isinstance(construct, str) else list(construct)
    return "|".join(v.mut_id for v in _canonical_variants(p for p in parts if p.strip()))


# ---------------------------------------------------------------------------
# Prediction planning
# ---------------------------------------------------------------------------

@dataclass
class _Construct:
    variants: List[Variant]
    lo: int                               # biological window (inclusive)
    hi: int
    construct_id: str = field(init=False)

    def __post_init__(self):
        self.construct_id = "|".join(v.mut_id for v in self.variants)

    @property
    def muts(self) -> List[Mut]:
        return [(v.pos, v.ref, v.alt) for v in self.variants]


@dataclass
class _ContextArrays:
    """Per-construct donor/acceptor arrays on ``positions`` for each context."""
    positions: np.ndarray
    donor: Dict[str, np.ndarray]
    acceptor: Dict[str, np.ndarray]
    interaction_possible: bool = True


def _merge_intervals(intervals: List[Tuple[int, int]], gap: int) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for lo, hi in sorted(intervals):
        if out and lo <= out[-1][1] + gap:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def _site_table_from_arrays(arr: _ContextArrays, ann_d: set, ann_a: set) -> pd.DataFrame:
    """Long-format site table straight from aligned numpy arrays (no melt)."""
    pos = arr.positions
    ctxs = list(arr.donor)
    n, k = len(pos), len(ctxs)
    frames = []
    for site_type, probs, ann in (("donor", arr.donor, ann_d), ("acceptor", arr.acceptor, ann_a)):
        annotated = np.isin(pos, np.fromiter(ann, dtype=np.int64, count=len(ann))) if ann else np.zeros(n, bool)
        frames.append(pd.DataFrame({
            "position": np.tile(pos, k),
            "site_type": site_type,
            "context": np.repeat(ctxs, n),
            "prob": np.concatenate([probs[c] for c in ctxs]).astype(float),
            "annotated": np.tile(annotated, k),
        }))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class OncospliceEngine:
    """Stateful entry point for single- / double- / N-variant analysis.

    Parameters
    ----------
    splicing_engine
        Name (or :class:`SplicingPredictor` instance) for splice-site
        prediction. Accepted names: ``"openspliceai"`` (default),
        ``"spliceai_pytorch"`` (alias ``"spliceai"``), ``"pangolin"``,
        ``"spliceformer"``, ``"average"``, ``"ensemble:a,b,c"``.
        See :mod:`oncosplice.engines`.
    organism
        Genome build for ``seqmat`` (default ``"hg38"``).
    device
        Override device hint forwarded to the predictor.
    delta_threshold
        Per-site Δprob threshold for missplicing classification (default 0.25,
        the Oncosplice paper's value).
    residual_threshold
        Minimum mechanism residual for the epistasis classes (default 0.10;
        see :mod:`oncosplice.scoring.epistasis`).
    on_ref_mismatch
        What to do when a variant's REF allele disagrees with the genome:
        ``"raise"`` (default), ``"warn"`` (substitute anyway, with a warning) or
        ``"force"`` (substitute silently). In :meth:`scan` a raised mismatch
        becomes that construct's ``error``.
    gene_cache_size
        LRU cache size for ``seqmat.Gene`` objects.
    n_ensemble
        Use only the first ``k`` ensemble members (faster, noisier).
    """

    def __init__(
        self,
        splicing_engine: Union[str, SplicingPredictor] = "openspliceai",
        organism: str = "hg38",
        device: Optional[str] = None,
        delta_threshold: float = DEFAULT_DELTA_THRESHOLD,
        residual_threshold: float = DEFAULT_RESIDUAL_THRESHOLD,
        on_ref_mismatch: RefMismatchPolicy = "raise",
        gene_cache_size: int = 32,
        n_ensemble: Optional[int] = None,
    ):
        if on_ref_mismatch not in ("raise", "warn", "force"):
            raise ValueError(f"on_ref_mismatch must be raise/warn/force, got {on_ref_mismatch!r}")
        if isinstance(splicing_engine, SplicingPredictor):
            self.predictor: SplicingPredictor = splicing_engine
        else:
            kwargs = {"device": device} if device is not None else {}
            if n_ensemble is not None:
                kwargs["n_ensemble"] = n_ensemble
            self.predictor = get_predictor(splicing_engine, **kwargs)
        self.splicing_engine = self.predictor.name
        self.organism = organism
        self.delta_threshold = float(delta_threshold)
        self.residual_threshold = float(residual_threshold)
        self.on_ref_mismatch = on_ref_mismatch
        self._gene_cache: "OrderedDict[Tuple[str, str], object]" = OrderedDict()
        self._gene_cache_max = int(gene_cache_size)

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------
    @property
    def margin(self) -> int:
        """bp of biological window kept around every variant."""
        return max(SPLICING_CONTEXT_BP - self.predictor.context_length, 250)

    def _window(self, variants: Sequence[Variant]) -> Tuple[int, int]:
        spans = [_variant_span(v) for v in variants]
        return min(s[0] for s in spans) - self.margin, max(s[1] for s in spans) + self.margin

    # ------------------------------------------------------------------
    # Reference-side helpers (gene / transcript / pre-mRNA)
    # ------------------------------------------------------------------
    def _load_gene(self, gene_name: str):
        from seqmat import Gene
        key = (gene_name, self.organism)
        if key in self._gene_cache:
            self._gene_cache.move_to_end(key)
            return self._gene_cache[key]
        gene = Gene.from_file(gene_name, organism=self.organism)
        if len(self._gene_cache) >= self._gene_cache_max:
            self._gene_cache.popitem(last=False)
        self._gene_cache[key] = gene
        return gene

    def _prepare_reference(self, gene_name: str, positions: Sequence[int],
                           transcript_id: Optional[str]) -> Tuple[object, object]:
        """Load gene, pick the transcript spanning the most ``positions``.

        Returns ``(ref_transcript, ref_pre)``: the first carries the mature mRNA
        and protein; the second is a clone used as the template for every
        pre-mRNA window (:meth:`_make_padded_seq` generates its own region).
        """
        from ._geney_compat import select_transcript
        gene = self._load_gene(gene_name)
        ref = select_transcript(gene, list(positions), transcript_id)
        if ref is None:
            raise ValueError(f"No transcript of {gene_name} spans positions {sorted(set(positions))[:5]}.")
        ref = ref.generate_mature_mrna().generate_protein()
        return ref, ref.clone()

    @staticmethod
    def _annotated_sets(ref_transcript) -> Tuple[set, set]:
        d = getattr(ref_transcript, "donors", None)
        a = getattr(ref_transcript, "acceptors", None)
        return (set(int(x) for x in (d if d is not None else [])),
                set(int(x) for x in (a if a is not None else [])))

    # ------------------------------------------------------------------
    # Sequences
    # ------------------------------------------------------------------
    def _make_padded_seq(self, ref_pre, lo: int, hi: int,
                         mutations: Sequence[Mut] = ()) -> Tuple[str, np.ndarray]:
        """Mutated sequence for biological window ``[lo, hi]`` plus its index.

        Returns ``(sequence, biological_indices)``: ``sequence`` carries
        ``context_length`` bp of real flank on each side (N only past a
        chromosome end); ``biological_indices`` are the genomic coordinates of
        the predictor's output, one per output position (inserted bases repeat
        their anchor coordinate; deleted bases are absent).
        """
        cl = self.predictor.context_length
        start, end = lo - cl, hi + cl
        t = ref_pre.clone()
        t.generate_pre_mrna(region_start=start, region_end=end)
        pm = t.pre_mrna
        for pos, ref, alt in mutations:
            _apply_mutation(pm, int(pos), ref, alt, self.on_ref_mismatch)

        seq, indices = pm.seq, np.asarray(pm.index)
        # N-pad past chromosome ends (seqmat clips the region there).
        low_missing = max(0, int(indices.min()) - start)
        high_missing = max(0, end - int(indices.max()))
        if low_missing or high_missing:
            low_pad = np.arange(start, start + low_missing)
            high_pad = np.arange(end - high_missing + 1, end + 1)
            if getattr(pm, "rev", False):
                seq = "N" * high_missing + seq + "N" * low_missing
                indices = np.concatenate([high_pad[::-1], indices, low_pad[::-1]])
            else:
                seq = "N" * low_missing + seq + "N" * high_missing
                indices = np.concatenate([low_pad, indices, high_pad])

        seq = seq.upper()
        bio = seq[cl:len(seq) - cl] if cl else seq
        if bio and bio.count("N") / len(bio) > MAX_N_FRACTION:
            raise GenomeUnavailableError(
                f"reference sequence for [{lo}, {hi}] is {bio.count('N') / len(bio):.0%} N — "
                "the genome FASTA is probably not configured for seqmat "
                "(see seqmat.setup_genomics_data / seqmat.set_fasta_path)."
            )
        biological_indices = indices[cl:len(indices) - cl] if cl else indices
        return seq, biological_indices.astype(np.int64)

    # ------------------------------------------------------------------
    # Planning + batched prediction
    # ------------------------------------------------------------------
    def _predict_constructs(
        self, ref_pre, constructs: List[_Construct],
    ) -> Dict[str, Union[_ContextArrays, Exception]]:
        """Predict every context of every construct in one batched call.

        Returns ``{construct_id: _ContextArrays | Exception}`` — a construct
        whose sequence could not be built (e.g. a REF mismatch) maps to the
        exception instead of aborting the batch.
        """
        cl = self.predictor.context_length
        equivariant = bool(getattr(self.predictor, "translation_equivariant", True))
        single_half = max(self.margin, cl)

        jobs: Dict[tuple, Tuple[int, int, Tuple[Mut, ...]]] = {}

        def add(key, lo, hi, muts):
            jobs.setdefault(key, (lo, hi, tuple(muts)))

        def far_apart(c: _Construct) -> bool:
            spans = [_variant_span(v) for v in c.variants]
            return all(b[0] - a[1] > 2 * cl for a, b in zip(spans, spans[1:]))

        ref_clusters: List[Tuple[int, int]] = []
        if equivariant:
            ref_clusters = _merge_intervals([(c.lo, c.hi) for c in constructs], gap=2 * cl)
            for lo, hi in ref_clusters:
                add(("ref", lo, hi), lo, hi, ())
            for c in constructs:
                for v in c.variants:
                    s_lo, s_hi = _variant_span(v)
                    add(("single", v.pos, v.ref, v.alt), s_lo - single_half, s_hi + single_half,
                        [(v.pos, v.ref, v.alt)])
                if len(c.variants) > 1 and not far_apart(c):
                    add(("joint", c.construct_id), c.lo, c.hi, c.muts)
        else:
            for c in constructs:
                add(("ref", c.lo, c.hi), c.lo, c.hi, ())
                for v in c.variants:
                    add(("single", v.pos, v.ref, v.alt, c.lo, c.hi), c.lo, c.hi,
                        [(v.pos, v.ref, v.alt)])
                if len(c.variants) > 1:
                    add(("joint", c.construct_id), c.lo, c.hi, c.muts)

        # Build sequences; a failing job poisons only the constructs using it.
        keys, seqs, idxs = [], [], []
        failed: Dict[tuple, Exception] = {}
        for key, (lo, hi, muts) in jobs.items():
            try:
                seq, idx = self._make_padded_seq(ref_pre, lo, hi, muts)
            except GenomeUnavailableError:
                raise
            except Exception as exc:  # noqa: BLE001 — recorded per construct
                failed[key] = exc
                continue
            keys.append(key)
            seqs.append(seq)
            idxs.append(idx)

        logger.info("predicting %d sequences (%d ref, %d single, %d joint)", len(seqs),
                    sum(k[0] == "ref" for k in keys), sum(k[0] == "single" for k in keys),
                    sum(k[0] == "joint" for k in keys))
        preds = self.predictor.predict_many(seqs) if seqs else []
        series: Dict[tuple, Tuple[pd.Series, pd.Series]] = {}
        for key, idx, pred in zip(keys, idxs, preds):
            if pred.length != len(idx):
                raise RuntimeError(
                    f"predictor output length ({pred.length}) does not match index "
                    f"length ({len(idx)}) — engine={self.splicing_engine!r}"
                )
            keep = ~pd.Index(idx).duplicated(keep="first")    # inserted bases → anchor value
            series[key] = (pd.Series(pred.donor[keep], index=idx[keep]),
                           pd.Series(pred.acceptor[keep], index=idx[keep]))

        def get(key):
            if key in failed:
                raise failed[key]
            return series[key]

        out: Dict[str, Union[_ContextArrays, Exception]] = {}
        for c in constructs:
            try:
                positions = np.arange(c.lo, c.hi + 1, dtype=np.int64)
                if equivariant:
                    cl_lo, cl_hi = next(iv for iv in ref_clusters if iv[0] <= c.lo and c.hi <= iv[1])
                    ref_d, ref_a = get(("ref", cl_lo, cl_hi))
                else:
                    ref_d, ref_a = get(("ref", c.lo, c.hi))
                ref_d = ref_d.reindex(positions).fillna(0.0).to_numpy()
                ref_a = ref_a.reindex(positions).fillna(0.0).to_numpy()

                donor = {"ref": ref_d}
                acceptor = {"ref": ref_a}
                for i, v in enumerate(c.variants, start=1):
                    if equivariant:
                        key = ("single", v.pos, v.ref, v.alt)
                        s_lo, s_hi = jobs[key][0], jobs[key][1]
                    else:
                        key = ("single", v.pos, v.ref, v.alt, c.lo, c.hi)
                        s_lo, s_hi = c.lo, c.hi
                    m_d, m_a = get(key)
                    inside = (positions >= s_lo) & (positions <= s_hi)
                    # Inside the single's own window: its prediction (deleted
                    # bases → 0, the site is gone). Outside: identical to ref.
                    donor[f"mut{i}"] = np.where(inside, m_d.reindex(positions).fillna(0.0).to_numpy(), ref_d)
                    acceptor[f"mut{i}"] = np.where(inside, m_a.reindex(positions).fillna(0.0).to_numpy(), ref_a)

                n = len(c.variants)
                interaction = True
                if n == 1:
                    donor["event"], acceptor["event"] = donor["mut1"], acceptor["mut1"]
                elif ("joint", c.construct_id) in jobs:
                    e_d, e_a = get(("joint", c.construct_id))
                    donor["event"] = e_d.reindex(positions).fillna(0.0).to_numpy()
                    acceptor["event"] = e_a.reindex(positions).fillna(0.0).to_numpy()
                else:
                    # No site sees two variants → the joint is exactly additive.
                    interaction = False
                    donor["event"] = sum(donor[f"mut{i}"] for i in range(1, n + 1)) - (n - 1) * ref_d
                    acceptor["event"] = sum(acceptor[f"mut{i}"] for i in range(1, n + 1)) - (n - 1) * ref_a
                out[c.construct_id] = _ContextArrays(positions, donor, acceptor, interaction)
            except Exception as exc:  # noqa: BLE001
                out[c.construct_id] = exc
        return out

    # ------------------------------------------------------------------
    # Isoform scoring (protein library)
    # ------------------------------------------------------------------
    def _score_isoforms(
        self,
        ref_transcript,
        site_table_for_context: pd.DataFrame,
        context: str,
        max_isoforms: Optional[int],
        mutations: Sequence[Mut] = (),
    ) -> Tuple[pd.DataFrame, float, float]:
        """Enumerate alternative isoforms via SpliceSimulator and score each.

        ``mutations`` are applied to every isoform's mature mRNA before
        translation, so the variant protein carries the coding change itself
        (missense / nonsense / frameshift) on top of the splicing change. Up
        to 3.2.x they were not passed, so a stop-gain with no splicing effect
        scored 0.

        Returns ``(isoforms_df, aggregate_score, max_percentile)``. Requires the
        optional ``geney`` dependency (``pip install oncosplice[protein]``).
        """
        try:
            from ._geney_compat import SpliceSimulator
        except ImportError as exc:
            raise ImportError(
                "Protein-library / Oncosplice score requires the `geney` package. "
                "Install with `pip install oncosplice[protein]`, or use "
                "`protein=False` for splicing-epistasis classification only."
            ) from exc

        wide_for_ctx = self._site_table_to_legacy_wide(site_table_for_context, context)
        kwargs = dict(feature=context, max_distance=100_000_000)
        try:
            ss = SpliceSimulator(wide_for_ctx, ref_transcript, mutations=list(mutations), **kwargs)
        except TypeError:   # geney < 2.3 has no `mutations=` — warn, don't hide it
            if mutations:
                warnings.warn(
                    "installed geney's SpliceSimulator does not accept `mutations=`; "
                    "variant proteins will not carry the coding change. Upgrade geney.",
                    RuntimeWarning, stacklevel=2,
                )
            ss = SpliceSimulator(wide_for_ctx, ref_transcript, **kwargs)

        cons_vector = getattr(ref_transcript, "cons_vector", None)
        if cons_vector is None:
            warnings.warn(
                "reference transcript has no conservation vector; the Oncosplice "
                "score falls back to uniform weights (an unweighted indel penalty).",
                RuntimeWarning, stacklevel=2,
            )
            cons_vector = np.ones(len(getattr(ref_transcript, "protein", "") or "X"))
        cons_vector = np.asarray(cons_vector, dtype=float)

        try:
            isoforms_iter = ss.get_viable_transcripts(metadata=True, max_isoforms=max_isoforms)
        except TypeError:
            isoforms_iter = ss.get_viable_transcripts(metadata=True)

        rows = []
        for n, (var_t, md) in enumerate(isoforms_iter):
            if max_isoforms is not None and n >= max_isoforms:
                break
            score = oncosplice_score(ref_transcript.protein or "", var_t.protein or "", cons_vector)
            rows.append({
                "isoform_id":       md.get("isoform_id", ""),
                "prevalence":       float(md.get("isoform_prevalence", 0.0)),
                "splicing_changes": md.get("summary", "-"),
                "oncosplice_score": score.score,
                "percentile":       score.percentile,
                "n_deletions":      score.n_deletions,
                "n_insertions":     score.n_insertions,
                "variant_protein":  var_t.protein or "",
                "es":  md.get("es", ""),
                "ir":  md.get("ir", ""),
                "pes": md.get("pes", ""),
                "pir": md.get("pir", ""),
                "ne":  md.get("ne", ""),
            })

        df = pd.DataFrame(rows)
        agg_score = aggregate_isoform_scores(
            list(zip(df["oncosplice_score"], df["prevalence"])) if not df.empty else []
        )
        agg_pctl = float(df["percentile"].max()) if not df.empty else 0.0
        return df, agg_score, agg_pctl

    @staticmethod
    def _site_table_to_legacy_wide(site_table: pd.DataFrame, context: str) -> pd.DataFrame:
        """Long site_table → geney's wide ``(site_type, metric)`` format for SpliceSimulator."""
        if site_table.empty:
            return site_table
        sub = site_table[site_table.context.isin(["ref", context])]
        wide = (
            sub.assign(metric=np.where(sub.context == "ref", "ref_prob", f"{context}_prob"))
            .pivot_table(index=["position", "site_type", "annotated"],
                         columns="metric", values="prob", aggfunc="first")
            .reset_index()
        )
        wide.columns.name = None
        parts = []
        for st in ("donor", "acceptor"):
            part = wide[wide.site_type == st].drop(columns="site_type").set_index("position")
            if part.empty:
                continue
            part.columns = pd.MultiIndex.from_product([[f"{st}s"], part.columns])
            parts.append(part)
        return pd.concat(parts, axis=1) if parts else pd.DataFrame()

    # ------------------------------------------------------------------
    # Shared per-construct summary
    # ------------------------------------------------------------------
    def _intron_summary(self, site_table: pd.DataFrame, positions: Sequence[int],
                        ann_d: set, ann_a: set, n: int) -> dict:
        """Intron/exon-level PSI residuals at the smallest annotated
        (donor, acceptor) pair bracketing all variants (NaN if none, or if its
        ends fall outside the predicted window)."""
        keys = ("psi_event", "psi_ref", "psi_expected", "psi_residual",
                "psi_mean_event", "psi_mean_ref", "psi_mean_expected", "psi_mean_residual")
        out = {"intron_donor_pos": None, "intron_acceptor_pos": None, **{k: float("nan") for k in keys}}
        try:
            d_pos, a_pos = auto_derive_intron(ann_d, ann_a, positions)
        except ValueError:
            return out
        out["intron_donor_pos"], out["intron_acceptor_pos"] = d_pos, a_pos
        in_window = set(site_table.position.unique())
        if d_pos not in in_window or a_pos not in in_window:
            return out
        wide = site_table_wide(site_table)
        intron = query_intron_from_table(wide, d_pos, a_pos, n_variants=n)
        out.update({
            "psi_event": intron.psi.get("event", float("nan")),
            "psi_ref": intron.psi.get("ref", float("nan")),
            "psi_expected": intron.psi_expected,
            "psi_residual": intron.psi_residual,
            "psi_mean_event": intron.psi_mean.get("event", float("nan")),
            "psi_mean_ref": intron.psi_mean.get("ref", float("nan")),
            "psi_mean_expected": intron.psi_mean_expected,
            "psi_mean_residual": intron.psi_mean_residual,
        })
        return out

    # ------------------------------------------------------------------
    # Public: single-variant analysis
    # ------------------------------------------------------------------
    def analyze_single(
        self,
        mut_id: str,
        *,
        transcript_id: Optional[str] = None,
        max_isoforms: Optional[int] = None,
        protein: bool = True,
    ) -> SingleVariantResult:
        """Missplicing profile (+ optional protein library) for one variant."""
        v = Variant.from_id(mut_id)
        ref, ref_pre = self._prepare_reference(v.gene, [v.pos], transcript_id)
        ann_d, ann_a = self._annotated_sets(ref)
        lo, hi = self._window([v])
        c = _Construct([v], lo, hi)
        arr = self._predict_constructs(ref_pre, [c])[c.construct_id]
        if isinstance(arr, Exception):
            raise arr
        full = _site_table_from_arrays(arr, ann_d, ann_a)
        site_table = full[full.context.isin(["ref", "event"])].reset_index(drop=True)

        events = classify_missplicing(site_table, context="event", threshold=self.delta_threshold)
        missplicing = MissplicingProfile(**missplicing_to_dict(events))

        if protein:
            isoforms_df, agg_score, agg_pctl = self._score_isoforms(
                ref, site_table, context="event", max_isoforms=max_isoforms, mutations=c.muts,
            )
        else:
            isoforms_df, agg_score, agg_pctl = pd.DataFrame(), 0.0, 0.0

        return SingleVariantResult(
            mut_id=v.mut_id,
            gene=v.gene,
            transcript_id=getattr(ref, "transcript_id", ""),
            splicing_engine=self.splicing_engine,
            central_position=int(v.pos),
            missplicing=missplicing,
            max_splicing_delta=max_splicing_delta(site_table, context="event"),
            isoforms=isoforms_df,
            oncosplice_score=float(agg_score),
            percentile=float(agg_pctl),
            site_table=site_table,
            reference_protein=getattr(ref, "protein", "") or "",
            reference_mrna=getattr(getattr(ref, "mature_mrna", None), "seq", "") or "",
        )

    # ------------------------------------------------------------------
    # Public: double-variant analysis (thin wrapper around analyze_multi)
    # ------------------------------------------------------------------
    def analyze_pair(
        self,
        mut1_id: str,
        mut2_id: Optional[str] = None,
        *,
        transcript_id: Optional[str] = None,
        max_isoforms: Optional[int] = None,
        protein: bool = True,
    ) -> DoubleVariantResult:
        """Epistasis analysis of two variants (accepts two ids or one ``"a|b"``)."""
        ids = [mut1_id, mut2_id] if mut2_id is not None else mut1_id.split("|")
        if len(ids) != 2:
            raise ValueError("Pass two mut_ids or one 'mut1|mut2' string.")
        m, mut_scores, mut_isoforms = self._analyze_multi(
            ids, transcript_id=transcript_id, max_isoforms=max_isoforms, protein=protein,
        )
        v1, v2 = (Variant.from_id(x) for x in m.mut_ids)
        s1, s2 = mut_scores if mut_scores else (0.0, 0.0)
        event = m.oncosplice_score_event or 0.0
        # Additive null on protein scores; the reference scores 0 by definition.
        score_residual = (event - (s1 + s2)) if mut_scores else 0.0
        return DoubleVariantResult(
            mut1_id=v1.mut_id,
            mut2_id=v2.mut_id,
            epistasis_id=m.construct_id,
            gene=m.gene,
            transcript_id=m.transcript_id,
            splicing_engine=self.splicing_engine,
            distance=abs(v2.pos - v1.pos),
            central_position=int(m.central_position),
            pair_classification=m.pair_classification,
            score_residual=float(score_residual),
            oncosplice_scores={"ref": 0.0, "mut1": s1, "mut2": s2, "event": event},
            oncosplice_percentiles={},
            site_residuals=m.site_residuals,
            epistasis_summary=m.epistasis_summary,
            site_table=m.site_table,
            isoforms_event=m.isoforms_event,
            isoforms_mut1=mut_isoforms[0] if mut_isoforms else None,
            isoforms_mut2=mut_isoforms[1] if mut_isoforms else None,
            reference_protein=m.reference_protein,
        )

    # ------------------------------------------------------------------
    # Public: N-variant analysis
    # ------------------------------------------------------------------
    def analyze_multi(
        self,
        mut_ids: Union[Sequence[str], str],
        *,
        transcript_id: Optional[str] = None,
        max_isoforms: Optional[int] = None,
        protein: bool = True,
    ) -> MultiVariantResult:
        """Splicing residuals + classification for an N-variant construct.

        Variants are put in canonical order (by position), so ``mut1`` is the
        upstream-most variant. We predict ``ref``, each single mutant and the
        joint ``event``; residuals are ``event − (Σ mut_i − (N−1)·ref)``.
        """
        return self._analyze_multi(mut_ids, transcript_id=transcript_id,
                                   max_isoforms=max_isoforms, protein=protein)[0]

    def _analyze_multi(self, mut_ids, *, transcript_id, max_isoforms, protein):
        if isinstance(mut_ids, str):
            mut_ids = [m for m in mut_ids.split("|") if m.strip()]
        if len(mut_ids) < 2:
            raise ValueError("analyze_multi requires at least 2 mutations.")
        variants = _canonical_variants(mut_ids)
        n = len(variants)
        gene = variants[0].gene
        ref, ref_pre = self._prepare_reference(gene, [v.pos for v in variants], transcript_id)
        ann_d, ann_a = self._annotated_sets(ref)
        lo, hi = self._window(variants)
        c = _Construct(variants, lo, hi)
        arr = self._predict_constructs(ref_pre, [c])[c.construct_id]
        if isinstance(arr, Exception):
            raise arr
        site_table = _site_table_from_arrays(arr, ann_d, ann_a)
        site_residuals = compute_site_residuals_multi(
            site_table, n_variants=n, threshold=self.residual_threshold,
        )
        summary = summarize_residuals(site_residuals)
        summary["interaction_possible"] = arr.interaction_possible
        summary.update(self._intron_summary(site_table, [v.pos for v in variants], ann_d, ann_a, n))

        isoforms_event = agg_event = None
        mut_scores: Optional[List[float]] = None
        mut_isoforms: Optional[List[pd.DataFrame]] = None
        if protein:
            isoforms_event, agg_event, _ = self._score_isoforms(
                ref, site_table, context="event", max_isoforms=max_isoforms, mutations=c.muts,
            )
            mut_scores, mut_isoforms = [], []
            for i, v in enumerate(variants, start=1):
                df_i, agg_i, _ = self._score_isoforms(
                    ref, site_table, context=f"mut{i}", max_isoforms=max_isoforms,
                    mutations=[(v.pos, v.ref, v.alt)],
                )
                mut_scores.append(float(agg_i))
                mut_isoforms.append(df_i)

        result = MultiVariantResult(
            construct_id=c.construct_id,
            mut_ids=[v.mut_id for v in variants],
            gene=gene,
            transcript_id=getattr(ref, "transcript_id", ""),
            splicing_engine=self.splicing_engine,
            n_variants=n,
            central_position=int((variants[0].pos + variants[-1].pos) // 2),
            pair_classification=summary["pair_classification"],
            site_residuals=site_residuals,
            epistasis_summary=summary,
            site_table=site_table,
            isoforms_event=isoforms_event,
            oncosplice_score_event=agg_event,
            reference_protein=getattr(ref, "protein", "") or "",
        )
        return result, mut_scores, mut_isoforms

    # ------------------------------------------------------------------
    # Public: targeted site / intron queries
    # ------------------------------------------------------------------
    def query_site(
        self,
        mut_ids: Union[Sequence[str], str],
        position: int,
        site_type: str,
        *,
        transcript_id: Optional[str] = None,
    ) -> SiteQueryResult:
        """Per-context probabilities + additive residual at one splice site.

        ``site_type`` is ``'acceptor'`` or ``'donor'``. Returns a
        :class:`SiteQueryResult` with ``contexts`` (ref, mut1..N, event),
        ``expected = Σ p_mut_i − (N−1)·p_ref`` and ``residual = p_event − expected``.
        Missing predictions are NaN-filled with a warning.
        """
        m = self.analyze_multi(mut_ids, transcript_id=transcript_id, protein=False)
        wide = site_table_wide(m.site_table)
        return query_site_from_table(wide, int(position), site_type, n_variants=m.n_variants)

    def query_intron(
        self,
        mut_ids: Union[Sequence[str], str],
        *,
        donor_pos: Optional[int] = None,
        acceptor_pos: Optional[int] = None,
        transcript_id: Optional[str] = None,
    ) -> IntronQueryResult:
        """Per-context PSI + additive residual for an intron / exon.

        ``PSI(ctx) = p_acceptor(ctx) × p_donor(ctx)``;
        ``psi_residual = PSI(event) − [Σ PSI(mut_i) − (N−1)·PSI(ref)]``.

        If ``donor_pos`` or ``acceptor_pos`` are omitted, both are auto-derived
        as the smallest annotated (donor, acceptor) pair that brackets the
        variant positions (strand-agnostic).
        """
        m = self.analyze_multi(mut_ids, transcript_id=transcript_id, protein=False)
        wide = site_table_wide(m.site_table)
        if donor_pos is None or acceptor_pos is None:
            ann_d = wide[(wide.site_type == "donor") & wide.annotated].position.tolist()
            ann_a = wide[(wide.site_type == "acceptor") & wide.annotated].position.tolist()
            d_auto, a_auto = auto_derive_intron(ann_d, ann_a, [Variant.from_id(s).pos for s in m.mut_ids])
            if donor_pos is None:
                donor_pos = d_auto
            if acceptor_pos is None:
                acceptor_pos = a_auto
        return query_intron_from_table(wide, int(donor_pos), int(acceptor_pos), n_variants=m.n_variants)

    # ------------------------------------------------------------------
    # Public: batched scan
    # ------------------------------------------------------------------
    SCAN_FIELDS = [
        "construct_id", "n_variants", "pair_classification",
        "max_abs_residual", "max_abs_residual_logit", "max_abs_event_delta",
        "n_del_syn", "n_cryp_syn", "n_rescue", "n_cryp_rescue",
        "max_rescue_residual", "max_cryptic_rescue_residual",
        "max_deletion_synergy_residual", "max_cryptic_synergy_residual",
        "interaction_possible",
        "intron_donor_pos", "intron_acceptor_pos",
        "psi_event", "psi_ref", "psi_expected", "psi_residual",
        "psi_mean_event", "psi_mean_ref", "psi_mean_expected", "psi_mean_residual",
        "transcript_id", "engine", "error",
    ]
    SINGLES_FIELDS = [
        "mut_id", "gene",
        "max_abs_delta", "max_delta_signed",
        "max_delta_position", "max_delta_site_type",
        "max_delta_annotated", "max_mut_prob", "max_ref_prob",
        "n_sites_delta_0.15", "n_sites_delta_0.30",
        "missplicing", "transcript_id", "engine", "error",
    ]

    @staticmethod
    def _read_checkpoint(path: Optional[Path], key: str) -> pd.DataFrame:
        if path is None or not path.exists() or path.stat().st_size == 0:
            return pd.DataFrame()
        try:
            prior = pd.read_csv(path)
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"could not read checkpoint {path}: {exc}; starting fresh.",
                          RuntimeWarning, stacklevel=3)
            return pd.DataFrame()
        if key not in prior.columns:
            return pd.DataFrame()
        prior[key] = prior[key].astype(str)
        # A crashed run can leave an errored row followed by a good retry.
        return prior.drop_duplicates(subset=key, keep="last")

    def _single_summary(self, mid: str, gene: str, arr: _ContextArrays,
                        ann_d: set, ann_a: set, transcript_id: str) -> dict:
        """Largest single-variant change over donor and acceptor tracks."""
        best = {"abs": 0.0, "delta": 0.0, "pos": 0, "st": "", "ann": False, "mut": 0.0, "ref": 0.0}
        n15 = n30 = 0
        for st, probs, ann in (("donor", arr.donor, ann_d), ("acceptor", arr.acceptor, ann_a)):
            delta = probs["mut1"] - probs["ref"]
            absd = np.abs(delta)
            n15 += int((absd >= 0.15).sum())
            n30 += int((absd >= 0.30).sum())
            if len(absd) and absd.max() > best["abs"]:
                i = int(absd.argmax())
                p = int(arr.positions[i])
                best = {"abs": float(absd[i]), "delta": float(delta[i]), "pos": p, "st": st,
                        "ann": p in ann, "mut": float(probs["mut1"][i]), "ref": float(probs["ref"][i])}
        return {
            "mut_id": mid, "gene": gene,
            "max_abs_delta": best["abs"], "max_delta_signed": best["delta"],
            "max_delta_position": best["pos"], "max_delta_site_type": best["st"],
            "max_delta_annotated": best["ann"], "max_mut_prob": best["mut"], "max_ref_prob": best["ref"],
            "n_sites_delta_0.15": n15, "n_sites_delta_0.30": n30,
            "missplicing": bool(best["abs"] >= self.delta_threshold),
            "transcript_id": transcript_id, "engine": self.splicing_engine, "error": None,
        }

    def _summarize_construct(self, c: _Construct, arr: _ContextArrays,
                             ann_d: set, ann_a: set, transcript_id: str) -> dict:
        n = len(c.variants)
        row = {"construct_id": c.construct_id, "n_variants": n,
               "transcript_id": transcript_id, "engine": self.splicing_engine, "error": None}
        site_table = _site_table_from_arrays(arr, ann_d, ann_a)
        if n == 1:
            delta = abs(float(max_splicing_delta(site_table, context="event")))
            row.update({"pair_classification": "singleton", "max_abs_residual": delta,
                        "max_abs_event_delta": delta, "n_del_syn": 0, "n_cryp_syn": 0,
                        "n_rescue": 0, "n_cryp_rescue": 0})
            return row
        sr = compute_site_residuals_multi(site_table, n_variants=n, threshold=self.residual_threshold)
        summary = summarize_residuals(sr)
        row.update({k: summary[k] for k in self.SCAN_FIELDS if k in summary})
        row["interaction_possible"] = arr.interaction_possible
        row.update(self._intron_summary(site_table, [v.pos for v in c.variants], ann_d, ann_a, n))
        return row

    def scan(
        self,
        constructs: Union[Sequence[str], Sequence[Sequence[str]]],
        *,
        transcript_id: Optional[str] = None,
        progress: bool = True,
        checkpoint_path: Optional[Union[str, Path]] = None,
        singles_checkpoint_path: Optional[Union[str, Path]] = None,
        resume: bool = True,
        batch_size: int = 512,
    ) -> pd.DataFrame:
        """Fast residual-only scan over many constructs **of one gene**.

        Each construct is a list of mutation ids or one ``"a|b|c"`` string.
        Returns one row per *unique canonical* construct (see
        :func:`canonical_construct_id`), keyed by ``construct_id``.

        - Predictions are planned as described in the module docstring and run
          through :meth:`SplicingPredictor.predict_many` in groups of
          ``batch_size`` constructs.
        - A construct that cannot be built (unparseable id, REF mismatch,
          overlapping variants, no spanning transcript) gets an ``error`` row
          instead of aborting the scan.
        - ``checkpoint_path`` appends each finished row to a CSV. With
          ``resume=True`` rows already in it are not recomputed **and are
          included in the returned frame**.
        - ``singles_checkpoint_path`` writes one summary row per unique variant.
        """
        return self._scan(constructs, transcript_id=transcript_id, progress=progress,
                          checkpoint_path=checkpoint_path,
                          singles_checkpoint_path=singles_checkpoint_path,
                          resume=resume, batch_size=batch_size)

    def _scan(self, constructs, *, transcript_id=None, progress=True, checkpoint_path=None,
              singles_checkpoint_path=None, resume=True, batch_size=512,
              prior: Optional[pd.DataFrame] = None, prior_singles: Optional[set] = None):
        cp_path = Path(checkpoint_path) if checkpoint_path else None
        sing_path = Path(singles_checkpoint_path) if singles_checkpoint_path else None

        # ---- Parse + canonicalise; bad ids become error rows -------------
        rows: Dict[str, dict] = {}
        parsed: Dict[str, List[Variant]] = {}
        for raw in constructs:
            parts = raw.split("|") if isinstance(raw, str) else list(raw)
            try:
                vs = _canonical_variants(p for p in parts if str(p).strip())
            except Exception as exc:  # noqa: BLE001
                key = raw if isinstance(raw, str) else "|".join(map(str, raw))
                rows[key] = {"construct_id": key, "engine": self.splicing_engine, "error": str(exc)}
                continue
            parsed.setdefault("|".join(v.mut_id for v in vs), vs)
        if not parsed:
            return pd.DataFrame(list(rows.values()), columns=self.SCAN_FIELDS)
        genes = {vs[0].gene for vs in parsed.values()}
        if len(genes) > 1:
            raise ValueError(f"scan() takes one gene per call; got {sorted(genes)}. "
                             "Use classify_dataframe() for multi-gene inputs.")
        gene = genes.pop()

        # ---- Resume ------------------------------------------------------
        if prior is None:
            prior = self._read_checkpoint(cp_path, "construct_id") if resume else pd.DataFrame()
        done = set(prior["construct_id"]) if not prior.empty else set()
        if prior_singles is None:
            ps = self._read_checkpoint(sing_path, "mut_id") if (resume and sing_path) else pd.DataFrame()
            prior_singles = set(ps["mut_id"]) if not ps.empty else set()
        todo = {cid: vs for cid, vs in parsed.items() if cid not in done}

        # ---- Reference ---------------------------------------------------
        if todo:
            all_pos = [v.pos for vs in todo.values() for v in vs]
            try:
                ref, ref_pre = self._prepare_reference(gene, all_pos, transcript_id)
            except Exception as exc:  # noqa: BLE001 — whole-gene failure
                for cid in todo:
                    rows[cid] = {"construct_id": cid, "engine": self.splicing_engine, "error": str(exc)}
                todo = {}
        if todo:
            tx_id = getattr(ref, "transcript_id", "")
            ann_d, ann_a = self._annotated_sets(ref)
            logger.info("scan %s: %d constructs (%d resumed) on %s", gene, len(todo), len(done), tx_id)

        cp_fh = sing_fh = None
        cp_writer = sing_writer = None
        try:
            if cp_path is not None and todo:
                new = not cp_path.exists() or cp_path.stat().st_size == 0
                cp_fh = open(cp_path, "a", newline="")
                cp_writer = _csv.DictWriter(cp_fh, fieldnames=self.SCAN_FIELDS, extrasaction="ignore")
                if new:
                    cp_writer.writeheader()
            if sing_path is not None and todo:
                new = not sing_path.exists() or sing_path.stat().st_size == 0
                sing_fh = open(sing_path, "a", newline="")
                sing_writer = _csv.DictWriter(sing_fh, fieldnames=self.SINGLES_FIELDS, extrasaction="ignore")
                if new:
                    sing_writer.writeheader()

            items = list(todo.items())
            batches = [items[i:i + batch_size] for i in range(0, len(items), max(1, batch_size))]
            pbar = None
            if progress and items:
                try:
                    from tqdm import tqdm
                    pbar = tqdm(total=len(items), desc=f"scan {gene} ({self.splicing_engine})")
                except ImportError:
                    pass

            singles_written = set(prior_singles)
            for batch in batches:
                cs = [_Construct(vs, *self._window(vs)) for _, vs in batch]
                # Singles report reuses the single-variant predictions for free.
                if sing_writer is not None:
                    extra = {}
                    for c in cs:
                        for v in c.variants:
                            if v.mut_id not in singles_written and v.mut_id not in extra:
                                extra[v.mut_id] = _Construct([v], *self._window([v]))
                    cs_all = cs + [x for k, x in extra.items() if k not in {c.construct_id for c in cs}]
                else:
                    cs_all = cs
                results = self._predict_constructs(ref_pre, cs_all)
                for c in cs:
                    res = results[c.construct_id]
                    if isinstance(res, Exception):
                        row = {"construct_id": c.construct_id, "n_variants": len(c.variants),
                               "transcript_id": tx_id, "engine": self.splicing_engine,
                               "error": f"{type(res).__name__}: {res}"}
                    else:
                        try:
                            row = self._summarize_construct(c, res, ann_d, ann_a, tx_id)
                        except Exception as exc:  # noqa: BLE001
                            row = {"construct_id": c.construct_id, "engine": self.splicing_engine,
                                   "error": f"{type(exc).__name__}: {exc}"}
                    rows[c.construct_id] = row
                    if cp_writer is not None:
                        cp_writer.writerow(row)
                if sing_writer is not None:
                    for c in cs_all:
                        for v in c.variants:
                            if v.mut_id in singles_written or v.mut_id not in results:
                                continue
                            res = results[v.mut_id]
                            if isinstance(res, Exception):
                                srow = {"mut_id": v.mut_id, "gene": gene, "engine": self.splicing_engine,
                                        "error": f"{type(res).__name__}: {res}"}
                            else:
                                srow = self._single_summary(v.mut_id, gene, res, ann_d, ann_a, tx_id)
                            sing_writer.writerow(srow)
                            singles_written.add(v.mut_id)
                    sing_fh.flush()
                if cp_fh is not None:
                    cp_fh.flush()
                if pbar is not None:
                    pbar.update(len(batch))
            if pbar is not None:
                pbar.close()
        finally:
            for fh in (cp_fh, sing_fh):
                if fh is not None:
                    fh.close()

        out = pd.DataFrame(list(rows.values()))
        if not prior.empty:
            out = pd.concat([prior[prior.construct_id.isin(parsed)], out], ignore_index=True)
        return out.reindex(columns=list(dict.fromkeys(self.SCAN_FIELDS + list(out.columns))))

    # ------------------------------------------------------------------
    # Convenience: apply analyze_pair to every row of a DataFrame
    # ------------------------------------------------------------------
    def score_pairs_dataframe(
        self,
        df: pd.DataFrame,
        *,
        mut1_col: str = "mut1_id",
        mut2_col: str = "mut2_id",
        progress: bool = False,
    ) -> pd.DataFrame:
        """Apply :meth:`analyze_pair` to every row; merge summary columns back.

        Slow per-pair path (includes Oncosplice protein scoring). Use
        :meth:`classify_dataframe` for fast bulk classification.
        """
        pairs = list(zip(df[mut1_col], df[mut2_col]))
        iterator = pairs
        if progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(pairs)
            except ImportError:
                pass
        records = []
        for m1, m2 in iterator:
            try:
                r = self.analyze_pair(m1, m2)
                records.append({"error": None, **r.summary()})
            except Exception as exc:  # noqa: BLE001
                logger.warning("analyze_pair failed for %s|%s: %s", m1, m2, exc)
                records.append({"error": str(exc)})
        out = pd.DataFrame(records)
        res = df.copy()
        for col in out.columns:          # positional: robust to duplicate indexes
            res[col] = out[col].to_numpy()
        return res

    # ------------------------------------------------------------------
    # Convenience: bulk-classify a DataFrame (fast scan path)
    # ------------------------------------------------------------------
    def classify_dataframe(
        self,
        df: pd.DataFrame,
        *,
        epistasis_id_col: Optional[str] = None,
        mut1_col: Optional[str] = None,
        mut2_col: Optional[str] = None,
        checkpoint_path: Optional[Union[str, Path]] = None,
        singles_checkpoint_path: Optional[Union[str, Path]] = None,
        resume: bool = True,
        progress: bool = True,
        sort_by_gene: bool = True,  # kept for API compatibility; grouping is always by gene
    ) -> pd.DataFrame:
        """Bulk-classify a DataFrame of pair / N-variant IDs via :meth:`scan`.

        Pass either ``epistasis_id_col`` (``"GENE:CHR:POS:REF:ALT|…"``) or both
        ``mut1_col`` and ``mut2_col``. Returns a copy of ``df`` (same rows, same
        order, same index — duplicates allowed) with :attr:`SCAN_FIELDS` columns
        added. ``construct_id`` is the canonical id; rows that could not be parsed
        carry an ``error`` and NaN results, never a silent NaN.

        Identical constructs (in any order or case) are computed once. With a
        ``checkpoint_path``, finished rows survive crashes and, with
        ``resume=True``, are reloaded into the returned frame.
        """
        if epistasis_id_col is not None:
            ids = df[epistasis_id_col].astype(str).tolist()
        elif mut1_col is not None and mut2_col is not None:
            ids = (df[mut1_col].astype(str) + "|" + df[mut2_col].astype(str)).tolist()
        else:
            raise ValueError("Provide either `epistasis_id_col` or both `mut1_col` and `mut2_col`.")

        keys: List[Optional[str]] = []
        parse_err: Dict[int, str] = {}
        by_gene: Dict[str, List[str]] = {}
        for i, eid in enumerate(ids):
            try:
                key = canonical_construct_id(eid)
            except Exception as exc:  # noqa: BLE001
                keys.append(None)
                parse_err[i] = f"unparseable construct {eid!r}: {exc}"
                continue
            keys.append(key)
            gene = key.split(":", 1)[0]
            if key not in by_gene.setdefault(gene, []):
                by_gene[gene].append(key)

        cp_path = Path(checkpoint_path) if checkpoint_path else None
        prior = self._read_checkpoint(cp_path, "construct_id") if resume else pd.DataFrame()
        sing_path = Path(singles_checkpoint_path) if singles_checkpoint_path else None
        ps = self._read_checkpoint(sing_path, "mut_id") if (resume and sing_path) else pd.DataFrame()
        prior_singles = set(ps["mut_id"]) if not ps.empty else set()

        genes = sorted(by_gene)
        iterator = genes
        if progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(genes, desc=f"classify ({self.splicing_engine})")
            except ImportError:
                pass
        results = []
        for gene in iterator:
            cids = by_gene[gene]
            gprior = prior[prior.construct_id.isin(cids)] if not prior.empty else pd.DataFrame()
            try:
                res = self._scan(cids, progress=False, checkpoint_path=cp_path,
                                 singles_checkpoint_path=sing_path, resume=resume,
                                 prior=gprior, prior_singles=prior_singles)
            except Exception as exc:  # noqa: BLE001 — whole-gene failure
                res = pd.DataFrame([{"construct_id": c, "engine": self.splicing_engine,
                                     "error": f"{type(exc).__name__}: {exc}"} for c in cids])
            results.append(res)

        scan_out = (pd.concat(results, ignore_index=True) if results
                    else pd.DataFrame(columns=self.SCAN_FIELDS))
        scan_out = scan_out.drop_duplicates(subset="construct_id", keep="last").set_index("construct_id")
        cols = [c for c in self.SCAN_FIELDS if c != "construct_id"]
        scan_out = scan_out.reindex(columns=cols)

        looked_up = scan_out.reindex([k if k is not None else "\x00missing" for k in keys])
        looked_up.insert(0, "construct_id", keys)
        for i, msg in parse_err.items():
            looked_up.iloc[i, looked_up.columns.get_loc("error")] = msg
        looked_up["engine"] = looked_up["engine"].fillna(self.splicing_engine)

        out = df.copy()
        for col in looked_up.columns:      # positional assignment: duplicates-safe
            out[col] = looked_up[col].to_numpy()
        return out

    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return (
            f"OncospliceEngine(engine={self.splicing_engine!r}, "
            f"organism={self.organism!r}, "
            f"delta_threshold={self.delta_threshold}, "
            f"residual_threshold={self.residual_threshold})"
        )
