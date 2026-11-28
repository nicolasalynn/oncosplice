"""Internal compatibility shim for the optional ``geney`` dependency.

Most of oncosplice — single-/pair-/N-variant classification, ``scan()``,
``classify_dataframe()`` — runs without ``geney``. Only the protein-library
(alternative-isoform enumeration + Oncosplice protein-divergence score) path
requires geney. This module gates the geney-only symbols so the rest of the
package imports cleanly even when geney is absent.

What's still re-exported here:

- ``Mutation``, ``MutationalEvent``  — variant event objects (only used by
  ``Variant.to_event()`` / the legacy DataFrame conversion helpers).
- ``SpliceSimulator``, ``TranscriptLibrary``, ``Oncosplice`` — protein-library
  machinery, lazily-imported by ``OncospliceEngine._score_isoforms``.

``select_transcript`` is implemented locally (no geney dependency) because the
geney version has a bug in its fallback path that drops ~10% of genes whose
primary isoform doesn't contain the variant position.
"""
from __future__ import annotations

import warnings

import numpy as np


def _missing(name: str):
    """Return a placeholder that raises if accessed at runtime."""
    class _MissingGeney:
        def __init__(self, *a, **kw):
            raise ImportError(
                f"`{name}` requires the optional `geney` package. "
                "Install with `pip install oncosplice[protein]`."
            )
    _MissingGeney.__name__ = name
    return _MissingGeney


# ----- Variant event objects (geney.variants) ---------------------------------
try:
    from geney.variants import Mutation, MutationalEvent
except ImportError:
    Mutation = _missing("Mutation")
    MutationalEvent = _missing("MutationalEvent")

# ----- Oncosplice protein-divergence class ------------------------------------
try:
    from geney.oncosplice import Oncosplice
except ImportError:
    try:
        from geney.oncosplice.scoring import Oncosplice
    except ImportError:
        Oncosplice = _missing("Oncosplice")

# ----- TranscriptLibrary + SpliceSimulator ------------------------------------
try:
    from geney.splicing import SpliceSimulator, TranscriptLibrary
except ImportError:
    try:
        from geney.splice_graph import SpliceSimulator
        from geney.transcripts import TranscriptLibrary
    except ImportError:
        TranscriptLibrary = _missing("TranscriptLibrary")
        SpliceSimulator = _missing("SpliceSimulator")

# ----- splice-engine device setter -------------------------------------------
try:
    from geney.splicing.engines import set_splicing_device
except ImportError:
    try:
        from geney.engines import set_splicing_device
    except ImportError:
        def set_splicing_device(device):
            """No-op when geney isn't installed."""
            return None


# ─── select_transcript (LOCAL implementation, no geney needed) ───────────────
# geney's own implementation has a bug — its step-3 fallback iterates raw dict
# entries from ``gene.transcripts`` instead of materialised Transcript objects,
# so the bounds-containment check raises AttributeError on every alternative
# isoform and the function silently returns None. That drops major genes like
# ABL1/ABL2 (variant outside primary isoform's bounds but inside others).
# We override with a correct, self-contained implementation.

def select_transcript(gene, position, preferred_transcript_id=None):
    """Return the transcript of ``gene`` that best spans ``position(s)``.

    ``position`` is one genomic coordinate or an iterable of them. Candidates
    are tried in order — (1) ``preferred_transcript_id``, (2) the gene's
    ``primary_transcript`` (MANE Select / canonical in seqmat), (3) every other
    transcript — and the first one spanning the *most* positions wins. Pre-mRNA
    windows are used for splicing prediction, so intronic positions are valid:
    we only need a transcript whose bounds contain the variants.

    A requested ``preferred_transcript_id`` that is unknown, or that spans fewer
    positions than another candidate, triggers a warning instead of being
    replaced silently (as in ≤ 3.2.x).
    """
    positions = [int(position)] if isinstance(position, (int, np.integer)) else [int(p) for p in position]

    def _n_spanned(t) -> int:
        s = getattr(t, "transcript_start", None)
        e = getattr(t, "transcript_end", None)
        if s is None or e is None:
            return 0
        lo, hi = min(s, e), max(s, e)
        return sum(lo <= p <= hi for p in positions)

    candidates = []
    preferred = None
    if preferred_transcript_id:
        try:
            preferred = gene.transcript(preferred_transcript_id)
            candidates.append(preferred)
        except Exception as exc:  # noqa: BLE001 — unknown id
            warnings.warn(
                f"transcript {preferred_transcript_id!r} not found in "
                f"{getattr(gene, 'gene_name', 'gene')}: {exc}; falling back to the "
                f"primary transcript.", RuntimeWarning, stacklevel=3,
            )
    prim_id = getattr(gene, "primary_transcript", None)
    tids = ([prim_id] if prim_id else []) + [
        t for t in list(getattr(gene, "transcripts", {}) or {}) if t != prim_id
    ]
    for tid in tids:
        try:
            candidates.append(gene.transcript(tid))
        except Exception:  # noqa: BLE001 — skip transcripts seqmat cannot build
            continue

    best, best_n = None, 0
    for t in candidates:
        n = _n_spanned(t)
        if n > best_n:
            best, best_n = t, n
        if best_n == len(positions):
            break
    if best is None:
        return None
    if preferred is not None and best is not preferred:
        warnings.warn(
            f"transcript {preferred_transcript_id!r} does not span the variants; "
            f"using {getattr(best, 'transcript_id', '?')!r} instead.",
            RuntimeWarning, stacklevel=3,
        )
    return best


__all__ = [
    "Mutation", "MutationalEvent",
    "Oncosplice",
    "TranscriptLibrary", "SpliceSimulator",
    "set_splicing_device",
    "select_transcript",
]
