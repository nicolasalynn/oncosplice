"""
oncosplice — sequence-level splicing-epistasis pipeline.

Top-level layout:

- :class:`OncospliceEngine` — orchestrator. Requires ``seqmat`` (with its genome
  data configured); ``geney`` is only needed for the protein-library path.
- :mod:`oncosplice.engines` — standalone splice-site predictor adapters
  (``OpenSpliceAI``, ``SpliceAIPyTorch``, ``Pangolin``, ``Spliceformer``,
  ``EnsemblePredictor``). Importable without ``geney``. ``SpliceAIKeras`` is
  also available as the *reference implementation* for verification only —
  prefer ``SpliceAIPyTorch`` (identical output, ~2.5× faster, no TF dep).
- :mod:`oncosplice.scoring` — splicing / epistasis / Oncosplice scoring
  primitives. Pure-python; no model dependencies.
- :mod:`oncosplice.results` — typed dataclasses for results / protein library.
- :mod:`oncosplice.weights` — model-weight resolver + downloader CLI.

Quick start:

>>> from oncosplice import OncospliceEngine
>>> eng = OncospliceEngine(splicing_engine="openspliceai")
>>> pair = eng.analyze_pair("KRAS:12:25227343:G:T", "KRAS:12:25227344:A:T")
>>> print(pair.summary())

Predictor-only use (no geney / seqmat needed):

>>> from oncosplice.engines import get_predictor
>>> p = get_predictor("openspliceai")
>>> pred = p.predict(sequence)
"""
from __future__ import annotations

from .engine import GenomeUnavailableError, RefMismatchError, canonical_construct_id

# Engines + weights are dependency-light and safe to import eagerly.
from .engines import (
    EnsemblePredictor,
    OpenSpliceAI,
    Pangolin,
    SpliceAIKeras,
    SpliceAIPyTorch,
    Spliceformer,
    SplicingPrediction,
    SplicingPredictor,
    get_predictor,
    list_available_engines,
)
from .results import (
    DoubleVariantResult,
    MissplicingProfile,
    MultiVariantResult,
    ProteinLibrary,
    SingleVariantResult,
    SiteEpistasis,
)
from .scoring.fingerprint import splicing_outcome_fingerprint, splicing_outcome_hash
from .variants import Variant, VariantPair

try:
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as _version
    __version__ = _version("oncosplice")
except PackageNotFoundError:  # running from a source tree without an install
    __version__ = "0+unknown"

__all__ = [
    "OncospliceEngine",      # lazy attribute below
    "SingleVariantResult", "DoubleVariantResult", "MultiVariantResult",
    "SiteEpistasis", "MissplicingProfile", "ProteinLibrary",
    "splicing_outcome_fingerprint", "splicing_outcome_hash",
    "Variant", "VariantPair",
    "RefMismatchError", "GenomeUnavailableError", "canonical_construct_id",
    "SplicingPredictor", "SplicingPrediction",
    "OpenSpliceAI", "SpliceAIKeras", "SpliceAIPyTorch", "Pangolin", "Spliceformer",
    "EnsemblePredictor",
    "get_predictor", "list_available_engines",
]


def __getattr__(name):
    """Lazy-load OncospliceEngine so that the rest of the package (engines,
    weights, scoring) is importable without geney/seqmat installed.
    """
    if name == "OncospliceEngine":
        from .engine import OncospliceEngine
        # Cache on the module so subsequent ``from oncosplice import X`` resolves
        # (PEP 562 __getattr__ + ``from … import …`` interacts oddly in some
        # CPython 3.13 builds; binding here is a robust workaround).
        globals()["OncospliceEngine"] = OncospliceEngine
        return OncospliceEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
