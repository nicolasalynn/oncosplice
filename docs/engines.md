# Splicing engines

All four production engines speak a uniform `SplicingPredictor` interface
(input: padded one-hot sequence; output: `SplicingPrediction(acceptor, donor)`
NumPy arrays). Pick one at install time and one at runtime.

| Name | Architecture | Notes |
|---|---|---|
| `spliceai_pytorch` *(alias `spliceai`)* | Original SpliceAI weights (Jaganathan et al. 2019), plain-ReLU PyTorch backbone | Numerically identical to Keras SpliceAI (verified per-base, see [parity tests](https://github.com/nicolasalynn/oncosplice/blob/main/tests/test_spliceai_equivalence.py)). ~2.5× faster, no TF dependency. |
| `openspliceai` *(default)* | OpenSpliceAI PyTorch port, MANE-trained 5-model ensemble | Independent retrain; fine numerics differ from Keras SpliceAI. |
| `pangolin` | 40-model multi-tissue PyTorch ensemble (Zeng & Li 2022) | Independent MIT re-implementation; weights auto-download. Score = max over tissues of P(splice); donor vs acceptor assigned by GT/GC vs AG motif. `metric="usage"` switches to the usage heads, `site_types="both"` copies the score to both tracks. |
| `spliceformer` | 40k-context transformer ensemble (Jónsson 2024) | Long-range context. Model vendored (MIT); no repo needed. Attention means it is not translation-equivariant, so predictions are never shared across constructs. |
| `spliceai_keras` | Original Illumina `.h5` weights | **Reference only** — prefer `spliceai_pytorch`. |
| `ensemble:a,b,c` / `average` | Mean probabilities across constituent engines | Cross-engine consensus. |

## Selecting at runtime

```python
from oncosplice import OncospliceEngine

eng = OncospliceEngine()                                       # openspliceai
eng = OncospliceEngine(splicing_engine="spliceai")             # Illumina SpliceAI (PyTorch)
eng = OncospliceEngine(splicing_engine="ensemble:spliceai_pytorch,openspliceai")
```

## Engine-only path

If you don't need the classifier or `geney`/`seqmat`:

```python
from oncosplice.engines import get_predictor, list_available_engines

print(list_available_engines())
p = get_predictor("spliceai_pytorch")
pred = p.predict(padded_sequence)
```

`pred.acceptor` and `pred.donor` are NumPy arrays of length `len(sequence) − 2·context`.

## Weight downloads

```bash
oncosplice-download-weights download spliceai_pytorch
oncosplice-download-weights download all
```

Weights are resolved lazily on first `predict()` call; the CLI is for
pre-caching in air-gapped or CI scenarios. The cache lives at
`~/.oncosplice/weights/` by default (override with `ONCOSPLICE_WEIGHTS_DIR`;
pin a Hub revision with `ONCOSPLICE_HF_REVISION`; disable auto-download with
`ONCOSPLICE_AUTO_DOWNLOAD=0`).

## Tiling, batching, devices

Every engine runs SpliceAI-style tiles (5 kb of output with real flanking
context on each side), stacked across all sequences in a call and run in
memory-bounded chunks (`max_tiles`). For the convolutional engines this is
exact because their receptive field is exactly ±context. Device selection is
CUDA, then Apple MPS, then CPU; pass `device=` to override. `n_ensemble=k`
uses only the first k checkpoints, which is useful for quick screens.
