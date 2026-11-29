# Bulk analysis

`classify_dataframe()` is the production path for TCGA-shaped epistasis tables.

```python
import pandas as pd
from oncosplice import OncospliceEngine

eng = OncospliceEngine(splicing_engine="spliceai_pytorch")

df = pd.read_csv("pairs.csv")  # column: epistasis_id "GENE:CHR:POS:REF:ALT|GENE:CHR:POS:REF:ALT"
out = eng.classify_dataframe(
    df,
    epistasis_id_col="epistasis_id",
    checkpoint_path="results.csv",
    singles_checkpoint_path="singles.csv",
)
```

## Output columns added

| Column | Meaning |
|---|---|
| `construct_id` | Canonical ID (variants sorted, alleles upper-cased) used to match rows |
| `pair_classification` | `rescue` / `cryptic_rescue` / `deletion_synergy` / `cryptic_synergy` / `non-epistatic` |
| `max_abs_residual` | Max \|event − expected\| over sites (probability scale) |
| `max_abs_residual_logit` | Same on the logit scale (robust to saturation) |
| `max_abs_event_delta` | Max \|event − ref\| over sites |
| `n_del_syn`, `n_cryp_syn`, `n_rescue`, `n_cryp_rescue` | Per-class site counts |
| `max_*_residual` | Largest mechanism residual per class |
| `interaction_possible` | `False` when the variants are further apart than the model's receptive field, so the joint is exactly additive and was not re-predicted |
| `intron_*`, `psi_*` | Intron-level summary around the variants |
| `transcript_id`, `engine` | Provenance |
| `error` | Error string, or empty on success |

Duplicate IDs, input order, allele case and a non-default index are all
handled: results are assigned back by position via the canonical ID, never by
a merge. Unparseable IDs get an `error` instead of crashing the run.

The optional per-single CSV adds one row per unique mutation with
`max_abs_delta`, `max_delta_position`, `max_delta_site_type`,
`max_delta_annotated`, the missplicing flag (at the engine's
`delta_threshold`), and counts at Δ 0.15 / 0.30.

## How the runner is fast

`classify_dataframe()` calls `scan()` once per gene:

1. **Local windows.** Each variant is predicted in a window of ±max(margin,
   context) around it, not across the whole gene, so cost scales with the
   number of variants, not gene length.
2. **Exact sharing.** For the convolutional engines (SpliceAI family,
   Pangolin) the output at a base depends only on the ±context bp around it.
   The reference is predicted once per gene and sliced; single-variant
   predictions are reused across every pair they appear in; pairs further
   apart than twice the context skip the joint prediction entirely because
   it equals the sum of the singles. Tests check this against naive
   per-construct prediction to the last bit. Spliceformer (attention) opts
   out and is predicted per construct.
3. **Batched inference.** All windows are tiled and stacked across
   constructs into one batch per forward call.
4. **Resumable checkpointing.** Re-running with the same `checkpoint_path`
   returns the finished rows and computes only the missing ones.

## Failure handling

A failure on one pair never aborts the run — the row gets an `error` string
and the runner continues. Common modes:

- **Out-of-gene variant** — the transcript spanning the most variants is
  chosen (with a warning if it isn't the preferred one); a variant outside the
  prediction window raises rather than being silently skipped.
- **Engine load failure** — typically a missing weight file. Run
  `oncosplice-download-weights <name>` first.
- **Reference-allele mismatch** — the variant's REF doesn't match the genome.
  The row's `error` names the expected base (`on_ref_mismatch="warn"` to
  score anyway).
- **Genome unavailable** — the FASTA couldn't be read and the sequence came
  back mostly N. Raised as `GenomeUnavailableError`.
- **Gene-level failures** affect only that gene's rows.
