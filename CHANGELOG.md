# Changelog

## 3.3.0 — unreleased

This release fixes several silent-failure bugs. **Numbers change for some
inputs; re-run cohorts produced with 3.2.x** (see "What changes in your
results" below).

### Fixed (correctness — important)
- **REF-mismatch variants were silently dropped.** `_apply_mut_safely` passed a
  keyword `seqmat` doesn't accept, so a variant whose REF didn't match the
  genome was skipped and the construct scored as wild type. Now raises
  `RefMismatchError` by default (`on_ref_mismatch="warn"|"ignore"` to relax);
  in `scan`/`classify_dataframe` it becomes the row's `error`. Variants
  outside the prediction window also raise instead of vanishing.
- **Missing genome scored as all-N.** A FASTA failure produced an all-N
  sequence that scored as "no splicing anywhere". Now raises
  `GenomeUnavailableError` when more than half the window is N.
- **Pangolin donor/acceptor were really P(splice)/usage.** Channels
  `[1,4,7,10]` / `[2,5,8,11]` are the splice-probability and usage heads, not
  acceptor/donor. The adapter now takes the max over tissues of P(splice)
  from the splice-head checkpoints and assigns donor vs acceptor by motif
  (GT/GC vs AG). `metric="usage"` and `site_types="both"` are available.
- **`classify_dataframe`** crashed on duplicate IDs, returned NaN for IDs
  whose case or order differed from the canonical form, dropped finished rows
  on resume, and mis-assigned rows with a non-default index. Results are now
  matched by canonical ID and assigned by position; unparseable IDs get an
  `error`.
- **Protein scores ignored the coding change.** `SpliceSimulator` was never
  given the mutations, so isoforms carried the reference coding sequence.
  Now passed through (with a warning on older `geney` that lacks the kwarg).
- `analyze_pair` `score_residual` is now exactly `event − (s1 + s2)`.

### Performance
- Prediction windows are local to each variant instead of spanning the whole
  gene (3.2.2 regression, 10–100× wasted compute on long genes).
- Exact sharing for translation-equivariant engines: one reference
  prediction per gene, single-variant predictions reused across pairs, and
  far-apart pairs skip the joint prediction (`interaction_possible=False`).
- Shared batched tiler for all engines, vectorised one-hot encoding,
  input-keyed model caches (no more global singletons ignoring `device`),
  vectorised `classify_pair` / `classify_missplicing`.

### Added
- `expected_logit`, `residual_logit` per site and `max_abs_residual_logit`
  per construct: the additive null on the log-odds scale, which can't saturate.
- `rescue_drop` threshold for the rescue rule (default `HIGH_BAND`, as before).
- `canonical_construct_id`, `RefMismatchError`, `GenomeUnavailableError`
  exported; `construct_id` column in `classify_dataframe` output.
- Weight downloads: `ONCOSPLICE_HF_REVISION` / manifest `revision` pinning,
  completeness check on cached weights; `oncosplice-download-weights <model>`
  short form.
- CI on Python 3.10–3.13 with ruff, coverage and a strict docs build; the
  release workflow runs the tests and checks the tag matches the version.

### Changed
- **The `"spliceai"` / `"sai"` alias now means `spliceai_pytorch`** (Illumina
  SpliceAI weights). It used to resolve to OpenSpliceAI. The default engine
  is still `openspliceai`.
- Legacy classifier keywords (`total_effect_threshold`, ...) warn with
  `DeprecationWarning`; unknown keywords raise `TypeError`.
- Removed the unused `_classify_site` / `_classify_site_multi` helpers.

### What changes in your results
- Any construct with a REF mismatch: previously scored as wild type, now an error row.
- Anything run with `pangolin`: donor/acceptor tracks and therefore classes change.
- `classify_dataframe` rows that were NaN, duplicated or dropped on resume now have values.
- Protein-level (Oncosplice) scores now include the coding change.
- SpliceAI-family results for valid inputs are otherwise unchanged (tiling is exact).

## 3.2.2 — 2026-06-07

### Fixed (correctness — important)
- **Batched `scan()` / `classify_dataframe` zeroed out mutations far from the gene-wide batch midpoint.** The whole batch shared one `center` and predicted only ±2500 bp of biological window around it, so any construct whose mutations fell outside that window silently produced a **zero delta** (looked non-epistatic). On real gene-spanning cohorts this zeroed the majority of pairs. The biological window now expands to cover every construct's mutations (each mutation keeps the same ±margin `analyze_single` guarantees), and the reference + all mutant contexts share one aligned window. Batched results now match the per-pair `analyze_pair` path. The same latent bug in `analyze_pair`/`analyze_multi` for widely-separated variants is fixed too.
- Near-center results are unchanged (bit-identical); only previously-zeroed distant mutations change (now correct).

## 3.2.1 — 2026-06-06

### Fixed (correctness)
- **Fingerprint mechanism tags** (`splicing_outcome_fingerprint` / `splicing_outcome_hash`) referenced pre-rewrite class names (`n_syn`/`n_compound`/`n_ant`) that no longer exist, so only `rescue` ever appeared. Now mapped to the 4-class keys (`dsyn`/`csyn`/`res`/`cres`). **Note:** fingerprint strings and their hashes change accordingly.
- `max_synergy_residual` in pair summaries was always `0.0` (the key was never emitted) — now populated as `max(deletion_synergy, cryptic_synergy)`.
- `classify_dataframe` crashed merging on `construct_id` when `scan()` early-returned a column-less empty frame — now surfaces per-construct error rows instead.

### Engine robustness
- Spliceformer default checkpoint glob pinned to the base `transformer_encoder_45k_171022_*` ensemble so task-finetuned checkpoints can't be silently averaged in; non-strict checkpoint loads now warn loudly on prediction-head key mismatches.
- SpliceAI-PyTorch / OpenSpliceAI warn when the loaded ensemble isn't the canonical 5 models.

### Packaging
- Added the missing `py.typed` marker (PEP 561) so downstream type-checkers honor the inline types.

_Splice predictions and `pair_classification` labels are unchanged from 3.2.0 for the SpliceAI-family and Pangolin engines._

## 3.2.0 — 2026-05-15

### Classifier redesign

- **3-bucket classification** anchored on direct (d1, d2, de) comparisons rather than the additive residual: `rescue` · `synergistic` · `compounding`. Dropped the `antagonistic` bucket — most of its calls were saturation artifacts.
- Five sub-rules under `synergistic`: super-additive, emergent-at-edge (ref pegged near 0 or 1 — logit-scale meaningful), flip-direction (joint produces opposite effect of singles), with explicit guards against "joint matches the opposing single" dominance cases.
- `rescue` requires substantial worst single, joint near WT, real reduction, and same side of WT (with tiny-overshoot tolerance).
- `compounding` requires **both** singles to contribute substantially (min |d| ≥ 0.20) — small-residual events driven by a single dominant mutation no longer get a compounding label.

### Output

- `scan()` now optionally writes a **per-single missplicing CSV** alongside the per-pair CSV. One row per unique mutation with `max_abs_delta`, `max_delta_position`, `max_delta_site_type`, `max_delta_annotated`, missplicing flag, and counts at multiple Δ thresholds.

### Performance

- `_assemble_site_table` and `compute_site_residuals_multi` vectorized — **~23× speedup** on real gene scans. Replaces `iterrows` + per-row `pd.Series` construction with numpy boolean masks and `pd.DataFrame.melt`.
- Bulk classification of an 800K-pair TCGA dataset now finishes in ~22 hours on an L40S; previously ~8 days.

### Correctness fixes

- `_assemble_site_table` uses **union** of positions across contexts (not intersection). Previously, a deletion-induced gap in mut1's index would drop the canonical splice site from the table entirely. Now missing positions get prob=0.0 in that context — the canonical site stays visible and gets classified correctly (e.g. CREBBP A 3,758,048 compounding loss).
- `_select_transcript` overridden to walk all transcripts by their (start, end) bounds, recovering ~10% of genes whose primary isoform doesn't contain the variant position but other isoforms do (ABL1, ABL2, ABCA1, etc.).
- Classifier preserves KRAS-style canonical rescue when the joint is at WT within float-tolerance (tiny overshoots past WT no longer disqualify rescue).

### API

- `scan(constructs, ..., singles_checkpoint_path=...)` — optional per-single CSV path.
- `splicing_outcome_fingerprint()` + `splicing_outcome_hash()` for grouping events by gross splicing-impact pattern (logit-style discretization).

### Dependency simplification

- **`geney` is now optional.** The classification core (`analyze_pair`, `scan`, `classify_dataframe`) runs with only `numpy`, `pandas`, `matplotlib`, `biopython`, `seqmat`. The protein-library / Oncosplice protein-divergence path moves to the new `[protein]` extra (`pip install oncosplice[protein]`).
- `_apply_mutation_safe` inlined from geney (small helper that tolerates ref/alt mismatches on top of seqmat's `apply_mutations`).
- `select_transcript` is now a local implementation in `_geney_compat.py` — geney's own version had a bug that silently dropped ~10% of genes.

### Tooling

- GitHub Actions CI on Python 3.10 / 3.11 / 3.12.
- MIT LICENSE, CHANGELOG, two example notebooks (KRAS rescue, CREBBP synergistic).

## 3.1.0

- Switched production splicing engine from `spliceai_keras` to `spliceai_pytorch` (numerically identical, no TF dependency, ~2.5× faster).
- 5 engine adapters under one uniform interface: OpenSpliceAI, SpliceAI-PyTorch, Pangolin, Spliceformer, SpliceAI-Keras.

## 3.0.0

- First version with multi-engine support and the residual-based classifier.
