# Classifier

The classifier lives in `oncosplice.scoring.epistasis` and works per splice
site. For each site it has four predicted probabilities and one flag:

| Column | Meaning |
|---|---|
| `ref` | wild-type probability |
| `mut1`, `mut2` | probability under each variant alone |
| `event` | probability under the joint construct |
| `annotated` | whether the site is in the transcript annotation |

Derived quantities:

```text
expected        = mut1 + mut2 - ref          # additive null, probability scale
residual        = event - expected
expected_logit  = sigmoid(logit(mut1) + logit(mut2) - logit(ref))
residual_logit  = event - expected_logit
```

## Prerequisite: the WT prediction must agree with the annotation

Annotated sites must have `ref ≥ HIGH`; unannotated sites must have
`ref ≤ LOW`. Sites where the engine disagrees with the annotation are
non-epistatic without looking at the variants. This is the noise filter.

## The four classes

| Class | Site | Rule | Mechanism residual |
|---|---|---|---|
| **rescue** | annotated | `min(mut) ≤ ref − rescue_drop` ∧ `|event − ref| ≤ NEAR_WT` ∧ `event − min(mut) ≥ RES` | `event − min(mut)` |
| **deletion_synergy** | annotated | `min(mut) ≥ HIGH` ∧ `ref − event ≥ RES` ∧ `expected − event ≥ RES` | `expected − event` |
| **cryptic_rescue** | unannotated | `max(mut) ≥ HIGH` ∧ `event ≤ LOW` ∧ `max(mut) − event ≥ RES` | `max(mut) − event` |
| **cryptic_synergy** | unannotated | `max(mut) ≤ LOW` ∧ `event ≥ HIGH` ∧ `event − expected ≥ RES` | `event − expected` |

Anything else is **non-epistatic**.

| Threshold | Default | Meaning |
|---|---|---|
| `HIGH_BAND` | 0.50 | site present |
| `LOW_BAND` | 0.05 | site absent |
| `RESIDUAL_THRESHOLD` | 0.10 | minimum residual |
| `NEAR_WT` | 0.20 | rescue tolerance around WT |
| `rescue_drop` | `HIGH_BAND` | how far a single must drop a site for rescue |

## Pair-level call

The pair takes the class of the site with the largest mechanism residual. Ties
break by `deletion_synergy > cryptic_synergy > rescue > cryptic_rescue`.

## Why the logit residual is reported too

Near saturation the probability-scale null leaves [0, 1]: with `ref = 0` and
`mut1 = mut2 = 0.9`, `expected = 1.8`, so a joint of 1.0 looks strongly
"sub-additive" even though nothing interesting happened. On the log-odds
scale, effects add without hitting a ceiling, so `residual_logit` stays
interpretable. The class rules are unchanged in 3.3.0; use
`max_abs_residual_logit` to rank or filter if saturation worries you.

## Programmatic access

```python
from oncosplice.scoring.epistasis import compute_site_residuals, classify_pair

res = compute_site_residuals(site_table)   # one row per site
label = classify_pair(res)
```

The legacy keyword names from 3.1 (`total_effect_threshold`,
`single_effect_threshold`, ...) emit a `DeprecationWarning` and are ignored;
unknown keywords raise `TypeError`. See the [API reference](api/scoring.md).
