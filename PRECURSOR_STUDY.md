# Precursor study: protocol

## 1. Research question
Do measurable changes in a sunspot region before an eruption carry information about a CME
(or a flare) beyond the standard descriptors already in the model: area, magnetic complexity,
total flux, 24 h growth rate and PIL gradient?

## 2. Scope and what this study is not
- This is an analysis of precursors, not a forecasting system. Success means a clear, tested
  answer, positive or negative.
- We do not reproduce the Halosight paper (Bhagat et al., 2026). Its reported results do not
  show skill: accuracy equals the non-CME share, AUC is 0.478 (below chance), and no CME is
  ever predicted. We use its good practice (time-window labelling, uncertainty, reporting)
  and not its architecture.

## 3. Definitions
- **Event (flare_any target):** any GOES flare (C1+) starts within 24 h, with no region selection (sensitivity label).
- **Event (cme_nonhalo target):** a CME within 24 h linked only by position angle; halo CMEs are ignored (sensitivity label).
- **Event (CME target):** a CME starts within 24 h after the observation and is linked to the
  region (LASCO CDAW catalogue; halo CMEs linked to the largest region on the disk).
- **Event (flare target):** a GOES flare of C1 or bigger starts within 24 h (rule-linked to a region).
- **Precursor:** a change computed only from earlier observations of the same region:
  - dflux_1d: flux change from the previous day
  - dflux_2d: flux change over two days
  - dpil_1d: PIL-gradient change from the previous day
  - dcomplex_1d: complexity change from the previous day
  - area_trend_3d: area change over three days
- **Lag validity:** a lagged value is used only if the previous observation is at the expected
  gap (plus 12 h slack). Otherwise the value is missing.

## 4. Hypotheses (fixed before analysis)
- H1: dflux_1d is positively associated with an event within 24 h.
- H2: precursors improve prediction of events beyond the baseline descriptors.
- H3: any precursor effect weakens for targets 1 and 2 days ahead (physical timescale check).

## 5. Pre-specified analyses and decision rules
| Analysis | Method | A precursor is supported only if |
|---|---|---|
| A. Univariate | ROC AUC with region-cluster bootstrap CI; Mann-Whitney U; Holm correction | Holm p < 0.05 and CI excludes 0.5 |
| B. Incremental value | Logistic regression, baseline vs baseline + precursors, 10 x 5-fold region-level CV, paired differences | Mean delta-AUC CI excludes 0 |
| C. Null test | Label permutation (200 runs) | Full model beats the permutation null |
| D. Lead time | Same comparison for targets 0, 1, 2 days ahead | Effect present at 0 days and weaker ahead |

Interpretation rules:
- The permutation test (C) only shows that the model beats chance. It does NOT show that
  precursors add anything. That question is answered by B.
- If A and B disagree, report both and do not claim a precursor.
- A result is reported as "no evidence" when the CI includes zero, even if the point estimate
  is positive. Do not describe a non-significant difference as a trend.

## 6. Data quality checks (must be reported)
- The fraction of days with a usable image pair and the fraction of days with zero regions.
- The number of events per target. Fewer than about 50 events makes the CI too wide for claims.
- The CME leakage check. If area alone predicts CME labels with AUC above 0.9, the labels are
  probably determined by the halo rule. Run a non-halo-only sensitivity analysis before
  reporting any CME result.
- The first rows of the LASCO catalogue are printed at run time. Confirm they match the CDAW
  file before trusting the parser.

## 7. Known limitations (state in the paper)
- Daily cadence: lead time resolution is about one day.
- Flares and halo CMEs are linked to regions by rule; GOES and LASCO do not record source regions.
- One observation per day: the timing of changes within the day is not resolved.
- Sample size and solar cycle phase limit generalisation.

## 8. Reproducibility
- Random seed 42 for all resampling. Fold assignments are shared across models.
- All outputs are written to results/. The manuscript draft is generated from them.
