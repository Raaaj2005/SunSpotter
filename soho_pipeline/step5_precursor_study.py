"""
STEP 5: Precursor study (research analysis, not a forecasting tool)

RESEARCH QUESTION
  Do measurable changes in a sunspot region BEFORE an eruption carry information about a
  coronal mass ejection (CME) or a flare, beyond the standard descriptors we already use
  (area, complexity, flux, growth rate, PIL gradient)?

PRE-SPECIFIED DESIGN (see PRECURSOR_STUDY.md)
  Targets      : flare within 24 h (GOES, C1+), CME within 24 h (LASCO CDAW catalogue)
  Precursors   : dynamic quantities computed ONLY from past observations of the same region
                 (flux change, PIL change, complexity change, area trend). No future data is used.
  Analyses     :
    A. Univariate screening: ROC AUC with a region-level bootstrap CI, Mann-Whitney U,
       Holm correction across candidates.
    B. Incremental value: baseline model (standard descriptors) vs baseline + precursors,
       logistic regression, repeated region-level cross-validation, paired differences.
    C. Null test: the full model's AUC compared with label-permuted models.
    D. Lead time: the same comparison when the target lies 1 or 2 days AHEAD.

OUTPUTS (folder results/)
  univariate_<target>.csv, incremental_folds_<target>.csv, lead_time_<target>.csv,
  study_summary.json, manuscript_draft.md

Run from the project root:   python soho_pipeline/step5_precursor_study.py
"""
import json
import re

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import *

CAT_DIR = RAW / "lasco_catalog"
RESULTS = BASE / "results"
RNG = np.random.default_rng(42)

N_BOOT = 1000             # region-level bootstrap resamples for AUC confidence intervals
N_PERM = 200              # label permutations for the null test
N_REPEATS = 10            # repeated region-level cross-validation
K_FOLDS = 5
MIN_EVENTS = 10           # below this many events a target is reported but not tested
PA_TOLERANCE_DEG = 10.0   # CME position-angle tolerance when linking to a region
LIMB_R_MIN = 0.4          # only non-halo CMEs from regions this far from disk centre are linked

# Standard descriptors already used by the v2 model (the baseline).
BASELINE = ["sunspot_area_msh", "magnetic_complexity", "total_magnetic_flux",
            "growth_rate_24h_pct", "pil_gradient"]
# New candidate precursors: dynamic, computed from past observations only.
PRECURSORS = ["dflux_1d", "dflux_2d", "dpil_1d", "dcomplex_1d", "area_trend_3d"]
EXTRA_CANDIDATES = ["field_strength"]
PRECURSOR_SOURCE_COLS = PRECURSORS + EXTRA_CANDIDATES + ["age_obs"]


# ----------------------------------------------------------------------------- CME catalogue
def parse_lasco(folder):
    """Parse SOHO/LASCO CDAW text files (univYYYY_MM.txt). Check the first rows printed at run time."""
    rows = []
    for path in sorted(folder.glob("univ*.txt")):
        for line in path.read_text(errors="ignore").splitlines():
            p = line.split()
            if len(p) < 5 or not re.match(r"\d{4}/\d{2}/\d{2}", p[0]):
                continue
            try:
                t = pd.to_datetime(p[0] + " " + p[1], format="%Y/%m/%d %H:%M:%S", utc=True)
                halo = p[2].lower().startswith("halo")
                pa = np.nan if halo else float(re.sub(r"[^\d.]", "", p[2]))
                width = float(re.sub(r"[^\d.]", "", p[3]))
                speed = float(re.sub(r"[^\d.]", "", p[4]))
            except Exception:
                continue
            rows.append({"time": t, "halo": halo or width >= 270, "pa": pa, "width": width, "speed": speed})
    return pd.DataFrame(rows)


def angdiff(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def label_cme(tr, cme, use_halo=True, col="cme_within_24h"):
    """1 if a CME starts within FORECAST_HOURS after the observation and is linked to the region.
    use_halo=True : halo CMEs are linked to the largest region on the disk (primary label, leaky)
    use_halo=False: halo CMEs are ignored; only position-angle-linked CMEs count (sensitivity label)"""
    tr = tr.copy()
    tr[col] = 0
    if cme.empty:
        return tr
    largest = tr.groupby("obs_time")["area_msh"].transform("max") == tr["area_msh"]
    for i, row in tr.iterrows():
        t0 = row["obs_time"]
        win = cme[(cme["time"] > t0) & (cme["time"] <= t0 + pd.Timedelta(hours=FORECAST_HOURS))]
        hit = False
        for _, c in win.iterrows():
            if c["halo"]:
                if use_halo and largest[i]:
                    hit = True
            elif row["r_disk"] >= LIMB_R_MIN and angdiff(c["pa"], row["pa_deg"]) <= c["width"] / 2 + PA_TOLERANCE_DEG:
                hit = True
            if hit:
                break
        if hit:
            tr.at[i, col] = 1
    return tr


def label_flare_any(tr, flares):
    """Sensitivity label with NO region selection: 1 if ANY GOES flare (C1+) starts within
    FORECAST_HOURS after the observation. Removes the largest-region circularity."""
    tr = tr.copy()
    tr["flare_any_24h"] = 0
    if flares.empty:
        return tr
    onsets = np.sort(pd.to_datetime(flares["onset"], utc=True).values)
    t = pd.to_datetime(tr["obs_time"], utc=True).values
    idx = np.searchsorted(onsets, t, side="right")      # first flare strictly after the observation
    ok = idx < len(onsets)
    nxt = onsets[np.minimum(idx, len(onsets) - 1)]
    hit = ok & (nxt <= t + np.timedelta64(FORECAST_HOURS, "h"))
    tr["flare_any_24h"] = hit.astype(int)
    return tr


# ----------------------------------------------------------------------------- precursors
def build_track_features(tr):
    """Precursors use ONLY earlier observations of the same region. A lag is valid only when the
    previous observation is close to the expected gap (k days, allowing 12 h of slack)."""
    tr = tr.sort_values(["track_id", "obs_time"]).reset_index(drop=True)
    tr["flux"] = tr["flux_mx"] / 1e21
    g = tr.groupby("track_id")
    for k in (1, 2, 3):
        tr[f"t{k}"] = g["obs_time"].shift(k)
        gap = (tr["obs_time"] - tr[f"t{k}"]).dt.total_seconds() / 86400
        ok = (gap > 0) & (gap <= k + 0.5)
        for base in ("flux", "area_msh", "pil_gradient", "complexity"):
            tr[f"{base}{k}"] = g[base].shift(k).where(ok)
    f, a = tr["flux"], tr["area_msh"]
    tr["dflux_1d"] = (f - tr["flux1"]) / tr["flux1"]
    tr["dflux_2d"] = (f - tr["flux2"]) / tr["flux2"]
    tr["dpil_1d"] = tr["pil_gradient"] - tr["pil_gradient1"]
    tr["dcomplex_1d"] = tr["complexity"] - tr["complexity1"]
    tr["area_trend_3d"] = (a - tr["area_msh3"]) / tr["area_msh3"]
    tr["field_strength"] = f / a
    tr["age_obs"] = g.cumcount() + 1
    return tr.replace([np.inf, -np.inf], np.nan)


def add_future_label(an, y, h):
    """Label at row t = event status of the SAME region h days later (forecast horizon h)."""
    g = an.groupby("track_id")
    gap = (g["day"].shift(-h) - an["day"]).dt.days
    an[f"{y}_h{h}"] = g[y].shift(-h).where(gap == h)


# ----------------------------------------------------------------------------- data
def load_analysis_table():
    tracks = pd.read_csv(TRACK_CSV)
    tracks["obs_time"] = pd.to_datetime(tracks["obs_time"], utc=True)
    tracks["track_id"] = tracks["track_id"].astype(int)
    tracks = tracks.sort_values(["obs_time", "track_id"]).reset_index(drop=True)

    cme = parse_lasco(CAT_DIR) if CAT_DIR.exists() else pd.DataFrame()
    cme_available = not cme.empty
    if cme_available:
        print(f"LASCO CME catalogue: {len(cme)} events parsed. First rows (check these look right):")
        print(cme.head(3).to_string())
    else:
        print(f"WARNING: no LASCO CME files in {CAT_DIR}. The CME analysis will be skipped.")

    tracks = label_cme(tracks, cme, use_halo=True, col="cme_within_24h")
    tracks = label_cme(tracks, cme, use_halo=False, col="cme_nonhalo_24h")
    flares = pd.read_csv(FLARE_CSV) if FLARE_CSV.exists() else pd.DataFrame(columns=["onset"])
    tracks = label_flare_any(tracks, flares)
    tracks = build_track_features(tracks)
    tracks["date"] = tracks["obs_time"].dt.strftime("%Y-%m-%d")
    tracks = tracks.drop_duplicates(["track_id", "date"])

    ds = pd.read_csv(DATASET_CSV)
    ds["track_id"] = ds["active_region_id"].str[2:].astype(int)
    ds["date"] = ds["date"].astype(str)
    keep = ["track_id", "date", "cme_within_24h", "cme_nonhalo_24h", "flare_any_24h"] + PRECURSOR_SOURCE_COLS
    an = ds.merge(tracks[keep], on=["track_id", "date"], how="left")
    an["day"] = pd.to_datetime(an["date"])
    an = an.sort_values(["track_id", "day"]).reset_index(drop=True)
    print(f"Table after merge: {len(an)} rows, {an[PRECURSOR_SOURCE_COLS].notna().all(axis=1).sum()} "
          "with all precursors available")
    for y in ("will_flare", "flare_any_24h", "cme_within_24h", "cme_nonhalo_24h"):
        an[y] = an[y].astype(float)
        for h in (1, 2):
            add_future_label(an, y, h)
    return an, cme_available


# ----------------------------------------------------------------------------- statistics
def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def cluster_bootstrap_auc(d, c, y):
    """Resample whole regions, not rows, because rows from one region are not independent."""
    groups = [sub for _, sub in d.groupby("track_id")]
    vals = []
    for _ in range(N_BOOT):
        pick = RNG.integers(0, len(groups), len(groups))
        s = pd.concat([groups[k] for k in pick], ignore_index=True)
        if s[y].nunique() == 2:
            vals.append(roc_auc_score(s[y], s[c]))
    if not vals:
        return (np.nan, np.nan)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def univariate(d, y, feats):
    rows = []
    for c in feats:
        ev, qu = d.loc[d[y] == 1, c], d.loc[d[y] == 0, c]
        auc = roc_auc_score(d[y], d[c])
        lo, hi = cluster_bootstrap_auc(d, c, y)
        rows.append({"feature": c, "auc": round(auc, 3), "auc_ci_low": round(lo, 3),
                     "auc_ci_high": round(hi, 3), "median_event": round(ev.median(), 4),
                     "median_quiet": round(qu.median(), 4),
                     "p_value": mannwhitneyu(ev, qu, alternative="two-sided").pvalue})
    res = pd.DataFrame(rows)
    res["p_holm"] = np.nan
    ok = res["p_value"].notna()          # constant features give no test (p is undefined)
    if ok.any():
        res.loc[ok, "p_holm"] = holm(res.loc[ok, "p_value"].values)
    return res


def make_splits(d, repeats=N_REPEATS, k=K_FOLDS):
    """Region-level fold assignments. Shared by every model so that paired comparisons are valid."""
    out = []
    uniq = np.array(sorted(d["track_id"].unique()))
    for _ in range(repeats):
        perm = RNG.permutation(uniq)
        fmap = {g: i % k for i, g in enumerate(perm)}
        out.append(d["track_id"].map(fmap).values)
    return out


def cv_scores(d, feats, y, splits, k=K_FOLDS):
    out = []
    for rep, fold in enumerate(splits):
        for f in range(k):
            tr, te = d[fold != f], d[fold == f]
            if tr[y].nunique() < 2 or te[y].nunique() < 2:
                continue
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
            m.fit(tr[feats], tr[y])
            p = m.predict_proba(te[feats])[:, 1]
            out.append({"rep": rep, "fold": f, "auc": roc_auc_score(te[y], p),
                        "ap": average_precision_score(te[y], p), "brier": brier_score_loss(te[y], p)})
    return pd.DataFrame(out)


def incremental(d, y):
    splits = make_splits(d)
    full_feats = BASELINE + PRECURSORS
    base = cv_scores(d, BASELINE, y, splits)
    full = cv_scores(d, full_feats, y, splits)
    m = base.merge(full, on=["rep", "fold"], suffixes=("_base", "_full"))
    m["delta_auc"] = m["auc_full"] - m["auc_base"]
    summary = {
        "auc_baseline_mean": round(base["auc"].mean(), 3), "auc_baseline_sd": round(base["auc"].std(), 3),
        "auc_full_mean": round(full["auc"].mean(), 3), "auc_full_sd": round(full["auc"].std(), 3),
        "ap_baseline_mean": round(base["ap"].mean(), 3), "ap_full_mean": round(full["ap"].mean(), 3),
        "brier_baseline_mean": round(base["brier"].mean(), 4), "brier_full_mean": round(full["brier"].mean(), 4),
        "delta_auc_mean": round(m["delta_auc"].mean(), 3),
        "delta_auc_ci95": [round(float(v), 3) for v in np.percentile(m["delta_auc"], [2.5, 97.5])],
    }
    try:
        summary["wilcoxon_p"] = float(wilcoxon(m["delta_auc"]).pvalue)
    except ValueError:
        summary["wilcoxon_p"] = None
    return m, summary


def permutation_test(d, y, n=N_PERM):
    feats = BASELINE + PRECURSORS
    splits = make_splits(d, repeats=1)
    observed = cv_scores(d, feats, y, splits)["auc"].mean()
    labels = d[y].values.copy()
    null = []
    for _ in range(n):
        d2 = d.copy()
        d2[y] = RNG.permutation(labels)
        null.append(cv_scores(d2, feats, y, splits)["auc"].mean())
    null = np.array(null)
    p = (np.sum(null >= observed) + 1) / (n + 1)
    return {"observed_auc": round(observed, 3), "null_mean_auc": round(null.mean(), 3),
            "null_95pct": [round(float(v), 3) for v in np.percentile(null, [2.5, 97.5])], "p_value": round(float(p), 4)}


def lead_analysis(an, y, name):
    rows = []
    for h in (0, 1, 2):
        col = y if h == 0 else f"{y}_h{h}"
        d = an.dropna(subset=BASELINE + PRECURSORS + [col]).reset_index(drop=True)
        d[col] = d[col].astype(int)
        if d[col].sum() < MIN_EVENTS or (len(d) - d[col].sum()) < MIN_EVENTS:
            continue
        splits = make_splits(d)
        base = cv_scores(d, BASELINE, col, splits)
        full = cv_scores(d, BASELINE + PRECURSORS, col, splits)
        rows.append({"target": name, "horizon_days": h, "rows": len(d), "events": int(d[col].sum()),
                     "auc_baseline": round(base["auc"].mean(), 3), "auc_full": round(full["auc"].mean(), 3),
                     "delta_auc": round(full["auc"].mean() - base["auc"].mean(), 3)})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"lead_time_{name}.csv", index=False)
    return df


def run_target(an, name, y):
    print(f"[{name}] table {len(an)} rows | target available {an[y].notna().sum()} | "
          f"precursors available {an.dropna(subset=PRECURSORS).shape[0]}")
    d = an.dropna(subset=BASELINE + PRECURSORS + [y]).reset_index(drop=True)
    print(f"[{name}] complete rows used: {len(d)}")
    d[y] = d[y].astype(int)
    n_ev = int(d[y].sum())
    info = {"rows": len(d), "regions": int(d["track_id"].nunique()), "events": n_ev,
            "event_rate": round(n_ev / max(len(d), 1), 4)}
    if n_ev < MIN_EVENTS or (len(d) - n_ev) < MIN_EVENTS:
        info["status"] = "skipped: fewer than %d events or non-events" % MIN_EVENTS
        print(f"[{name}] {info['status']}")
        return info
    uni = univariate(d, y, BASELINE + PRECURSORS + EXTRA_CANDIDATES)
    leak = name == "cme" and uni.loc[uni["feature"] == "sunspot_area_msh", "auc"].iloc[0] > 0.9
    if leak:
        print("WARNING: area alone predicts CME labels almost perfectly (AUC > 0.9). The halo rule "
              "(largest region on the disk) may be leaking the label. Report the non-halo-only result "
              "as a sensitivity analysis before drawing any conclusion.")
    uni.to_csv(RESULTS / f"univariate_{name}.csv", index=False)
    folds, inc = incremental(d, y)
    folds.to_csv(RESULTS / f"incremental_folds_{name}.csv", index=False)
    perm = permutation_test(d, y)
    lead = lead_analysis(an, y, name)
    info.update({"status": "tested", "incremental": inc, "permutation": perm,
                 "lead_time": lead.to_dict("records"), "leakage_warning": bool(leak)})
    print(f"[{name}] {info['rows']} rows, {n_ev} events | AUC baseline {inc['auc_baseline_mean']} "
          f"-> with precursors {inc['auc_full_mean']} (delta {inc['delta_auc_mean']}, "
          f"CI {inc['delta_auc_ci95']}) | permutation p = {perm['p_value']}")
    return info


# ----------------------------------------------------------------------------- manuscript
def write_manuscript(summary, an):
    lines = ["# Precursors of solar eruptions in sunspot-region observations: draft results", ""]
    lines += ["## Data", "",
              f"The analysis uses {an['track_id'].nunique()} tracked sunspot regions observed on "
              f"{an['date'].nunique()} days between {an['date'].min()} and {an['date'].max()}. "
              "Images are SOHO/MDI continuum and line-of-sight magnetograms; flares come from the GOES "
              "X-ray record; CMEs come from the SOHO/LASCO CDAW catalogue. Each row is one region on one day.", ""]
    lines += ["## Methods", "",
              "Each region's standard descriptors (area, complexity, flux, 24 h growth rate, PIL gradient) define "
              "a baseline model. Candidate precursors are changes computed from earlier observations of the same "
              "region only: 1-day and 2-day flux change, 1-day PIL-gradient change, 1-day complexity change and "
              "3-day area trend. Targets are an eruption within 24 h. Models are logistic regressions on "
              "standardised features, evaluated with region-level repeated cross-validation. Significance is assessed "
              "with paired fold differences, a label-permutation null and region-level bootstrap intervals. "
              "Univariate p-values are Holm-corrected.", ""]
    lines += ["## Results", ""]
    for name, info in summary["targets"].items():
        lines.append(f"### {name.upper()} target")
        if info.get("status") != "tested":
            lines.append(f"Not tested: {info.get('status')} ({info['events']} events in {info['rows']} rows).")
            lines.append("")
            continue
        inc, perm = info["incremental"], info["permutation"]
        lines.append(f"{info['rows']} observations, {info['regions']} regions, {info['events']} events "
                     f"(event rate {info['event_rate']:.1%}).")
        lines.append(f"Baseline AUC {inc['auc_baseline_mean']} (SD {inc['auc_baseline_sd']}); with precursors "
                     f"AUC {inc['auc_full_mean']} (SD {inc['auc_full_sd']}). Mean improvement "
                     f"{inc['delta_auc_mean']}, 95% interval {inc['delta_auc_ci95']}, Wilcoxon p = {inc['wilcoxon_p']}.")
        lines.append(f"Permutation test: observed AUC {perm['observed_auc']} against a null mean of "
                     f"{perm['null_mean_auc']} (p = {perm['p_value']}).")
        if info.get("leakage_warning"):
            lines.append("")
            lines.append("**Caution:** area alone almost perfectly predicts these labels. This points to the halo "
                         "linking rule, not to physics. The result must be checked with a non-halo-only "
                         "sensitivity analysis before it is reported as a finding.")
        lines.append("")
        lines.append("Lead time (AUC of the full model vs baseline when the target lies h days ahead):")
        lines.append("")
        lines.append("| Horizon (days) | Events | Baseline AUC | Full AUC | Delta |")
        lines.append("|---|---|---|---|---|")
        for r in info["lead_time"]:
            lines.append(f"| {r['horizon_days']} | {r['events']} | {r['auc_baseline']} | {r['auc_full']} | {r['delta_auc']} |")
        lines.append("")
    lines += ["## Limitations", "",
              "- Daily observations give a lead-time resolution of about one day.",
              "- GOES does not record flare locations, so flares are linked to regions by a rule.",
              "- Halo CMEs are linked to the largest region on the disk, which is a rule rather than a measurement.",
              "- The CME catalogue is a human-curated list with its own time and position uncertainties.",
              "- Results from a short window reflect one phase of the solar cycle and should not be generalised.", ""]
    (RESULTS / "manuscript_draft.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    an, cme_available = load_analysis_table()
    print(f"Analysis table: {len(an)} rows, {an['track_id'].nunique()} regions")
    targets = {"flare": "will_flare", "flare_any": "flare_any_24h"}
    if cme_available:
        targets["cme"] = "cme_within_24h"
        targets["cme_nonhalo"] = "cme_nonhalo_24h"
    summary = {"targets": {}}
    for name, y in targets.items():
        summary["targets"][name] = run_target(an, name, y)
    (RESULTS / "study_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    write_manuscript(summary, an)
    print(f"\nResults written to {RESULTS}  (see manuscript_draft.md)")


if __name__ == "__main__":
    main()
