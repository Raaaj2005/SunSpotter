"""
STEP 3: Find flares, link each flare to a sunspot, and build the forecast table.

  1. Detect solar flares in the raw GOES X-ray record (1-minute averages).
  2. Link each flare to the sunspot region that carried the most magnetic flux on the disk
     in the 24 h before the flare started (the most likely source region).
  3. Track every region day to day using differential rotation, giving each one a growth history.
  4. For every region observation, record the three targets the models learn:
        will_flare       1 if a flare of C1 or bigger starts within the next 24 h, else 0
        log10_peak_flux  intensity: log10 of that flare's peak X-ray flux (W/m^2)
        hours_to_flare   timing: hours from this observation until that flare starts

Run from the project root:   python soho_pipeline/step3_build_dataset.py
"""
import numpy as np
import pandas as pd

from config import *


def omega_synodic(lat_deg):
    """Synodic differential rotation in deg/day (Snodgrass and Ulrich form)."""
    s = np.sin(np.radians(lat_deg))
    return 14.713 - 2.396 * s ** 2 - 1.787 * s ** 4 - 0.9856


def track_regions(obs):
    obs = obs.sort_values("obs_time").reset_index(drop=True)
    last, next_id, seen, info = {}, 1, {}, {}
    for t, day in obs.groupby("obs_time", sort=True):
        cands = {}
        for tid, rec in last.items():
            dt = (t - rec["t"]).total_seconds() / 86400
            if 0 < dt <= TRACK_MAX_GAP_DAYS:
                cands[tid] = (rec, dt)
        pairs = []
        for i, row in day.iterrows():
            for tid, (rec, dt) in cands.items():
                pred_lon = rec["lon"] + omega_synodic(rec["lat"]) * dt
                d = np.hypot(row["lon"] - pred_lon, row["lat"] - rec["lat"])
                if d <= TRACK_MATCH_DEG:
                    pairs.append((d, i, tid))
        pairs.sort()
        assign, used = {}, set()
        for d, i, tid in pairs:
            if i not in assign and tid not in used:
                assign[i] = tid
                used.add(tid)
        for i, row in day.iterrows():
            if i in assign:
                tid = assign[i]
                rec, dt = cands[tid]
                growth = (row["area_msh"] - rec["area"]) / rec["area"] * 100 / dt
                seen[tid] += 1
            else:
                tid, growth = next_id, np.nan
                next_id += 1
                seen[tid] = 0
            last[tid] = {"t": t, "lon": row["lon"], "lat": row["lat"], "area": row["area_msh"]}
            info[i] = (tid, growth)
    obs["track_id"] = [info[i][0] for i in obs.index]
    obs["growth_rate_24h_pct"] = [info[i][1] for i in obs.index]
    return obs


def flux_to_class(f):
    """GOES flare class: A < 1e-7 <= B < 1e-6 <= C < 1e-5 <= M < 1e-4 <= X (W/m^2)."""
    for letter, base in (("X", 1e-4), ("M", 1e-5), ("C", 1e-6), ("B", 1e-7), ("A", 1e-8)):
        if f >= base:
            return f"{letter}{f / base:.1f}"
    return "A0.0"


def load_goes():
    if not GOES_CSV.exists():
        raise SystemExit(f"Missing {GOES_CSV}. Run step 1 first.")
    g = pd.read_csv(GOES_CSV)
    g["time"] = pd.to_datetime(g["time"], utc=True)
    g = g.set_index("time").sort_index()
    g = g[~g.index.duplicated()]
    return g


def detect_flares(g):
    flux = g["xrsb"].clip(lower=1e-9)
    bkg = flux.rolling(BKG_WINDOW_MIN, center=True, min_periods=30).quantile(0.1)
    above = (((flux / bkg) > FLARE_BKG_RATIO) & (flux >= FLARE_MIN_FLUX)).values
    idx = np.flatnonzero(above)
    if len(idx) == 0:
        return []
    runs, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i != prev + 1:
            runs.append([start, prev])
            start = i
        prev = i
    runs.append([start, prev])
    merged = [runs[0]]
    for s, e in runs[1:]:
        if s - merged[-1][1] <= FLARE_MERGE_MIN:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    flares = []
    for s, e in merged:
        seg = flux.iloc[s:e + 1]
        peak = float(seg.max())
        flares.append({
            "onset": g.index[s],
            "peak_time": seg.idxmax(),
            "peak_flux": peak,
            "peak_class": flux_to_class(peak),
        })
    return flares


def link_flares(tracked, flares):
    linked = []
    for f in flares:
        T = f["onset"]
        win = tracked[(tracked["obs_time"] <= T) &
                      (tracked["obs_time"] > T - pd.Timedelta(hours=ASSOC_LOOKBACK_HOURS))]
        if win.empty:
            continue
        best = win.loc[win["flux_mx"].idxmax()]
        linked.append({**f, "track_id": int(best["track_id"])})
    return linked


def build_table(tracked, linked):
    by_track = {}
    for f in linked:
        by_track.setdefault(f["track_id"], []).append(f)
    rows = []
    for _, o in tracked.iterrows():
        cands = [f for f in by_track.get(o["track_id"], [])
                 if o["obs_time"] < f["onset"] <= o["obs_time"] + pd.Timedelta(hours=FORECAST_HOURS)]
        if cands:
            f = min(cands, key=lambda c: c["onset"])
            rows.append({
                "active_region_id": f"SP{int(o['track_id']):05d}",
                "date": o["obs_time"].strftime("%Y-%m-%d"),
                "sunspot_area_msh": round(o["area_msh"], 2),
                "magnetic_complexity": int(o["complexity"]),
                "total_magnetic_flux": round(o["flux_mx"] / 1e21, 4),
                "growth_rate_24h_pct": round(o["growth_rate_24h_pct"], 2),
                "pil_gradient": round(o["pil_gradient"], 3),
                "will_flare": 1,
                "log10_peak_flux": round(np.log10(f["peak_flux"]), 3),
                "hours_to_flare": round((f["onset"] - o["obs_time"]).total_seconds() / 3600, 2),
                "peak_class": f["peak_class"],
                "flare_onset_utc": f["onset"].isoformat(),
            })
        else:
            rows.append({
                "active_region_id": f"SP{int(o['track_id']):05d}",
                "date": o["obs_time"].strftime("%Y-%m-%d"),
                "sunspot_area_msh": round(o["area_msh"], 2),
                "magnetic_complexity": int(o["complexity"]),
                "total_magnetic_flux": round(o["flux_mx"] / 1e21, 4),
                "growth_rate_24h_pct": round(o["growth_rate_24h_pct"], 2),
                "pil_gradient": round(o["pil_gradient"], 3),
                "will_flare": 0,
                "log10_peak_flux": np.nan,
                "hours_to_flare": np.nan,
                "peak_class": "",
                "flare_onset_utc": "",
            })
    return pd.DataFrame(rows)


def main():
    PROC.mkdir(parents=True, exist_ok=True)
    obs = pd.read_csv(OBS_CSV)
    obs["obs_time"] = pd.to_datetime(obs["obs_time"], utc=True)

    tracked = track_regions(obs)
    tracked.to_csv(TRACK_CSV, index=False)
    print(f"Tracked {tracked['track_id'].nunique()} sunspot regions from {len(tracked)} observations")

    goes = load_goes()
    flares = detect_flares(goes)
    pd.DataFrame([{k: v for k, v in f.items()} for f in flares]).to_csv(FLARE_CSV, index=False)
    print(f"Detected {len(flares)} flares (C1.0 or bigger) in the GOES record")

    linked = link_flares(tracked, flares)
    print(f"Linked {len(linked)} flares to a sunspot region")

    table = build_table(tracked, linked)
    # A region's first sighting has no previous day, so its growth rate is set to 0.
    # Keeping these rows matters: first sightings are often the observations made before a flare.
    table["growth_rate_24h_pct"] = table["growth_rate_24h_pct"].fillna(0.0)
    table.to_csv(DATASET_CSV, index=False)
    print(f"Saved {len(table)} rows -> {DATASET_CSV}")
    print(f"Rows followed by a flare within {FORECAST_HOURS} h: {int(table['will_flare'].sum())}")
    if table["will_flare"].sum():
        print(table[table["will_flare"] == 1]["peak_class"].value_counts().to_string())


if __name__ == "__main__":
    main()
