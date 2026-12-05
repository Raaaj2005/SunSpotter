"""
STEP 1: Download RAW data. No summary API is used.

  * MDI continuum images   -> where the sunspots are and how big they are
  * MDI magnetograms       -> the real magnetic field inside each sunspot
  * GOES X-ray flux        -> the satellite's own record of solar flares (the prediction target)

Files come from the VSO and NOAA archives through sunpy's Fido. The MDI part is resumable.
Run from the project root:   python soho_pipeline/step1_download_soho.py
"""
import time
import pandas as pd
import astropy.units as u
from astropy.time import Time
from sunpy.net import Fido, attrs as a
from sunpy.timeseries import TimeSeries

from config import *

for d in (INT_DIR, MAG_DIR, GOES_DIR):
    d.mkdir(parents=True, exist_ok=True)


def fetch_row(table, idx, folder):
    files = Fido.fetch(table[int(idx):int(idx) + 1], path=str(folder / "{file}"), progress=False)
    return str(files[0]) if len(files) else None


def download_day(day):
    t0 = Time(f"{day:%Y-%m-%d} 00:00:00")
    t1 = Time(f"{day:%Y-%m-%d} 23:59:59")
    cont = Fido.search(a.Time(t0, t1), a.Source("SOHO"), a.Instrument("MDI"), a.Physobs("intensity"))
    if len(cont) == 0 or len(cont[0]) == 0:
        return None
    tbl = cont[0]
    t_cont = Time(tbl["Start Time"][0])
    cont_path = fetch_row(tbl, 0, INT_DIR)

    mag = Fido.search(a.Time(t_cont - 100 * u.min, t_cont + 100 * u.min),
                      a.Source("SOHO"), a.Instrument("MDI"), a.Physobs("LOS_magnetic_field"))
    if len(mag) == 0 or len(mag[0]) == 0:
        return None
    mtbl = mag[0]
    dts = abs((Time(mtbl["Start Time"]) - t_cont).to(u.min).value)
    mag_path = fetch_row(mtbl, dts.argmin(), MAG_DIR)
    return {"date": f"{day:%Y-%m-%d}", "obs_time": t_cont.isot,
            "continuum_path": cont_path, "magnetogram_path": mag_path}


def download_mdi():
    done, rows = set(), []
    if MANIFEST.exists():
        old = pd.read_csv(MANIFEST)
        rows = old.to_dict("records")
        done = set(old["date"])
    for day in pd.date_range(START_DATE, END_DATE, freq="D"):
        if f"{day:%Y-%m-%d}" in done:
            continue
        try:
            rec = download_day(day)
        except Exception as e:
            print(f"{day:%Y-%m-%d}: error {e}")
            continue
        if rec and rec["continuum_path"] and rec["magnetogram_path"]:
            rows.append(rec)
            pd.DataFrame(rows).to_csv(MANIFEST, index=False)
            print(f"{day:%Y-%m-%d}: ok")
        else:
            print(f"{day:%Y-%m-%d}: no matching MDI pair, skipped")
        time.sleep(0.5)
    print(f"MDI manifest: {len(rows)} usable days -> {MANIFEST}")


def download_goes():
    if GOES_CSV.exists():
        print("GOES table already exists:", GOES_CSV)
        return
    for sat in GOES_SATELLITES:
        res = Fido.search(a.Time(START_DATE, END_DATE + " 23:59:59"), a.Instrument.xrs,
                          a.goes.SatelliteNumber(sat), a.Resolution("avg1m"))
        if res.file_num == 0:
            print(f"GOES-{sat}: no files for this window, trying the next satellite")
            continue
        files = Fido.fetch(res, path=str(GOES_DIR / "{file}"), progress=False)
        ts = TimeSeries([str(f) for f in files], concatenate=True)
        df = ts.to_dataframe()[["xrsb"]].dropna()
        df.index = pd.to_datetime(df.index, utc=True)
        df.index.name = "time"
        df.reset_index().to_csv(GOES_CSV, index=False)
        print(f"GOES-{sat}: {len(df)} one-minute samples saved to {GOES_CSV}")
        return
    raise SystemExit("No GOES X-ray data found. Download GOES XRS 1-minute files for the window "
                     "into data/soho_raw/goes/ and rerun.")


if __name__ == "__main__":
    download_mdi()
    download_goes()
