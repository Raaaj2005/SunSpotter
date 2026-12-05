"""SunSpotter v2 settings. All paths are relative to the project root (the sunspotter/ folder)."""
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data" / "soho_raw"
INT_DIR = RAW / "intensity"            # MDI continuum images (sunspots appear dark)
MAG_DIR = RAW / "magnetogram"          # MDI line-of-sight magnetograms (magnetic field)
GOES_DIR = RAW / "goes"                # GOES X-ray flux files (raw record of flares)
GOES_CSV = GOES_DIR / "xrs_1min.csv"   # the GOES files merged into one 1-minute table
MANIFEST = RAW / "manifest.csv"
PROC = BASE / "data" / "processed"
OBS_CSV = PROC / "region_observations.csv"
TRACK_CSV = PROC / "region_tracks.csv"
FLARE_CSV = PROC / "flare_events.csv"
DATASET_CSV = BASE / "data" / "flare_forecast_dataset.csv"
ML_DIR = BASE / "ml"
METRICS_JSON = ML_DIR / "metrics.json"

# ---- Download window (MDI worked 1996-2011; GOES-10 and GOES-12 covered 2002) ----
START_DATE = "2002-01-01"     # full year: needed for enough CME and flare events
END_DATE = "2002-12-31"       # for a quick test run, use one month, e.g. "2002-04-01" / "2002-04-30"
GOES_SATELLITES = (10, 12)             # tried in this order

# ---- Sunspot measurement from images ----
RSUN_CM = 6.957e10
INTENSITY_THRESHOLD = 0.90
GROUP_DILATION_PX = 12
MIN_AREA_MSH = 40.0
MAX_LON_DEG = 60.0
B_NOISE_G = 50.0
B_STRONG_G = 150.0
PIL_DILATION_PX = 3
PIL_BETA_MAX = 40
PIL_GAMMA_MAX = 160

# ---- Tracking sunspots across days ----
TRACK_MATCH_DEG = 6.0
TRACK_MAX_GAP_DAYS = 2.5

# ---- Flare detection from GOES X-ray flux (1-minute values) ----
FLARE_MIN_FLUX = 1e-6          # C1.0, the smallest flare that counts
FLARE_BKG_RATIO = 1.4          # flux must be 40% above background
FLARE_MERGE_MIN = 30           # peaks closer than this (minutes) are one flare
BKG_WINDOW_MIN = 360           # 6 h running background window

# ---- Forecast problem ----
FORECAST_HOURS = 24            # "will a flare start in the next 24 h?"
ASSOC_LOOKBACK_HOURS = 24      # a flare is credited to the largest region seen in the 24 h before it
