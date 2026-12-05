"""
STEP 2: Measure sunspot regions directly from the raw FITS pixels.

For every day in the manifest:
  1. Load the MDI continuum image, remove limb darkening, threshold dark pixels (sunspots).
  2. Group nearby spots into active regions.
  3. Measure foreshortening-corrected area in MSH (millionths of a solar hemisphere).
  4. Locate each region in heliographic (Stonyhurst) longitude and latitude.
  5. On the paired MDI magnetogram, measure total unsigned flux (real integral of |Bz| dA),
     polarity balance and the polarity inversion line (PIL) gradient.
  6. Derive an automated magnetic complexity class (0-3, Mount Wilson inspired).

Run:   python soho_pipeline/step2_extract_features.py
Output: data/processed/region_observations.csv
"""
import shutil
import tarfile
from pathlib import Path
import numpy as np
import pandas as pd
import astropy.units as u
import sunpy.map
from scipy import ndimage as ndi
from skimage import measure, morphology
from sunpy.map.maputils import all_coordinates_from_map
from sunpy.coordinates import HeliographicStonyhurst

from config import *


def geometry(m):
    c = all_coordinates_from_map(m)
    tx = c.Tx.to_value(u.arcsec)
    ty = c.Ty.to_value(u.arcsec)
    rsun_arcsec = m.rsun_obs.to_value(u.arcsec)
    scale = m.scale[0].to_value(u.arcsec / u.pix)
    r = np.hypot(tx, ty) / rsun_arcsec
    return tx, ty, r, rsun_arcsec / scale          # rsun in pixels


def flatten_continuum(data, r):
    """Divide by the median intensity of each radial annulus (removes limb darkening)."""
    bins = np.linspace(0, 0.98, 50)
    idx = np.digitize(r, bins) - 1
    flat = np.full(data.shape, np.nan)
    for i in range(len(bins) - 1):
        sel = (idx == i) & (r < 0.98)
        if sel.sum() > 20:
            flat[sel] = data[sel] / np.median(data[sel])
    return flat


def complexity_class(minority_frac, pil_pixels):
    if minority_frac < 0.05:
        return 0          # alpha-like: essentially one polarity
    if pil_pixels < PIL_BETA_MAX:
        return 1          # beta-like: two polarities, short inversion line
    if pil_pixels < PIL_GAMMA_MAX:
        return 2          # beta-gamma-like: mixed polarities
    return 3              # beta-gamma-delta-like: long, strong-gradient inversion line


def resolve_fits(path):
    """VSO delivers MDI data as .tar archives. Unpack once (Windows-safe names) and return the FITS inside."""
    path = Path(path)
    if not tarfile.is_tarfile(path):
        return str(path)
    dest = path.parent / (path.stem + "_unpacked")
    dest.mkdir(exist_ok=True)

    def find():
        return sorted(p for p in dest.glob("*") if p.suffix.lower() in (".fits", ".fts", ".gz"))

    files = find()
    if not files:
        with tarfile.open(path) as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue
                name = Path(member.name).name.replace(":", "-")
                with tar.extractfile(member) as s, open(dest / name, "wb") as out:
                    shutil.copyfileobj(s, out)
        files = find()
    if not files:
        raise FileNotFoundError(f"No FITS file found inside {path}")
    return str(files[0])


def analyse_pair(cont_path, mag_path):
    cont_path = resolve_fits(cont_path)
    mag_path = resolve_fits(mag_path)
    cm = sunpy.map.Map(cont_path)
    mm = sunpy.map.Map(mag_path)
    cdata = np.nan_to_num(cm.data.astype(float))
    mdata = np.nan_to_num(mm.data.astype(float))
    if cdata.shape != mdata.shape:
        return []

    tx, ty, r, rsun_px = geometry(cm)
    flat = flatten_continuum(cdata, r)
    smooth = ndi.gaussian_filter(np.nan_to_num(flat, nan=1.0), 1.0)
    dark = (smooth < INTENSITY_THRESHOLD) & (r < 0.97)

    mu = np.sqrt(np.clip(1 - r ** 2, 0.04, 1))            # cos(angle from disk centre)
    groups = measure.label(ndi.binary_dilation(dark, structure=morphology.disk(GROUP_DILATION_PX)))

    grad = ndi.gaussian_filter(mdata, 1.5)
    gy, gx = np.gradient(grad)
    gmag = np.hypot(gx, gy)
    pix_cm2 = (RSUN_CM / rsun_px) ** 2
    obstime = cm.date
    out = []

    for reg in measure.regionprops(groups):
        sl = reg.slice
        grp = groups[sl] == reg.label
        spot = dark[sl] & grp
        if spot.sum() == 0:
            continue
        # corrected area: each pixel counts 1/mu, converted to millionths of a hemisphere
        area_msh = np.sum(1.0 / mu[sl][spot]) / rsun_px ** 2 / (2 * np.pi) * 1e6
        if area_msh < MIN_AREA_MSH:
            continue

        ys, xs = np.nonzero(spot)
        cy, cx = ys.mean() + sl[0].start, xs.mean() + sl[1].start
        hgs = cm.pixel_to_world(cx * u.pix, cy * u.pix).transform_to(HeliographicStonyhurst(obstime=obstime))
        lon = float(hgs.lon.wrap_at(180 * u.deg).deg)
        lat = float(hgs.lat.deg)
        if abs(lon) > MAX_LON_DEG:
            continue

        iy, ix = int(round(cy)), int(round(cx))
        pa = float(np.degrees(np.arctan2(-tx[iy, ix], ty[iy, ix])) % 360)

        # magnetic measurements on the dilated region footprint
        B = mdata[sl]
        m_ = mu[sl]
        on = grp & (r[sl] < 0.97)
        strong = on & (np.abs(B) > B_NOISE_G)
        flux = np.sum(np.abs(B[strong]) / m_[strong] ** 2) * pix_cm2      # Mx, |Bz| = |Blos|/mu
        pos = np.sum(B[strong & (B > 0)] / m_[strong & (B > 0)] ** 2) * pix_cm2
        neg = np.sum(-B[strong & (B < 0)] / m_[strong & (B < 0)] ** 2) * pix_cm2
        minority = min(pos, neg) / (pos + neg + 1e-9)

        pos_m = on & (B > B_STRONG_G)
        neg_m = on & (B < -B_STRONG_G)
        zone = (ndi.binary_dilation(pos_m, morphology.disk(PIL_DILATION_PX)) &
                ndi.binary_dilation(neg_m, morphology.disk(PIL_DILATION_PX)) & on)
        pil_pixels = int(zone.sum())
        pil_grad = float(gmag[sl][zone].mean()) if pil_pixels else 0.0

        out.append({
            "obs_time": cm.date.isot, "lon": lon, "lat": lat, "pa_deg": pa,
            "r_disk": float(r[iy, ix]), "area_msh": float(area_msh),
            "flux_mx": float(flux), "minority_frac": float(minority),
            "pil_pixels": pil_pixels, "pil_gradient": pil_grad,
            "complexity": complexity_class(minority, pil_pixels),
        })
    return out


def main():
    PROC.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MANIFEST)
    rows = []
    for i, rec in manifest.iterrows():
        try:
            found = analyse_pair(rec["continuum_path"], rec["magnetogram_path"])
        except Exception as e:
            print(f"{rec['date']}: failed ({e})")
            continue
        rows.extend(found)
        print(f"{rec['date']}: {len(found)} active regions")
    df = pd.DataFrame(rows)
    df.to_csv(OBS_CSV, index=False)
    print(f"\nSaved {len(df)} region observations -> {OBS_CSV}")


if __name__ == "__main__":
    main()
