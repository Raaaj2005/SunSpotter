cat > README.md << 'EOF'
# SunSpotter: Precursor Study of Solar Eruptions from SOHO and GOES Data

SunSpotter is a capstone project from the Department of Computer Science and Engineering, Thapar Institute of Engineering and Technology, Patiala. It asks whether changes in a sunspot region before an eruption give an early warning of a solar flare or a coronal mass ejection (CME), beyond what the region's size and magnetism already tell us.

**Current status:** A complete pipeline from raw satellite data to results, with a web API and dashboard. The precursor analysis (January to May 2002) found no evidence that dynamic precursors improve prediction. This is a preliminary result. Some labels are still being checked (see Known issues).

## Team

- Raj Fatehveer Singh Brar
- Aastha Deep
- Aradhya Agarwal
- Shrey Nag
- Sahil Jain

**Mentors:** Dr. Mamta Gulati (Mathematics), Dr. Karun Verma (Computer Science and Engineering)

## Data sources

All data is public and downloaded directly from the archives. No summary API is used for the main analysis.

| Data | Source | Used for |
|---|---|---|
| Continuum images (sunspots) | SOHO MDI instrument, via the Virtual Solar Observatory (VSO) | Measuring sunspot area and position |
| Line-of-sight magnetograms | SOHO MDI, via VSO | Magnetic flux, polarity inversion line, complexity |
| GOES X-ray flux (1-minute) | NOAA GOES-10 or GOES-12, via sunpy | Flare detection and labels |
| CME catalogue | SOHO/LASCO CDAW text files (download manually) | CME labels |

## Pipeline

| Step | Script | Output |
|---|---|---|
| 1. Download | `soho_pipeline/step1_download_soho.py` | Raw images, magnetograms, GOES table |
| 2. Measure sunspots | `soho_pipeline/step2_extract_features.py` | `data/processed/region_observations.csv` |
| 3. Track and label | `soho_pipeline/step3_build_dataset.py` | Tracks, flare events, forecast table |
| 4. Train flare models | `soho_pipeline/step4_train_model.py` | Three XGBoost models in `ml/` |
| 5. Precursor study | `soho_pipeline/step5_precursor_study.py` | Results in `results/` |

Models in step 4 predict whether a C1+ flare starts within 24 hours, how strong it is (log10 peak flux), and how long until onset.

The precursor study (step 5) tests candidate precursors computed only from past observations of each region, using a pre-specified protocol written in `PRECURSOR_STUDY.md`.

## Quick start (Windows)

Run these in a terminal from the project folder.

~~~
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python soho_pipeline\step1_download_soho.py
python soho_pipeline\step2_extract_features.py
python soho_pipeline\step3_build_dataset.py
python soho_pipeline\step4_train_model.py
python soho_pipeline\step5_precursor_study.py
~~~

Before step 5, place the monthly CME files (`univ2002_01.txt` to `univ2002_12.txt`) in `data/soho_raw/lasco_catalog/`.

Set `START_DATE` and `END_DATE` in `soho_pipeline/config.py`. Step 1 can take several hours for a full year and resumes if interrupted. If GOES data was downloaded for a different date range, delete `data/soho_raw/goes/xrs_1min.csv` before rerunning step 1.

For the full step-by-step guide, see `START_HERE.md`.

## Dashboard

Start the API, then open the dashboard:

~~~
cd backend
uvicorn main:app --reload --port 8000
~~~

Open `frontend/index.html` in a browser. The forecast form returns flare probability, risk level, predicted class, peak flux, time to onset and expected onset time. The live table and charts use the same models.

## Repository structure

~~~
backend/            FastAPI server (main.py)
frontend/           Dashboard (index.html)
soho_pipeline/      Pipeline scripts (steps 1 to 5) and config.py
data/               Downloaded and processed data (not tracked in Git)
ml/                 Trained models and metrics
results/            Precursor study outputs
PRECURSOR_STUDY.md  Research protocol and decision rules
START_HERE.md       Run guide
~~~

## Results (January to May 2002)

| Target | Events | Baseline AUC | AUC with precursors | Change | 95% interval |
|---|---|---|---|---|---|
| Flare (largest-region label) | 54 | 0.913 | 0.891 | -0.022 | [-0.071, 0.014] |
| CME (halo rule) | 103 | 0.647 | 0.663 | +0.016 | [-0.092, 0.088] |
| CME (non-halo only) | 96 | 0.690 | 0.714 | +0.024 | [-0.058, 0.121] |

Every interval includes zero, so no dynamic precursor is supported in this sample. The flare classifier's AUC of 0.817 rests on six positive test cases and should be treated as unstable.

## Known issues

- **Flare labelling is circular.** The GOES record does not give a flare's source region, so each flare is credited to the largest region in the previous 24 hours. This inflates area and flux results. The sensitivity label `flare_any` was added to test this, but it currently has no positive labels, which points to a bug that is not yet fixed.
- **CME labels are too permissive.** About half of all region-days are labelled positive. The position-angle and width tolerances need tightening.
- **Sample size.** Five months gives 54 flare events and 103 CME events among complete rows. Intervals are wide. The full year has not yet been analysed.
- **Lost rows.** The lag requirement removes about 60 percent of observations, which biases the sample toward long-lived regions.
- **Daily cadence** limits lead-time resolution to about one day.
- **Line-of-sight magnetograms** cannot give vector quantities such as magnetic shear or helicity.

## Future work

- Fix the `flare_any` label and tighten CME linking.
- Run the full year of 2002, then other years of the solar cycle.
- Add precursors that need no new data: spot count, group compactness, GOES pre-flare X-ray level, umbral brightness.
- Use vector magnetograms (for example from SDO/HMI) for shear and helicity.

## References

- Bhagat, A., Kadam, M., Kadam, O., and Wankhede, D. (2026). Halosight: Multimodal Detection and Early Characterization of Halo CMEs from Aditya-L1 Data. *IJSRSET*, 13(8), 248-259.
- Bobra, M. G., and Ilonidis, S. (2016). Predicting coronal mass ejections using machine learning methods. *The Astrophysical Journal*, 821(2), 127.
- Chen, T., and Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of KDD 2016*, 785-794.
- Scherrer, P. H., et al. (1995). The Solar Oscillations Investigation: Michelson Doppler Imager. *Solar Physics*, 162, 129-188.
- The SunPy Community, et al. (2020). The SunPy Project. *The Astrophysical Journal*, 890(1), 68.

## Acknowledgements

We thank our mentors, Dr. Mamta Gulati and Dr. Karun Verma. We acknowledge the SOHO/MDI, GOES and SOHO/LASCO teams for public data.
EOF

cat > .gitignore << 'EOF'
venv/
__pycache__/
*.pyc
data/
ml/*.joblib
results/
.vscode/
EOF

echo "README.md and .gitignore written"
