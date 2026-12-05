# SunSpotter: complete run from scratch

Everything runs from the `sunspotter` folder, in the VS Code terminal (Terminal > New Terminal).
Each command is typed on its own line and you press Enter. Wait for the prompt to return before the next command.

## Part A. One-time setup

A1. Open the folder: File > Open Folder > choose `sunspotter`.

A2. Create the virtual environment (only once):
    python -m venv venv

A3. Activate it. The prompt must start with (venv):
    venv\Scripts\activate

A4. Install the packages (takes several minutes):
    pip install -r requirements.txt

## Part B. Download the raw data

B1. Check the date range. Open soho_pipeline\config.py. START_DATE and END_DATE are set to the full year 2002.
    For a quick test instead, use one month, for example "2002-04-01" and "2002-04-30".
    Save with Ctrl+S.

B2. Download the MDI sunspot images and magnetograms (about 1.5 GB for a full year, one to several hours):
    python soho_pipeline\step1_download_soho.py
    It prints one line per day ("ok" or "skipped"). It can be stopped with Ctrl+C and restarted; finished days are skipped.
    The GOES X-ray file is downloaded at the end. If it fails, see Troubleshooting.

B3. Download the CME catalogue, one file per month of 2002:
    a. Open a browser and go to https://cdaw.gsfc.nasa.gov/CME_list/UNIVERSAL/text_ver/
    b. Click univ2002_01.txt. The text appears. Press Ctrl+S and save it as text (Save as type: Text) into
       sunspotter\data\soho_raw\lasco_catalog\  (create this folder if missing).
    c. Repeat for univ2002_02.txt up to univ2002_12.txt. All twelve files must be in that folder.

## Part C. Measure, track and label

C1. Measure the sunspots in each image pair (several minutes to tens of minutes):
    python soho_pipeline\step2_extract_features.py
    Days that print "0 active regions" are either quiet or damaged. Note the damaged ones; see Troubleshooting.

C2. Track the regions and detect flares:
    python soho_pipeline\step3_build_dataset.py
    Note the three counts it prints: tracked regions, flares detected, flares linked.

C3. Train the flare models and save their scores (optional for the precursor study, but part of the full model):
    python soho_pipeline\step4_train_model.py

## Part D. Precursor study

D1. Run the study:
    python soho_pipeline\step5_precursor_study.py

D2. Read the log in the terminal, top to bottom:
    - "LASCO CME catalogue: N events parsed" followed by three example rows. Check that the date, time, width and speed look right.
    - "Table after merge": the number of rows with all precursors available.
    - One block per target: flare, flare_any, cme, cme_nonhalo. Each shows the row counts, the baseline AUC, the AUC with precursors, the difference with its interval, and the permutation p-value.
    - "WARNING: area alone predicts CME labels": if it appears, the halo rule is leaking. Trust only the cme_nonhalo result.
    - "skipped": that target has fewer than 10 events. Do not interpret it.

D3. Open the results folder in VS Code (Explorer > results):
    - manuscript_draft.md: Methods and Results text, numbers filled in. Read this first.
    - study_summary.json: every number in one file.
    - univariate_<target>.csv, incremental_folds_<target>.csv, lead_time_<target>.csv: details per target.

## Part E. Start the dashboard (optional)

E1. In the terminal:
    cd backend
    uvicorn main:app --reload --port 8000
    Wait for "Application startup complete". Keep this window open.

E2. Open a second terminal (the + button), activate the environment, then open frontend\index.html in a browser.

## What counts as a precursor

A dynamic precursor is supported only if all three hold:
1. Its corrected univariate p-value (p_holm in univariate_<target>.csv) is below 0.05 under BOTH the flare and flare_any targets.
2. The 95% interval for the improvement (delta_auc_ci95 in study_summary.json) excludes zero.
3. The permutation p-value is below 0.05.
If any fails, report "no evidence" for that target.

Note on flare_any: it is a sensitivity label. It marks every region whenever any flare occurs within 24 hours, so it has many more positives. Use it to test whether a result depends on which region is credited, not as the main result.

## Troubleshooting

- "ModuleNotFoundError": the environment is not active. Run venv\Scripts\activate, then try again.
- step1 says "GOES table already exists" but the dates are new: delete data\soho_raw\goes\xrs_1min.csv and run step1 again.
- step3 says "Missing ... xrs_1min.csv": step1 did not finish the GOES download. Run step1 again.
- step5 says "no LASCO CME files": check that the univ2002_XX.txt files are in data\soho_raw\lasco_catalog\.
- step5 says "Too few events" for a target: the date range is too short. Use the full year.
- Any other error: copy the red text from the terminal and send it.

## Output files

- data\processed\region_tracks.csv: every region on every day.
- data\processed\flare_events.csv: every detected flare.
- data\flare_forecast_dataset.csv: one row per region per day with the flare label.
- ml\*.joblib: the trained flare models.
- results\: all precursor-study outputs.
