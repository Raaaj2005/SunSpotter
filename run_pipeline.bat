@echo off
REM Full pipeline from scratch. Run from the sunspotter folder with venv active.
python soho_pipeline\step1_download_soho.py || goto :error
python soho_pipeline\step2_extract_features.py || goto :error
python soho_pipeline\step3_build_dataset.py || goto :error
python soho_pipeline\step4_train_model.py || goto :error
python soho_pipeline\step5_precursor_study.py || goto :error
echo Done. See results folder.
exit /b 0
:error
echo A step failed. Copy the red error text and send it.
exit /b 1
