@echo off
rem Scores every split of the dataset on the ESP32-S3 (firmware with CONFIG_VU_PC_STREAM).
rem Run in a plain cmd.exe (not the ESP-IDF one), with idf.py monitor closed:
rem     host\run_all_splits.bat [COM port]
rem Results per split: results\<split>.csv (one row per file) and results\<split>_summary.txt.
rem An interrupted run continues where it stopped; delete results\ to start over.

setlocal
set "PORT=%~1"
if "%PORT%"=="" set "PORT=COM12"
rem The dataset folder, holding eval\, val\ and train\ (one subfolder per class in each).
set "DATASET=C:\Users\Hype\Documents\Kerja DLL\Gunshot\final_data_wav_split"

cd /d "%~dp0.."
if not exist results mkdir results

for %%S in (eval val train) do (
    echo.
    echo ===== %%S : %DATASET%\%%S =====
    py -3.10 host\stream_dataset.py --port %PORT% "%DATASET%\%%S" --negative-dirs "*" --csv "results\%%S.csv" --resume
    if errorlevel 1 echo %%S FAILED: the rows scored so far are in results\%%S.csv
)

echo.
echo ===== all splits =====
for %%S in (eval val train) do (
    if exist "results\%%S_summary.txt" (
        echo --- %%S
        type "results\%%S_summary.txt"
    )
)
echo.
echo CSV and summaries are in %CD%\results
endlocal
