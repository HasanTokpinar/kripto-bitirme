@echo off
REM H4 egitimi: M3, M2, A1, A2 (internet gerekmez, kaldigi yerden devam eder)
cd /d "%~dp0"
call .venv\Scripts\activate.bat
echo ===== TESTLER =====
python -m pytest -q
echo.
echo ===== EGITIM BASLIYOR (12-20 saat) =====
python -m research.run_wf --model M3
python -m research.run_wf --model M2
python -m research.run_wf --model A1
python -m research.run_wf --model A2
echo.
echo ===== HEPSI BITTI =====
pause
