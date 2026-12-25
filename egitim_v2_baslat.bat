@echo off
REM Sinir aglarini YENIDEN egitim (surum v2: sabir 15, ogrenme hizi 1e-5..1e-3)
REM Sonuclar artifacts\runs_v2\ altina yazilir; ilk egitim (artifacts\runs\) SILINMEZ.
REM Internet GEREKMEZ. Kesilirse ayni dosyayi tekrar calistir: kaldigi yerden devam eder.
cd /d "%~dp0"
call .venv\Scripts\activate
python -m pytest -q || (echo TESTLER BASARISIZ - egitim baslatilmadi & pause & exit /b 1)
for %%M in (M3 M2 A1 A2) do (
    echo.
    echo ===== %%M v2 basliyor: %date% %time% =====
    python -m research.run_wf --model %%M --surum v2
)
echo.
echo ===== HEPSI BITTI: %date% %time% =====
pause
