@echo off
title Training Progress Checker
color 0B

:loop
cls
echo ==================================
echo    TRAINING PROGRESS CHECKER
echo ==================================
echo Time: %date% %time%
echo.

echo Checking model files...
if exist models\model_*.pkl (
    echo Found model files:
    dir /b models\model_*.pkl
    echo.
    echo File sizes:
    for %%f in (models\model_*.pkl) do (
        echo %%f: %%~zf bytes
    )
) else (
    echo No model files found yet...
    echo.
    echo Training is still in progress.
    echo This can take 5-15 minutes depending on your computer.
)

echo.
echo ==================================
echo Checking in 10 seconds... (Ctrl+C to stop)
timeout /t 10 >nul
goto loop