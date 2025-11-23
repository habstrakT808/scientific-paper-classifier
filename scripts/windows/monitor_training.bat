@echo off
title Scientific Paper Training Monitor
color 0A
echo ==================================
echo    SCIENTIFIC PAPER CLASSIFICATION
echo         TRAINING MONITOR
echo ==================================
echo.

:loop
    echo Time: %date% %time%
    echo.

    echo Checking models folder...
    if exist models\model_*.pkl (
        echo Found model files:
        dir /b models\model_*.pkl
        echo.
        echo Total size:
        dir models\*.pkl 2>nul | find "File(s)"
    ) else (
        echo No model files found yet...
    )

    echo.
    echo Checking Python processes...
    tasklist /fi "python.exe" | find "models.py"
    echo.

    echo ==================================
    echo.
    timeout /t 5 >nul
    goto loop

pause