@echo off
echo ===================================================
echo     AerialVision Automated Setup (Windows)
echo ===================================================
echo.

:: Check if Python is installed
python --version >nul 2>&1
IF %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python is not installed or not added to your PATH.
    echo Please install Python 3.8+ and try again.
    pause
    exit /b
)

:: Create Virtual Environment
echo [1/3] Creating Python Virtual Environment (venv)...
IF NOT EXIST venv (
    python -m venv venv
    echo Virtual environment created successfully.
) ELSE (
    echo Virtual environment already exists. Skipping creation.
)

:: Activate and install requirements
echo.
echo [2/3] Installing Dependencies...
call venv\Scripts\activate
pip install --upgrade pip
IF EXIST requirements.txt (
    pip install -r requirements.txt
) ELSE (
    echo [WARNING] requirements.txt not found!
)

:: Ensure Hugging Face CLI is installed
pip install -U "huggingface_hub[cli]"

echo.
echo [3/3] Setup Complete!
echo.
echo To download the master dataset, run the following command in your terminal:
echo huggingface-cli download srikarannn/AerialVision-Dataset --local-dir data/master_dataset --repo-type dataset
echo.
echo To activate your environment in the future, run:
echo venv\Scripts\activate
echo.
pause
