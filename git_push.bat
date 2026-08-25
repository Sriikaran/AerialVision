@echo off
:: Ensure we are executing in the script's directory
cd /d "%~dp0"
echo ===================================================
echo     AerialVision Git Push Helper
echo ===================================================
echo.

:: Check if git is available
git --version >nul 2>&1
IF %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Git is not installed or not in your system PATH!
    echo Please install Git for Windows (https://git-scm.com/download/win^) 
    echo Ensure you check "Git from the command line and also from 3rd-party software" during installation.
    pause
    exit /b
)

echo [1/3] Initializing Git Repository...
IF NOT EXIST .git (
    git init
    echo Repository initialized.
) ELSE (
    echo Repository already initialized.
)

echo.
echo [2/3] Adding Remote Origin...
git remote add origin https://github.com/Sriikaran/AerialVision >nul 2>&1
:: In case it already exists, set URL to ensure correctness
git remote set-url origin https://github.com/Sriikaran/AerialVision

echo.
echo [3/3] Staging, Committing, and Pushing to GitHub...
git add .
git commit -m "Initial commit: AerialVision production release (Cleaned and Documented)"

echo.
echo NOTE: A GitHub authentication window may appear if you are not logged in.
echo Push operation starting...
git branch -M main
git push -u origin main --force

echo.
echo Done! If push was successful, your project is now live on GitHub.
pause
