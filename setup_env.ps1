Write-Host "Creating Python virtual environment..." -ForegroundColor Cyan
python -m venv carla-env

Write-Host "Activating virtual environment..." -ForegroundColor Cyan
& .\carla-env\Scripts\Activate.ps1

Write-Host "Upgrading pip..." -ForegroundColor Cyan
python -m pip install --upgrade pip

Write-Host "Installing CARLA client library..." -ForegroundColor Cyan
pip install carla

Write-Host "Virtual environment set up successfully with CARLA library installed!" -ForegroundColor Green
