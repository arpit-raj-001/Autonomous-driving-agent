Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "Starting Environment Setup for CARLA Project" -ForegroundColor Cyan
Write-Host "=============================================" -ForegroundColor Cyan

# 1. Recreate Conda Environment
Write-Host "Step 1: Removing old sim312 conda environment if it exists..." -ForegroundColor Yellow
& "C:\Users\Shrish\miniconda3\Scripts\conda.exe" env remove -n sim312 -y

Write-Host "Step 2: Creating a fresh sim312 conda environment (Python 3.12)..." -ForegroundColor Yellow
& "C:\Users\Shrish\miniconda3\Scripts\conda.exe" create -n sim312 python=3.12 -y

# 2. Install Python Dependencies
Write-Host "Step 3: Upgrading pip inside sim312..." -ForegroundColor Yellow
& "C:\Users\Shrish\miniconda3\envs\sim312\python.exe" -m pip install --upgrade pip

Write-Host "Step 4: Installing Machine Learning and Vision libraries..." -ForegroundColor Yellow
& "C:\Users\Shrish\miniconda3\envs\sim312\python.exe" -m pip install torch torchvision opencv-python-headless pillow numpy==1.26.4

Write-Host "Step 5: Installing FastAPI Backend and multipart library..." -ForegroundColor Yellow
& "C:\Users\Shrish\miniconda3\envs\sim312\python.exe" -m pip install fastapi uvicorn python-multipart

Write-Host "Step 6: Installing CARLA client, shapely, and networkx..." -ForegroundColor Yellow
& "C:\Users\Shrish\miniconda3\envs\sim312\python.exe" -m pip install carla shapely networkx

# 3. Setup Frontend
Write-Host "Step 7: Installing Frontend packages (npm install)..." -ForegroundColor Yellow
Set-Location "c:\Users\Shrish\Desktop\vibecode\carla_autonomous_driving\frontend"
npm install

Write-Host "=============================================" -ForegroundColor Green
Write-Host "Setup Completed Successfully!" -ForegroundColor Green
Write-Host "=============================================" -ForegroundColor Green
