# One-command launcher for Guofeng Scroll 3D (RTX 4060 CUDA Backend + Built Frontend)
Write-Host "Starting Guofeng Scroll 3D at http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Set-Location $PSScriptRoot
python -m uvicorn server.app:app --host 127.0.0.1 --port 8000
