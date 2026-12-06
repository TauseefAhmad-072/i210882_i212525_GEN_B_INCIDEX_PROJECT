# Usage: .\setup.ps1 [-ML]   (-ML also installs CUDA PyTorch + fine-tuning dependencies)
param([switch]$ML)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -U pip
& .\.venv\Scripts\python.exe -m pip install -r apps\api\requirements.txt
if ($ML) {
  & .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu124
  & .\.venv\Scripts\python.exe -m pip install -r ml\requirements-ml.txt
}
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
if (Get-Command ollama -ErrorAction SilentlyContinue) { ollama pull qwen2.5:3b-instruct } else { Write-Host "Install Ollama (https://ollama.com), then: ollama pull qwen2.5:3b-instruct" }
Write-Host "Setup done. Start with .\run.ps1"
