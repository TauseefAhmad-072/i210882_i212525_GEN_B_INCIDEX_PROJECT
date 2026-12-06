<#
.SYNOPSIS
  Expose the local INCIDEX stack (FastAPI + UI + RTX 3060 Ollama) at a public HTTPS URL
  for live evaluation via Cloudflare Quick Tunnel (cloudflared) or ngrok.

.EXAMPLE
  .\scripts\deploy_public.ps1
  .\scripts\deploy_public.ps1 -StartMode local
  .\scripts\deploy_public.ps1 -Provider ngrok -StartMode none
#>
param(
    [int]$Port = 8000,
    [ValidateSet("auto", "cloudflared", "ngrok")]
    [string]$Provider = "auto",
    [ValidateSet("docker", "local", "none")]
    [string]$StartMode = "docker"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

function Test-Endpoint($Url) {
    try {
        $resp = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 3
        return ($resp.StatusCode -ge 200 -and $resp.StatusCode -lt 500)
    } catch {
        return $false
    }
}

Write-Host "=== INCIDEX Public Deployment Helper ===" -ForegroundColor Cyan

# 1. Check local Ollama (host RTX 3060)
if (Test-Endpoint "http://127.0.0.1:11434/api/tags") {
    Write-Host "[OK] Local Ollama is reachable at http://127.0.0.1:11434" -ForegroundColor Green
} else {
    Write-Warning "Local Ollama is not reachable on port 11434. Start Ollama ('ollama serve') for LLM mode; otherwise INCIDEX uses rules fallback."
}

# 2. Ensure INCIDEX API + UI is running
$HealthUrl = "http://127.0.0.1:$Port/health"
if (-not (Test-Endpoint $HealthUrl)) {
    if ($StartMode -eq "docker") {
        Write-Host "Starting INCIDEX via docker compose up -d --build ..." -ForegroundColor Yellow
        docker compose up -d --build
        if ($LASTEXITCODE -ne 0) { throw "docker compose up failed." }
    } elseif ($StartMode -eq "local") {
        $VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
        if (-not (Test-Path $VenvPy)) { throw "Virtual environment not found at $VenvPy. Run .\setup.ps1 first." }
        Write-Host "Starting local uvicorn server in background on port $Port ..." -ForegroundColor Yellow
        Start-Process -FilePath $VenvPy -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "$Port" -WorkingDirectory (Join-Path $RepoRoot "apps\api") -WindowStyle Minimized
    } else {
        throw "Nothing is listening on $HealthUrl and StartMode='none' was specified."
    }

    Write-Host "Waiting for $HealthUrl ..." -NoNewline
    $deadline = (Get-Date).AddSeconds(90)
    while ((Get-Date) -lt $deadline) {
        if (Test-Endpoint $HealthUrl) { break }
        Start-Sleep -Seconds 2
        Write-Host "." -NoNewline
    }
    Write-Host ""
    if (-not (Test-Endpoint $HealthUrl)) {
        throw "INCIDEX API did not become healthy at $HealthUrl within 90 seconds."
    }
}
Write-Host "[OK] INCIDEX API + UI healthy at http://127.0.0.1:$Port" -ForegroundColor Green

# 3. Resolve tunnel tool (cloudflared preferred, ngrok fallback)
function Find-Cloudflared {
    $cmd = Get-Command cloudflared -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = @(
        "$env:ProgramFiles\cloudflared\cloudflared.exe",
        "$env:ProgramFiles(x86)\cloudflared\cloudflared.exe",
        "$env:LOCALAPPDATA\Microsoft\WinGet\Links\cloudflared.exe"
    )
    return $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}

function Find-Ngrok {
    $cmd = Get-Command ngrok -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $cand = "$env:LOCALAPPDATA\Microsoft\WinGet\Links\ngrok.exe"
    if (Test-Path $cand) { return $cand }
    return $null
}

$cf = Find-Cloudflared
$ng = Find-Ngrok

if ($Provider -eq "cloudflared" -or ($Provider -eq "auto" -and $cf)) {
    if (-not $cf) { throw "cloudflared not found. Install with: winget install Cloudflare.cloudflared" }
    Write-Host "Opening Cloudflare Quick Tunnel to http://127.0.0.1:$Port ..." -ForegroundColor Cyan
    Write-Host "Share the https://*.trycloudflare.com URL printed below. Press Ctrl+C to stop." -ForegroundColor Yellow
    & $cf tunnel --url "http://127.0.0.1:$Port"
} elseif ($Provider -eq "ngrok" -or ($Provider -eq "auto" -and $ng)) {
    if (-not $ng) { throw "ngrok not found. Install with: winget install Ngrok.Ngrok" }
    Write-Host "Opening ngrok HTTPS tunnel to http://127.0.0.1:$Port ..." -ForegroundColor Cyan
    & $ng http $Port
} else {
    Write-Host ""
    Write-Host "Neither 'cloudflared' nor 'ngrok' is installed." -ForegroundColor Red
    Write-Host "Install Cloudflare Tunnel (no account required):" -ForegroundColor Yellow
    Write-Host "  winget install --id Cloudflare.cloudflared -e"
    Write-Host "Or install ngrok:" -ForegroundColor Yellow
    Write-Host "  winget install --id Ngrok.Ngrok -e"
    Write-Host "Then re-run: .\scripts\deploy_public.ps1"
    exit 1
}
