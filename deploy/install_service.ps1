#Requires -RunAsAdministrator
<#
.SYNOPSIS
  Installs Perceptron_Testing as a Windows service (Waitress WSGI server
  wrapped by NSSM), creates the venv, installs dependencies, and opens the
  firewall for the chosen port.

.DESCRIPTION
  Run this ON THE TARGET SERVER, from an elevated PowerShell, after copying
  (or git-cloning) the repository there. See ../deploy/README.md for the
  full step-by-step guide and prerequisites.

.PARAMETER NssmPath
  Path to nssm.exe. NSSM is not downloaded automatically (the server may
  have no direct internet access / sits behind a corporate proxy) -- download
  it manually from https://nssm.cc/download and point this parameter at the
  extracted nssm.exe (matching your CPU architecture, usually win64).

.PARAMETER Port
  TCP port the service listens on. Default 8000. Use 80 only if nothing
  else (e.g. IIS) is already bound to it on this server.

.PARAMETER RepoPath
  Path to the repository root (the folder containing `backend/`). Defaults
  to the parent of this script's directory.

.PARAMETER PipProxy
  Optional proxy URL for `pip install`, if this server sits behind the same
  kind of corporate proxy as the dev machine. Leave empty if not needed.

.EXAMPLE
  .\install_service.ps1 -NssmPath C:\Tools\nssm\nssm.exe -Port 8000
#>
param(
    [string]$NssmPath = "C:\Tools\nssm\nssm.exe",
    [int]$Port = 8000,
    [string]$RepoPath = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$PipProxy = ""
)

$ErrorActionPreference = "Stop"
$ServiceName = "PerceptronTesting"
$BackendPath = Join-Path $RepoPath "backend"
$VenvPath = Join-Path $BackendPath ".venv"
$VenvPython = Join-Path $VenvPath "Scripts\python.exe"
$ServeScript = Join-Path $BackendPath "serve.py"

Write-Host "== Perceptron_Testing: instalacja usługi Windows ==" -ForegroundColor Cyan
Write-Host "Repo:   $RepoPath"
Write-Host "Backend: $BackendPath"
Write-Host "Port:   $Port"

# --- 1. Sprawdź Python ---
try {
    $pyVersion = & python --version 2>&1
    Write-Host "Znaleziono: $pyVersion"
} catch {
    Write-Error "Python nie jest dostępny w PATH. Zainstaluj Python 3.x (python.org) i uruchom skrypt ponownie."
    exit 1
}

# --- 2. Sprawdź NSSM przed robieniem czegokolwiek innego ---
if (-not (Test-Path $NssmPath)) {
    Write-Error @"
Nie znaleziono nssm.exe pod ścieżką: $NssmPath

NSSM nie jest pobierany automatycznie (serwer może nie mieć dostępu do
internetu albo być za proxy korporacyjnym). Pobierz ręcznie:
  https://nssm.cc/download
rozpakuj (zwykle podfolder win64\nssm.exe) i uruchom skrypt ponownie z:
  .\install_service.ps1 -NssmPath "<ścieżka_do>\nssm.exe"
"@
    exit 1
}
Write-Host "NSSM: $NssmPath"

# --- 3. Utwórz venv (jeśli brak) i zainstaluj zależności ---
if (-not (Test-Path $VenvPython)) {
    Write-Host "Tworzę wirtualne środowisko w $VenvPath..."
    & python -m venv $VenvPath
}

$pipArgs = @("-m", "pip", "install", "-r", (Join-Path $BackendPath "requirements.txt"))
if ($PipProxy -ne "") {
    $pipArgs += @("--proxy", $PipProxy, "--index-url", "https://pypi.org/simple", "--trusted-host", "pypi.org", "--trusted-host", "files.pythonhosted.org")
}
Write-Host "Instaluję zależności (to może potrwać kilka minut, torch jest duży)..."
& $VenvPython @pipArgs
if ($LASTEXITCODE -ne 0) {
    Write-Error "pip install nie powiodło się. Jeśli to błąd proxy/401, patrz sekcja Troubleshooting w deploy/README.md i spróbuj ponownie z -PipProxy."
    exit 1
}

# --- 4. Zarejestruj usługę przez NSSM ---
$existing = & $NssmPath status $ServiceName 2>$null
if ($LASTEXITCODE -eq 0) {
    Write-Host "Usługa $ServiceName już istnieje — zatrzymuję i usuwam przed ponowną instalacją."
    & $NssmPath stop $ServiceName 2>$null | Out-Null
    & $NssmPath remove $ServiceName confirm | Out-Null
}

Write-Host "Rejestruję usługę $ServiceName..."
& $NssmPath install $ServiceName $VenvPython $ServeScript
& $NssmPath set $ServiceName AppDirectory $BackendPath
& $NssmPath set $ServiceName AppEnvironmentExtra "PERCEPTRON_PORT=$Port" "PERCEPTRON_HOST=0.0.0.0"
& $NssmPath set $ServiceName Start SERVICE_AUTO_START
& $NssmPath set $ServiceName AppStdout (Join-Path $BackendPath "service-stdout.log")
& $NssmPath set $ServiceName AppStderr (Join-Path $BackendPath "service-stderr.log")
& $NssmPath set $ServiceName AppRotateFiles 1

# --- 5. Firewall ---
$ruleName = "Perceptron_Testing (TCP $Port)"
if (-not (Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue)) {
    Write-Host "Dodaję regułę zapory dla portu $Port..."
    New-NetFirewallRule -DisplayName $ruleName -Direction Inbound -Protocol TCP -LocalPort $Port -Action Allow | Out-Null
} else {
    Write-Host "Reguła zapory dla portu $Port już istnieje."
}

# --- 6. Start ---
Write-Host "Startuję usługę..."
& $NssmPath start $ServiceName
Start-Sleep -Seconds 2
Get-Service $ServiceName | Format-Table -AutoSize

Write-Host ""
Write-Host "Gotowe. Sprawdź:  Invoke-WebRequest http://localhost:$Port/" -ForegroundColor Green
Write-Host "Logi usługi:      $BackendPath\service-stdout.log / service-stderr.log"
