#Requires -RunAsAdministrator
<#
.SYNOPSIS
  Stops and removes the Perceptron_Testing Windows service and its firewall
  rule. Does NOT delete the repository, venv, or log files.

.PARAMETER NssmPath
  Path to nssm.exe (same one used in install_service.ps1).

.PARAMETER Port
  Port used when installing, so the matching firewall rule can be removed.
  Default 8000.
#>
param(
    [string]$NssmPath = "C:\Tools\nssm\nssm.exe",
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$ServiceName = "PerceptronTesting"

if (-not (Test-Path $NssmPath)) {
    Write-Error "Nie znaleziono nssm.exe pod ścieżką: $NssmPath. Podaj poprawną ścieżkę przez -NssmPath."
    exit 1
}

$existing = & $NssmPath status $ServiceName 2>$null
if ($LASTEXITCODE -eq 0) {
    Write-Host "Zatrzymuję i usuwam usługę $ServiceName..."
    & $NssmPath stop $ServiceName 2>$null | Out-Null
    & $NssmPath remove $ServiceName confirm | Out-Null
} else {
    Write-Host "Usługa $ServiceName nie istnieje — pomijam."
}

$ruleName = "Perceptron_Testing (TCP $Port)"
if (Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue) {
    Write-Host "Usuwam regułę zapory '$ruleName'..."
    Remove-NetFirewallRule -DisplayName $ruleName
} else {
    Write-Host "Reguła zapory '$ruleName' nie istnieje — pomijam."
}

Write-Host "Gotowe. Repozytorium, venv i logi nie zostały usunięte." -ForegroundColor Green
