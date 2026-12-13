# free-code-agent installer (Windows PowerShell)
#   irm https://raw.githubusercontent.com/Gipppp121/free-code-agent/main/install.ps1 | iex
# Installs fca into %USERPROFILE%\.free-code-agent and adds it to your user PATH. No admin rights.
$ErrorActionPreference = "Stop"

$RepoRaw = if ($env:FCA_REPO_RAW) { $env:FCA_REPO_RAW } else { "https://raw.githubusercontent.com/Gipppp121/free-code-agent/main" }
$FcaDir  = Join-Path $HOME ".free-code-agent"

$Py = $null
foreach ($c in @("py", "python", "python3")) {
  if (Get-Command $c -ErrorAction SilentlyContinue) { $Py = $c; break }
}
if (-not $Py) { Write-Host "x Python 3.9+ not found: winget install Python.Python.3.12" -ForegroundColor Red; exit 1 }
& $Py -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)"
if ($LASTEXITCODE -ne 0) { Write-Host "x Python 3.9+ required" -ForegroundColor Red; exit 1 }

New-Item -ItemType Directory -Force -Path $FcaDir | Out-Null
$Local = if ($PSScriptRoot) { Join-Path $PSScriptRoot "fca.py" } else { $null }
if ($Local -and (Test-Path $Local)) {
  Write-Host "-> installing from local checkout"
  Copy-Item $Local (Join-Path $FcaDir "fca.py") -Force
} else {
  Write-Host "-> downloading fca.py"
  Invoke-WebRequest -UseBasicParsing "$RepoRaw/fca.py" -OutFile (Join-Path $FcaDir "fca.py")
}

# fca.cmd shim so 'fca' works in cmd and PowerShell
$Shim = "@echo off`r`n$Py `"%USERPROFILE%\.free-code-agent\fca.py`" %*"
Set-Content -Encoding ASCII -Path (Join-Path $FcaDir "fca.cmd") -Value $Shim

$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (-not ($UserPath -split ";" | Where-Object { $_ -eq $FcaDir })) {
  [Environment]::SetEnvironmentVariable("Path", "$UserPath;$FcaDir", "User")
  $env:Path = "$env:Path;$FcaDir"
  Write-Host "  added $FcaDir to your user PATH (new terminals pick it up)"
}

Write-Host "OK installed fca -> $FcaDir\fca.cmd" -ForegroundColor Green
Write-Host ""
& $Py (Join-Path $FcaDir "fca.py") --dry-run
Write-Host ""
Write-Host "next:  fca setup   ->   fca wire claude"
