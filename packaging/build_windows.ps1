<#
.SYNOPSIS
    Builds the Windows PyInstaller distribution for KAIDO Interactive Creative Studio.
#>
param(
    [string]$PythonExe = "python",
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
try {
    $args = @("-m", "PyInstaller", "packaging\kaido_studio.spec", "--noconfirm")
    if ($Clean) {
        $args += "--clean"
    }
    Write-Host "Building KaidoCreativeStudio with $PythonExe..."
    & $PythonExe @args
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller build failed with exit code $LASTEXITCODE"
    }
    $ExePath = Join-Path $RepoRoot "dist\KaidoCreativeStudio\KaidoCreativeStudio.exe"
    if (-not (Test-Path $ExePath)) {
        throw "Expected executable not found at $ExePath"
    }
    Write-Host "Build succeeded: $ExePath"
}
finally {
    Pop-Location
}
