<#
.SYNOPSIS
    Packages a portable Windows x64 AnimalKart distribution including OpenVINO Runtime libraries,
    compiled backend DLL, trained IR models, game data, licenses, and run_animalkart.bat.
    Does NOT embed hardcoded developer paths or require Python at runtime.
#>

param(
    [Parameter(Mandatory = $true)]
    [string]$SourceRoot,

    [Parameter(Mandatory = $true)]
    [string]$BuildBinDir,

    [Parameter(Mandatory = $true)]
    [string]$OutputDir,

    [string]$OpenVINODir = $env:INTEL_OPENVINO_DIR,

    [switch]$IncludeGpuPlugin
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $SourceRoot)) {
    throw "SourceRoot not found: $SourceRoot"
}
if (-not (Test-Path -LiteralPath $BuildBinDir)) {
    throw "BuildBinDir not found: $BuildBinDir"
}

$stkOut = Join-Path $OutputDir "stk-code"
$binOut = Join-Path $stkOut "build-x86_64\bin"
$dataOut = Join-Path $stkOut "data"

New-Item -ItemType Directory -Path $binOut -Force | Out-Null
New-Item -ItemType Directory -Path $dataOut -Force | Out-Null

# 1. Copy animalkart.exe, runtime dependency DLLs, and optional animalkart_openvino.dll
Get-ChildItem -Path $BuildBinDir -File | Where-Object {
    $_.Extension -in @(".exe", ".dll")
} | ForEach-Object {
    Copy-Item -LiteralPath $_.FullName -Destination $binOut -Force
}

# 2. Copy game data (including data/ai configs, schema, and trained models if present)
Copy-Item -Path (Join-Path $SourceRoot "data\*") -Destination $dataOut -Recurse -Force

# 3. Copy launchers and mandatory licenses/notices
foreach ($f in @("run_animalkart.bat", "COPYING", "README.md")) {
    $srcFile = Join-Path $SourceRoot $f
    if (Test-Path -LiteralPath $srcFile) {
        Copy-Item -LiteralPath $srcFile -Destination $OutputDir -Force
    }
}
$creditsFile = Join-Path $SourceRoot "data\CREDITS"
if (Test-Path -LiteralPath $creditsFile) {
    Copy-Item -LiteralPath $creditsFile -Destination $OutputDir -Force
}

# 4. Copy OpenVINO Runtime DLLs + plugins if SDK directory is supplied
if (-not [string]::IsNullOrWhiteSpace($OpenVINODir)) {
    $ovBinCandidates = @(
        (Join-Path $OpenVINODir "runtime\bin\intel64\Release"),
        (Join-Path $OpenVINODir "bin"),
        (Join-Path $OpenVINODir "runtime\3rdparty\tbb\bin"),
        (Join-Path $OpenVINODir "runtime\3rdparty\tbb\redist\intel64\vc14")
    )
    foreach ($dir in $ovBinCandidates) {
        if (Test-Path -LiteralPath $dir) {
            Get-ChildItem -Path $dir -Filter "*.dll" -File | Where-Object {
                ($_.Name -notlike "*gpu*") -or $IncludeGpuPlugin
            } | ForEach-Object {
                Copy-Item -LiteralPath $_.FullName -Destination $binOut -Force
            }
            $pluginsXml = Join-Path $dir "plugins.xml"
            if (Test-Path -LiteralPath $pluginsXml) {
                Copy-Item -LiteralPath $pluginsXml -Destination $binOut -Force
            }
        }
    }
}
else {
    Write-Warning "OpenVINODir / INTEL_OPENVINO_DIR not provided; skipped OpenVINO runtime DLL copy. Game will use classical fallback if runtime DLLs are absent."
}

Write-Output "Portable AnimalKart package assembled at: $OutputDir"
