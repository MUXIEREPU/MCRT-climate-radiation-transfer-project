$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$workspace = Split-Path -Parent $scriptDir
$outDir = "C:\Temp\mcrt_cache_profile"
$python = (Get-Command python).Source

# Run each source separately because xperf's profile summary does not clearly
# split multiple PmcProfile sources in the exported table.
$counters = @("CacheMisses", "LLCMisses", "LLCReference")

New-Item -ItemType Directory -Force -Path $outDir | Out-Null

function Test-Administrator {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = [Security.Principal.WindowsPrincipal]::new($identity)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Stop-XperfSession {
    try {
        xperf -stop 2>$null | Out-Null
    }
    catch {
    }
}

function Get-PythonProfileWeight {
    param(
        [Parameter(Mandatory = $true)][string]$ProfileCsv
    )

    $sum = 0.0
    $rows = 0
    if (-not (Test-Path -LiteralPath $ProfileCsv)) {
        return [pscustomobject]@{ Rows = 0; Weight = 0.0 }
    }

    foreach ($line in Get-Content -LiteralPath $ProfileCsv -Encoding UTF8) {
        if ($line -notmatch '^\s*python\.exe\s*\(') {
            continue
        }

        $parts = $line -split ',', 4
        if ($parts.Count -lt 2) {
            continue
        }

        $weightText = $parts[1].Trim()
        $weight = 0.0
        if ([double]::TryParse($weightText, [ref]$weight)) {
            $sum += $weight
            $rows += 1
        }
    }

    [pscustomobject]@{
        Rows = $rows
        Weight = [math]::Round($sum, 0)
    }
}

function Invoke-CacheProfile {
    param(
        [Parameter(Mandatory = $true)][string]$Label,
        [Parameter(Mandatory = $true)][string]$Counter,
        [Parameter(Mandatory = $true)][string]$Script,
        [string[]]$Arguments = @()
    )

    $prefix = "${Label}_${Counter}"
    $etl = Join-Path $outDir "$prefix.etl"
    $profileCsv = Join-Path $outDir "$prefix.profile_detail.csv"
    $stdout = Join-Path $outDir "$prefix.stdout.txt"
    $stderr = Join-Path $outDir "$prefix.stderr.txt"

    Remove-Item -LiteralPath $etl, $profileCsv, $stdout, $stderr -Force -ErrorAction SilentlyContinue
    Stop-XperfSession

    Write-Host "`n=== Profiling $Label / $Counter ==="
    Write-Host "Script: $Script"
    Write-Host "Trace: $etl"

    xperf -on PROC_THREAD+LOADER+PROFILE `
        -PmcProfile $Counter `
        -BufferSize 1024 `
        -MaxFile 1024 `
        -FileMode Circular | Out-Null

    $timer = [Diagnostics.Stopwatch]::StartNew()
    Push-Location $workspace
    try {
        & $python $Script @Arguments > $stdout 2> $stderr
    }
    finally {
        Pop-Location
        $timer.Stop()
        xperf -stop -d $etl | Out-Null
    }

    xperf -i $etl -o $profileCsv -a profile -detail | Out-Null
    $pythonProfile = Get-PythonProfileWeight -ProfileCsv $profileCsv
    $seconds = [math]::Round($timer.Elapsed.TotalSeconds, 3)

    [pscustomobject]@{
        Label = $Label
        Counter = $Counter
        Seconds = $seconds
        PythonRows = $pythonProfile.Rows
        PythonProfileWeight = $pythonProfile.Weight
        PythonWeightPerSecond = if ($seconds -gt 0) { [math]::Round($pythonProfile.Weight / $seconds, 2) } else { 0 }
        Etl = $etl
        ProfileDetailCsv = $profileCsv
        Stdout = $stdout
        Stderr = $stderr
    }
}

if (-not (Test-Administrator)) {
    throw "Run this script from an elevated Administrator PowerShell. xperf cannot configure CacheMisses/LLCMisses hardware counters without admin rights."
}

xperf -PmcSources | Out-File -Encoding UTF8 -FilePath (Join-Path $outDir "pmc_sources.txt")

$results = @()
foreach ($counter in $counters) {
    $results += Invoke-CacheProfile `
        -Label "original" `
        -Counter $counter `
        -Script ".\src\original_mcrt.py"

    $results += Invoke-CacheProfile `
        -Label "optimized" `
        -Counter $counter `
        -Script ".\src\optimized_parallel_mcrt.py" `
        -Arguments @("--packets", "1000000", "--workers", "16", "--chunks", "64", "--json", ".\data\mcrt_optimized_results_xperf.json")
}

$summaryPath = Join-Path $outDir "summary.csv"
$results | Export-Csv -NoTypeInformation -Encoding UTF8 -Path $summaryPath

Write-Host "`nDone. Summary:"
$results | Format-Table Label, Counter, Seconds, PythonRows, PythonProfileWeight, PythonWeightPerSecond -AutoSize
Write-Host "`nSummary CSV: $summaryPath"
Write-Host "Profile detail CSV files and ETL traces are in: $outDir"
