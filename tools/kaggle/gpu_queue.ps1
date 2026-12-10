#Requires -Version 5.1
<#
.SYNOPSIS
    Push the next queued Kaggle GPU kernel when a GPU session slot is free.

.DESCRIPTION
    Kaggle allows at most 2 concurrent GPU sessions per user ("Maximum batch GPU
    session count of 2 reached"). The accuracy sweep needs 7 GPU kernels, so this
    script is the pacing mechanism: each run counts the sessions that are actually
    RUNNING or QUEUED and, if fewer than -MaxActive are live, pushes the next
    project from gpu_queue.json.

    State (what has been pushed, and when) is kept in gpu_queue.json so a repeated
    run can never push the same project twice. After a successful push the kernel
    re-slugs to devenderj/<folder>, so kernels.json is rewritten to the new ref and
    the next status check looks at the right thing.

.PARAMETER MaxActive
    Concurrency ceiling. Kaggle's limit is 2; the default matches it.

.PARAMETER DryRun
    Report what would happen without calling `kaggle kernels push`.

.EXAMPLE
    .\tools\kaggle\gpu_queue.ps1 -DryRun
#>
[CmdletBinding()]
param(
    [int]$MaxActive = 2,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Split-Path -Parent (Split-Path -Parent $here)
$statePath = Join-Path $here "gpu_queue.json"
$mapPath = Join-Path $here "kernels.json"
$logPath = Join-Path $here "_gpu_queue.log"

function Write-Log([string]$msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Write-Host $line
    Add-Content -Path $logPath -Value $line -Encoding utf8
}

function Save-Json($obj, [string]$path) {
    $json = $obj | ConvertTo-Json -Depth 8
    [System.IO.File]::WriteAllText($path, $json + "`n", (New-Object System.Text.UTF8Encoding($false)))
}

function Get-KernelStatus([string]$ref) {
    $out = & kaggle kernels status $ref 2>&1 | Out-String
    if ($out -match 'status "([^"]+)"') { return $Matches[1] }
    return "UNKNOWN"
}

$state = Get-Content $statePath -Raw | ConvertFrom-Json
$map = Get-Content $mapPath -Raw | ConvertFrom-Json

$active = @()
foreach ($prop in $map.PSObject.Properties) {
    if ($prop.Name -notmatch '^\d{2}-') { continue }
    if (-not $prop.Value.gpu) { continue }
    $ref = if ($prop.Value.kernel_id) { $prop.Value.kernel_id } else { "devenderj/$($prop.Name)" }
    $status = Get-KernelStatus $ref
    if ($status -match 'RUNNING|QUEUED') { $active += "$($prop.Name)[$status]" }
}

Write-Log ("active GPU sessions: {0} ({1})" -f $active.Count, ($active -join ", "))

if ($active.Count -ge $MaxActive) {
    Write-Log "at the ceiling, nothing to do"
    exit 0
}

$pushed = @($state.pushed | ForEach-Object { $_.project })
$next = @($state.queue | Where-Object { $pushed -notcontains $_ }) | Select-Object -First 1
if (-not $next) {
    Write-Log "queue empty, every project has been pushed"
    exit 0
}

$entry = $map.PSObject.Properties | Where-Object Name -eq $next
if (-not $entry) { throw "queue item '$next' is not in kernels.json" }
$id = if ($entry.Value.kernel_id) { $entry.Value.kernel_id } else { "devenderj/$next" }

Write-Log ("pushing {0} (id {1})" -f $next, $id)
if ($DryRun) {
    Write-Log "dry run: would push, then rewrite kernels.json to devenderj/$next"
    exit 0
}

Push-Location $root
try {
    $push = & (Join-Path $here "push_kernels.ps1") -Only $next 2>&1 | Out-String
} finally {
    Pop-Location
}
$ok = $push -match "successfully pushed"
Write-Log ("push result: {0}" -f ($(if ($ok) { "ok" } else { "FAILED" })))
if (-not $ok) {
    Write-Log ($push.Trim())
    exit 1
}

# The push re-slugs the kernel to the folder name; record that so the next status
# check and any future push target the kernel that now exists.
$newRef = "devenderj/$next"
$entry.Value.kernel_id = $newRef
$entry.Value.note = "re-slugged by the accuracy sweep"
Save-Json $map $mapPath

$state.pushed = @($state.pushed) + [pscustomobject]@{
    project = $next
    ref     = $newRef
    at      = (Get-Date).ToString("s")
}
Save-Json $state $statePath
Write-Log ("recorded {0} -> {1}" -f $next, $newRef)
