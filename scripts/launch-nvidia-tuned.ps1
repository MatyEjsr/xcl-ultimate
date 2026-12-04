<#
.SYNOPSIS
    Launches an unpacked Xbox Series X|S title under xcl-ultimate with verified NVIDIA RTX settings.
.DESCRIPTION
    Applies verified zero-fault D3D12.X / recompiler tuning environment variables for NVIDIA GPUs
    while keeping all data/cache paths configurable via parameters or standard environment variables.
    XCL_EARLY_DEPTH remains opt-in (-EarlyDepth) because it is experimental under heavy world streaming.
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$Game,

    [string]$Xcl = (Join-Path (Split-Path -Parent $PSScriptRoot) 'target\release-lto\xcl.exe'),

    [ValidateSet('performance', 'quality')]
    [string]$Mode = 'performance',

    [int]$FpsCap = 0,

    [string]$DataRoot = '',

    [string]$DxilCache = '',

    [string]$DxcDir = '',

    [switch]$Prepare,

    [switch]$DisableNativeMesh,

    [switch]$EarlyDepth
)

if (-not (Test-Path -LiteralPath $Xcl)) {
    Write-Error "XCL executable not found: $Xcl. Build first with: cargo build --locked --profile release-lto -p xcl --bin xcl"
    exit 1
}
if (-not (Test-Path -LiteralPath $Game)) {
    Write-Error "Game executable or directory not found: $Game"
    exit 1
}

$deviceType = if ($Mode -eq 'quality') { 'anaconda' } else { 'lockhart' }

$frameIntervalUs = if ($FpsCap -le 0) {
    0
} elseif ($FpsCap -eq 60) {
    16667
} else {
    [int][math]::Round(1000000.0 / $FpsCap)
}

$nvStatus = & $Xcl nvprofile status 2>&1 | Out-String
if ($LASTEXITCODE -ne 0 -or $nvStatus -notmatch 'shader heap 2048 MB') {
    Write-Warning 'NVIDIA DRS shader heap 2048 MB is not active in the current profile.'
    Write-Warning "To configure once from an elevated PowerShell: & `"$Xcl`" nvprofile install --mb 2048"
}

if (-not [string]::IsNullOrWhiteSpace($DataRoot))  { $env:XCL_DATA_ROOT  = $DataRoot }
if (-not [string]::IsNullOrWhiteSpace($DxilCache)) { $env:XCL_DXIL_CACHE = $DxilCache }
if (-not [string]::IsNullOrWhiteSpace($DxcDir))    { $env:XCL_DXC_DIR    = $DxcDir }

$env:XCL_HOST                        = ''
$env:XCL_DEVICE_TYPE                 = $deviceType
$env:XCL_NETWORK                     = '0'
$env:XCL_FRAME_INTERVAL_US           = "$frameIntervalUs"
$env:XCL_PREPARE                     = if ($Prepare) { '1' } else { '0' }
$env:XCL_PSO_AHEAD                   = '0'
$env:XCL_HUGE_PSO_CONCURRENCY        = '4'
$env:XCL_HUGE_PSO_WANTED_CONCURRENCY = '4'
$env:XCL_PSO_WANTED_WORKERS          = '4'
$env:XCL_DRIVER_AT_ONCE              = '4'
$env:XCL_PSO_DISK_CACHE              = '1'
$env:XCL_PSO_DISK_CACHE_MIN_MS       = '10'
$env:XCL_SPARSE_HOLE_CHECK           = '1'
$env:XCL_DSTORAGE_FILE_IO            = '1'
$env:XCL_NATIVE_MESH                 = if ($DisableNativeMesh) { '0' } else { '1' }
$env:XCL_LOOK_SKIP                   = '1'
$env:XCL_LOOK_AHEAD                  = '4'
$env:XCL_SMALL_TEXTURES              = '1'
$env:XCL_COPY_THREADS                = '6'
$env:XCL_QUIET_WAITS                 = '1'
$env:XCL_SAMPLE_MASK                 = '1'
$env:XCL_REBIND_SKIP                 = '1'
$env:XCL_EARLY_DEPTH                 = if ($EarlyDepth) { '1' } else { '0' }

Write-Host "Launching via XCL Ultimate ($Mode -> $deviceType, FpsCap=$FpsCap [$frameIntervalUs us], NativeMesh=$($env:XCL_NATIVE_MESH), Prepare=$($env:XCL_PREPARE), EarlyDepth=$($env:XCL_EARLY_DEPTH))"

& $Xcl run $Game
exit $LASTEXITCODE
