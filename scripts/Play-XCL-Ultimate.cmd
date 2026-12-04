@echo off
setlocal DisableDelayedExpansion
rem XCL Ultimate GUI launcher (same flow as upstream Play-XCL.cmd):
rem no argument = XCL's own menu (Run again / Choose a game, then Series X / Series S)
set "XCL_HOST="
set "XCL_DEVICE_TYPE="
set "XCL_SPARSE_HOLE_CHECK=1"
if not defined XCL_NETWORK set "XCL_NETWORK=0"
if not defined XCL_DSTORAGE_FILE_IO set "XCL_DSTORAGE_FILE_IO=1"
if not defined XCL_ACTIVITY set "XCL_ACTIVITY=1"
if not defined XCL_QUIET_WAITS set "XCL_QUIET_WAITS=1"
set "XCL_DETECTED_THREADS=8"
set "XCL_DETECTED_RAM_GB=16"
set "XCL_AUTO_WORKERS=4"
set "XCL_AUTO_MAX_KB=128"
set "XCL_AUTO_MAX_S=90"
for /f "usebackq tokens=1-5" %%A in (`powershell.exe -NoLogo -NoProfile -Command "$t=[Environment]::ProcessorCount; $r=16; try{$r=[int][Math]::Round((Get-CimInstance Win32_ComputerSystem -ErrorAction Stop).TotalPhysicalMemory/1GB)}catch{}; $d=1; if($t -ge 16){$d=2}; $cw=[Math]::Max(1,[Math]::Min(16,$t-$d)); $rw=[Math]::Max(1,[Math]::Min(16,[int][Math]::Floor(($r-2)/3.5))); $w=[Math]::Min($cw,$rw); $kb=128; if($r -lt 20){$kb=96}elseif($r -ge 48){$kb=192}; $ms=60; if($w -le 2){$ms=120}elseif($w -le 4){$ms=90}; ($t,$r,$w,$kb,$ms) -join ' '" 2^>nul`) do (
    set "XCL_DETECTED_THREADS=%%A"
    set "XCL_DETECTED_RAM_GB=%%B"
    set "XCL_AUTO_WORKERS=%%C"
    set "XCL_AUTO_MAX_KB=%%D"
    set "XCL_AUTO_MAX_S=%%E"
)
if not defined XCL_PIPELINE_MAX_KB set "XCL_PIPELINE_MAX_KB=%XCL_AUTO_MAX_KB%"
if not defined XCL_PREPARE_WORKERS set "XCL_PREPARE_WORKERS=%XCL_AUTO_WORKERS%"
if not defined XCL_PRELOAD_MAX_S set "XCL_PRELOAD_MAX_S=%XCL_AUTO_MAX_S%"
if not defined XCL_DATA_ROOT set "XCL_DATA_ROOT=%LOCALAPPDATA%\XCL-Ultimate"
if not defined XCL_DXIL_CACHE set "XCL_DXIL_CACHE=%LOCALAPPDATA%\XCL-Ultimate\dxil"
set "XCL_EXE=%~dp0xcl.exe"
if not exist "%XCL_EXE%" set "XCL_EXE=%~dp0..\target\release-lto\xcl.exe"
if /i "%~1"=="--print-env" (
    echo THREADS=%XCL_DETECTED_THREADS% RAM_GB=%XCL_DETECTED_RAM_GB% WORKERS=%XCL_PREPARE_WORKERS% MAX_KB=%XCL_PIPELINE_MAX_KB% MAX_S=%XCL_PRELOAD_MAX_S%
    exit /b 0
)
if not exist "%XCL_EXE%" (
    echo Extract the full ZIP or build xcl-ultimate first: xcl.exe not found next to this launcher.
    pause
    exit /b 1
)
for %%I in ("%XCL_EXE%") do set "XCL_DIR=%%~dpI"
if "%~1"=="" goto pick
rem drag-and-drop: use the console last picked in the menu (Series X if none yet)
set "XCL_DEVICE_TYPE=anaconda"
if exist "%XCL_DATA_ROOT%\last-console.txt" set /p XCL_DEVICE_TYPE=<"%XCL_DATA_ROOT%\last-console.txt"
"%XCL_EXE%" run "%~1"
set "xcl_status=%errorlevel%"
if not "%xcl_status%"=="0" pause
exit /b %xcl_status%
:pick
start "XCL Ultimate" /d "%XCL_DIR%." "%XCL_EXE%"
exit /b 0
