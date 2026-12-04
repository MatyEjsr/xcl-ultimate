@echo off
setlocal DisableDelayedExpansion
set "XCL_HOST="
if not defined XCL_DEVICE_TYPE set "XCL_DEVICE_TYPE=lockhart"
if not defined XCL_NETWORK set "XCL_NETWORK=0"
if not defined XCL_FRAME_INTERVAL_US set "XCL_FRAME_INTERVAL_US=0"
if not defined XCL_PREPARE set "XCL_PREPARE=0"
if not defined XCL_PSO_AHEAD set "XCL_PSO_AHEAD=0"
if not defined XCL_HUGE_PSO_CONCURRENCY set "XCL_HUGE_PSO_CONCURRENCY=4"
if not defined XCL_HUGE_PSO_WANTED_CONCURRENCY set "XCL_HUGE_PSO_WANTED_CONCURRENCY=4"
if not defined XCL_PSO_WANTED_WORKERS set "XCL_PSO_WANTED_WORKERS=4"
if not defined XCL_DRIVER_AT_ONCE set "XCL_DRIVER_AT_ONCE=4"
if not defined XCL_PSO_DISK_CACHE set "XCL_PSO_DISK_CACHE=1"
if not defined XCL_PSO_DISK_CACHE_MIN_MS set "XCL_PSO_DISK_CACHE_MIN_MS=10"
if not defined XCL_SPARSE_HOLE_CHECK set "XCL_SPARSE_HOLE_CHECK=1"
if not defined XCL_DSTORAGE_FILE_IO set "XCL_DSTORAGE_FILE_IO=1"
if not defined XCL_NATIVE_MESH set "XCL_NATIVE_MESH=1"
if not defined XCL_LOOK_SKIP set "XCL_LOOK_SKIP=1"
if not defined XCL_LOOK_AHEAD set "XCL_LOOK_AHEAD=4"
if not defined XCL_SMALL_TEXTURES set "XCL_SMALL_TEXTURES=1"
if not defined XCL_COPY_THREADS set "XCL_COPY_THREADS=6"
if not defined XCL_QUIET_WAITS set "XCL_QUIET_WAITS=1"
if not defined XCL_SAMPLE_MASK set "XCL_SAMPLE_MASK=1"
if not defined XCL_REBIND_SKIP set "XCL_REBIND_SKIP=1"
if not defined XCL_EARLY_DEPTH set "XCL_EARLY_DEPTH=0"
if not defined XCL_DATA_ROOT set "XCL_DATA_ROOT=%LOCALAPPDATA%\XCL-Ultimate"
if not defined XCL_DXIL_CACHE set "XCL_DXIL_CACHE=%LOCALAPPDATA%\XCL-Ultimate\dxil"

set "XCL_EXE=%~dp0xcl.exe"
if not exist "%XCL_EXE%" set "XCL_EXE=%~dp0..\target\release-lto\xcl.exe"
if not exist "%XCL_EXE%" (
    echo Build xcl-ultimate first or place this launcher next to xcl.exe.
    pause
    exit /b 1
)
if "%~1"=="" goto pick
"%XCL_EXE%" run "%~1"
set "xcl_status=%errorlevel%"
if not "%xcl_status%"=="0" pause
exit /b %xcl_status%

:pick
for %%I in ("%XCL_EXE%") do set "XCL_DIR=%%~dpI"
start "" /wait /d "%XCL_DIR%." "%XCL_EXE%"
exit /b %errorlevel%
