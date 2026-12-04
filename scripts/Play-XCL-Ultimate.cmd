@echo off
setlocal DisableDelayedExpansion
rem XCL Ultimate GUI launcher (same flow as upstream Play-XCL.cmd):
rem no argument = XCL's own menu (Run again / Choose a game, then Series X / Series S)
set "XCL_HOST="
set "XCL_DEVICE_TYPE="
set "XCL_SPARSE_HOLE_CHECK=1"
if not defined XCL_DSTORAGE_FILE_IO set "XCL_DSTORAGE_FILE_IO=1"
if not defined XCL_ACTIVITY set "XCL_ACTIVITY=1"
if not defined XCL_QUIET_WAITS set "XCL_QUIET_WAITS=1"
if not defined XCL_PIPELINE_MAX_KB set "XCL_PIPELINE_MAX_KB=512"
if not defined XCL_PREPARE_WORKERS set "XCL_PREPARE_WORKERS=4"
if not defined XCL_PRELOAD_MAX_S set "XCL_PRELOAD_MAX_S=180"
if not defined XCL_DATA_ROOT set "XCL_DATA_ROOT=%LOCALAPPDATA%\XCL-Ultimate"
if not defined XCL_DXIL_CACHE set "XCL_DXIL_CACHE=%LOCALAPPDATA%\XCL-Ultimate\dxil"
set "XCL_EXE=%~dp0xcl.exe"
if not exist "%XCL_EXE%" set "XCL_EXE=%~dp0..\target\release-lto\xcl.exe"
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
