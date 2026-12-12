@echo off
setlocal
cd /d "%~dp0" || goto error
set "PYTHONPATH=%CD%\src;%CD%"
"%USERPROFILE%\.local\bin\uv.exe" run --no-project --python 3.12 --with-requirements requirements-loliland.txt python -m src.loliland
if errorlevel 1 goto error
exit /b 0
:error
echo Startup failed. Please copy the error above.
pause
exit /b 1
