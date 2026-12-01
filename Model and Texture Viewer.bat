@echo off
rem Model and Texture Viewer - launches scripts\viewer.py (models, levels, textures, portraits).
rem Drag the game folder onto this file, or double-click and pick the folder.
setlocal
set "PY=python"
where py >nul 2>nul && set "PY=py -3"
%PY% "%~dp0scripts\viewer.py" %*
if errorlevel 1 (
    echo.
    echo The viewer stopped with an error ^(see above^).
    echo Is Python 3 installed with: pip install PySide6 PyOpenGL numpy ?
    pause
)
