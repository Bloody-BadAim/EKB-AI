@echo off
REM Batch file to create a new venv and install requirements

set VENV_NAME="myenv"
set REQUIREMENTS_FILE="requirements.txt"

REM Check if venv already exists
if exist %VENV_NAME% (
    echo Virtual environment %VENV_NAME% already exists. Deleting...
    rmdir /s /q %VENV_NAME%
)

REM Create new venv
python -m venv %VENV_NAME%
echo Created virtual environment: %VENV_NAME%

REM Activate venv and install requirements
call %VENV_NAME%\Scripts\activate
pip install --upgrade pip
pip install -r %REQUIREMENTS_FILE%
deactivate

echo Done! Virtual environment is ready.
pause