import sys
import os
from pathlib import Path
import subprocess

class VenvManager:
    VENV_NAME = "myenv"

    @classmethod
    def activate_venv(cls):
        project_root = Path(__file__).resolve().parent.parent.parent
        venv_python = project_root / "src" / cls.VENV_NAME / "Scripts" / "python.exe"

        if not venv_python.exists():
            print(f"Error: Virtual environment not found at {venv_python}")
            sys.exit(1)

        if sys.executable != str(venv_python):
            print(f"Switching to venv Python: {venv_python}")
            result = subprocess.call([str(venv_python), *sys.argv])
            sys.exit(result)

        print("Success! Running in venv:", sys.executable)
