"""Install only into the local .venv; safe to repeat and callable without PowerShell scripts."""
import os
import platform
import struct
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = ROOT/".venv"
WINDOWS = os.name == "nt"
PYTHON = ENV/("Scripts/python.exe" if WINDOWS else "bin/python")


def step(*args):
    subprocess.run([str(PYTHON),"-I","-X","utf8",*args] if args[0]=="-m" else
                   [str(PYTHON),"-E","-s","-X","utf8",*args],
                   cwd=ROOT,check=True)


def install():
    if (sys.implementation.name != "cpython" or sys.version_info[:2] != (3,12)
            or struct.calcsize("P") != 8 or
            (WINDOWS and platform.machine().lower() not in ("amd64","x86_64"))):
        raise ValueError("Нужен CPython 3.12 x64. Проверьте py -3.12 --version.")
    if ENV.is_symlink() or (hasattr(ENV,"is_junction") and ENV.is_junction()):
        raise ValueError("Нужна отдельная локальная папка .venv.")
    if not PYTHON.is_file():
        if ENV.exists() and any(ENV.iterdir()):
            raise ValueError("Неполная .venv. Переместите её в резервную папку, затем повторите.")
        print("Создаю .venv", flush=True)
        venv.EnvBuilder(with_pip=True).create(ENV)
    check = ("import sys, pathlib,struct; "
             "sys.exit(0 if sys.prefix!=sys.base_prefix and "
             "pathlib.Path(sys.prefix).resolve()==(pathlib.Path.cwd()/'.venv').resolve() "
             "and struct.calcsize('P')==8 and sys.version_info[:2]==(3,12) else 1)")
    try:
        step("-c",check)
    except subprocess.CalledProcessError:
        raise ValueError("Окружение .venv несовместимо. Переместите его и повторите установку.") from None
    if WINDOWS:
        opts = ["--require-hashes", "-r", "requirements-win.lock"]
    elif sys.platform == "linux" and platform.machine() == "x86_64":
        opts = ["--require-hashes", "-r", "requirements-linux.lock"]
    else:
        opts = ["-r", "requirements.txt"]
    step("-m","pip","install","--disable-pip-version-check",*opts)
    step("-m","pip","check")
    step("app.py","doctor")
    step("smoke_ml.py","--epochs","2")
    print("Готово. Запустите .\\start.ps1 demo" if WINDOWS else "Готово. Запустите .venv/bin/python app.py demo")


if __name__ == "__main__":
    try:
        install()
    except (ValueError,OSError,subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Установка остановлена: {exc}")
