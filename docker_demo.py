"""Запуск демо с правами владельца проекта на обычном Linux-хосте."""
import os
from pathlib import Path
import sys


def main():
    owner = Path("/run/writinai-compose.yaml").stat()
    output = Path("/app/output/demo")
    if os.getuid() == 0 and owner.st_uid != 0:
        # Docker может создать пустой каталог привязки от root. Старые файлы не меняем.
        if output.stat().st_uid == 0 and not any(output.iterdir()):
            os.chown(output, owner.st_uid, owner.st_gid)
        os.setgroups([])
        os.setgid(owner.st_gid)
        os.setuid(owner.st_uid)
        os.environ.update(HOME="/tmp", USER="demo")
    os.execv(sys.executable, [sys.executable, "app.py", "demo"])


if __name__ == "__main__":
    main()
