"""Command launcher and diagnostics. All data paths are relative to this project."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from hw import ingest, store, diagnostics

SCRIPTS = dict(demo="demo", extract="extract_strokes", view="visualize", segment="segment", annotate="annotate",
               check="check_annotations", prepare="prepare", train="train", generate="generate",
               evaluate="evaluate", smoke="smoke_ml", audit="audit_real")


def run():
    if sys.argv[1:2] == ["annotate"]:
        # Редактор сам обрабатывает Ctrl+C и удаляет временную разметку.
        from hw.editor import main
        main(sys.argv[2:])
        return 0
    if len(sys.argv)>1 and sys.argv[1] in SCRIPTS:
        script = store.ROOT/(SCRIPTS[sys.argv[1]]+".py")
        return subprocess.call([sys.executable, "-X", "utf8", str(script), *sys.argv[2:]])
    p = argparse.ArgumentParser(description="WritinAI · локальная работа с рукописными штрихами")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in SCRIPTS:
        sub.add_parser(name, help=f"python {SCRIPTS[name]}.py --help")
    for name in ("stats", "doctor"):
        item = sub.add_parser(name)
        item.add_argument("--full",action="store_true",help="Прочитать и проверить все строки gzip")
        if name == "doctor":
            item.add_argument("--checkpoint", type=Path)
    item = sub.add_parser("import-old", help="Предварительная проверка и слияние старого датасета")
    item.add_argument("folder", type=Path, help="Старая папка dataset или корень прежнего проекта")
    item.add_argument("--apply", action="store_true", help="Записать результат в текущий проект с копией")
    sub.add_parser("recover", help="Откат прерванной записи по журналу")
    sub.add_parser("reindex", help="Восстановить индекс из проверенного JSONL с резервным копированием")
    args = p.parse_args()
    if args.cmd == "import-old":
        result = ingest.import_old(args.folder,args.apply)
    elif args.cmd == "recover":
        with store.locked(store.DS):
            result = {"restored":store.recover(store.DS)}
    elif args.cmd == "reindex":
        result = ingest.reindex()
    elif args.cmd == "stats":
        result = diagnostics.stats(args.full)
    else:
        result = diagnostics.doctor(args.full, args.checkpoint)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result.get("ok",True) else 1


if __name__ == "__main__":
    try:
        sys.exit(run())
    except KeyboardInterrupt:
        raise SystemExit("Прервано. Проверьте состояние через python app.py doctor.")
    except Exception as exc:
        raise SystemExit(f"Операция прервана: {exc}")
