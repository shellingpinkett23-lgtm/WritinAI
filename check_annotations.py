import argparse
from pathlib import Path
from hw.render import contact_sheets
from hw.store import ROOT, read_annotations

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Проверка ссылок и листы просмотра разметки")
    parser.add_argument("--output", type=Path, default=ROOT/"output"/"annotation_check.png")
    try:
        for path in contact_sheets(read_annotations(), parser.parse_args().output):
            print(path)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
