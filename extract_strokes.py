"""Add original GoodNotes files. Existing rows are retained."""
import json
from hw.ingest import extract

if __name__ == "__main__":
    try:
        print(json.dumps(extract(), ensure_ascii=False, indent=2))
    except Exception as exc:
        raise SystemExit(f"Извлечение прервано: {exc}") from exc
