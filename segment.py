"""Export geometric suggestions separately from user annotations."""
import argparse
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

from hw.render import render_page
from hw.segmentation import suggest
from hw.store import ROOT, choose_page, iter_strokes, load_page


def audit(rows):
    """Re-run each page, checking coverage and source order without writing labels."""
    seen = set()
    totals = Counter()
    for key, records in groupby(rows, key=lambda s: (s["document"], s["page"])):
        if key in seen:
            raise ValueError(f"{key} встречается несмежными блоками. Сначала импортируйте датасет.")
        seen.add(key)
        strokes = list(records)
        order = {s["stroke_id"]: i for i, s in enumerate(strokes)}
        proposals = suggest(strokes)
        if proposals != suggest(strokes):
            raise ValueError(f"Неустойчивые границы на странице {key}")
        grouped = {level: [] for level in ("line", "word", "formula", "char")}
        for s in proposals:
            ids = s["stroke_ids"]
            if (s["verified"] or s["label"] is not None or not ids
                    or (s["document"], s["page"]) != key
                    or any(i not in order for i in ids) or sorted(ids, key=order.get) != ids):
                raise ValueError(f"Ошибка предложения на странице {key}")
            grouped[s["level"]].extend(ids)
            totals[s["level"]] += 1
            totals["uncertain"] += int(s["uncertain"])
        if (sorted(grouped["line"]) != sorted(order)
                or sorted(grouped["formula"] + grouped["word"]) != sorted(order)
                or len(set(grouped["char"])) != len(grouped["char"])
                or set(grouped["char"]).intersection(grouped["formula"])):
            raise ValueError(f"Ошибка покрытия на странице {key}")
        totals["pages"] += 1
        totals["strokes"] += len(strokes)
    if not seen:
        raise ValueError("Нет непустых страниц для проверки.")
    return dict(totals)


def main():
    parser = argparse.ArgumentParser(description="Сегментация без распознавания текста")
    parser.add_argument("--document", help="Имя документа из списка")
    parser.add_argument("--page", type=int, help="Номер страницы с 1")
    parser.add_argument("--level", choices=("line", "word", "char", "formula", "all"),
                        default="line", help="Уровень границ, по умолчанию line")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "output")
    parser.add_argument("--audit", action="store_true", help="Проверить все непустые страницы без записи")
    args = parser.parse_args()
    try:
        if args.audit:
            if args.document is not None or args.page is not None or args.level != "line":
                parser.error("--audit проверяет весь корпус, уберите выбор страницы и уровня")
            print(json.dumps(audit(iter_strokes()), indent=2))
            return
        document, page = choose_page(args.document, args.page)
        strokes = load_page(document, page)
        segments = [s for s in suggest(strokes)
                    if args.level == "all" or s["level"] == args.level]
        args.out_dir.mkdir(parents=True, exist_ok=True)
        target = args.out_dir / "segments.json"
        preview = args.out_dir / "segments_preview.png"
        target.write_text(json.dumps(segments, indent=2, ensure_ascii=False), encoding="utf-8")
        render_page(strokes, preview, segments=segments)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Ошибка сегментации. {error}\n")
    print(f"{document}, стр. {page}. Групп {len(segments)}", dict(Counter(s["level"] for s in segments)))
    print(f"Требуют особого внимания {sum(s['uncertain'] for s in segments)}. Все группы непроверенные.")
    print(target)
    print(preview)


if __name__ == "__main__":
    main()
