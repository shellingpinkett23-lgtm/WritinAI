"""Build training data from explicitly verified single-character annotations."""
import argparse
from pathlib import Path

from hw.ml import PREPARED, ROOT, dump, plan, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT/"dataset")
    parser.add_argument("--out-dir", type=Path, default=PREPARED)
    parser.add_argument("--primary", help="Точное имя основного документа с расширением")
    parser.add_argument("--plan", action="store_true", help="Показать распределение страниц без обучения")
    args = parser.parse_args()
    if args.plan:
        print(dump(plan(args.dataset, args.primary)))
        return
    m = prepare(args.dataset, args.out_dir, args.primary)
    print(dump({key: m[key] for key in ("mode", "counts", "ignored_annotations", "unknown_scale_strokes")}))
    if not m["counts"]["train"]:
        print("Пока нет подтверждённых символов на страницах train. См. manifest.json.")
    print("Выборки:", args.out_dir)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as e:
        raise SystemExit(f"Подготовка не выполнена: {e}")
