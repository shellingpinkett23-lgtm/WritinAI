"""Reproducible, read-only checks on indexed vector data. Does not fit a model."""
import argparse
import collections
from pathlib import Path
import tempfile

from hw import ingest, store
from hw.ml import encode, decode


def inspect_data(rebuild=False):
    meta = store.index()
    if meta is None:
        raise ValueError("Нет индекса. Запустите python app.py reindex")
    result = {"sha256":meta["sha256"], "documents":{}}
    checked = 0
    for doc, pages in store.catalog().items():
        s_count = p_count = 0
        min_w, max_w, error = float("inf"), 0, 0
        colors = collections.Counter()
        for page in pages:
            rows = store.load_page(doc, page)
            original = [s["points"] for s in rows]
            decoded = decode(encode(rows))
            if list(map(len,original)) != list(map(len,decoded)):
                raise ValueError("Нарушена длина последовательности")
            for r, restored in zip(rows, decoded, strict=True):
                colors[tuple(r["color"])] += 1
                s_count += 1
                for (x,y,w), (a,b,c) in zip(r["points"],restored,strict=True):
                    p_count += 1
                    error = max(error,abs(x-a),abs(y-b),abs(w-c))
                    min_w, max_w = min(min_w,w), max(max_w,w)
            checked += 1
        if error > 1e-8:
            raise ValueError(f"Ошибка восстановления {error}")
        result["documents"][doc] = dict(ink_pages=len(pages),strokes=s_count,points=p_count,
            max_error=error, width_range=[min_w,max_w], colors=[(list(k),v) for k,v in colors.most_common()])
    if checked != len(meta["pages"]):
        raise ValueError("Количество страниц расходится")
    if rebuild:
        with tempfile.TemporaryDirectory() as temp:
            fresh = Path(temp)
            before = ingest.extract(base=fresh)
            after = ingest.extract(base=fresh)
            if before["sha256"] != meta["sha256"] or after["changed"]:
                raise ValueError("Пересборка не совпала. Проверьте версии, старые импорты и данные.")
            result["fresh_rebuild"] = before
            result["repeat_extract"] = after
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Проверка всех точек и границ штрихов")
    p.add_argument("--rebuild",action="store_true",help="Сравнить с новым извлечением только из data/")
    p.add_argument("--out",type=Path,default=store.ROOT/"output"/"audit.json")
    args = p.parse_args()
    try:
        if args.out.suffix.lower() != ".json" or args.out.is_symlink():
            raise ValueError("Нужен файл .json для отчёта")
        if args.out.exists() and args.out.resolve() != (store.ROOT/"output"/"audit.json").resolve():
            raise ValueError("Для отдельного отчёта выберите свободное имя")
        info = inspect_data(args.rebuild)
        args.out.parent.mkdir(parents=True,exist_ok=True)
        store.put_json(args.out,info)
        print("Проверено. Отчёт",args.out)
    except Exception as exc:
        raise SystemExit(f"Проверка прервана: {exc}")
