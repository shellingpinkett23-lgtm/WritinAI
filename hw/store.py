"""Portable JSONL store. An optional, checksum-bound index points at gzip members."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import os
import shutil
import tempfile
import uuid
import zlib
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "dataset"
STROKES, ANN, INDEX = "strokes.jsonl.gz", "annotations.jsonl", "index.json"
LEVELS = {"fragment", "char", "word", "line", "formula"}
JOURNAL = ".pending.json"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def put_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
                          + "\n", encoding="utf-8", newline="\n")


def key(s):
    return s["document"], s["page"], s["stroke_id"]


def _number(x):
    return type(x) in (float, int) and math.isfinite(x)


def _positive_id(x):
    return type(x) is int and x > 0


def _base(row):
    if (not isinstance(row, dict) or not isinstance(row.get("document"), str)
            or not row["document"].strip() or not _positive_id(row.get("page"))):
        raise ValueError("ожидаются непустой document и целый page >= 1")


def validate_stroke(s):
    _base(s)
    if not _positive_id(s.get("stroke_id")) or not isinstance(s.get("kind"), str) or not s["kind"]:
        raise ValueError("нужны stroke_id >= 1 и kind")
    c = s.get("color")
    if (not isinstance(c, (tuple, list)) or len(c) not in (3, 4)
            or not all(_number(v) and 0 <= v <= 1 for v in c)):
        raise ValueError("ожидается RGB или RGBA в диапазоне 0..1")
    fill = s.get("fill")
    if fill is not None and (not isinstance(fill,(tuple,list)) or len(fill)!=4
                             or not all(_number(v) and 0 <= v <= 1 for v in fill)):
        raise ValueError("неверная заливка RGBA")
    if not _number(s.get("page_scale", 1)) or s.get("page_scale", 1) <= 0:
        raise ValueError("неверный масштаб")
    if not isinstance(s.get("points"), list) or not s["points"]:
        raise ValueError("пустой штрих")
    for p in s["points"]:
        if (not isinstance(p, (list, tuple)) or len(p) != 3 or not all(map(_number, p))
                or p[2] < 0):
            raise ValueError("точка должна содержать конечные [x, y, w], w >= 0")


def validate_annotation(a, ids=None):
    _base(a)
    refs, box = a.get("stroke_ids"), a.get("bbox")
    if (not isinstance(refs, list) or not refs or not all(map(_positive_id, refs))
            or len(set(refs)) != len(refs)):
        raise ValueError("нужны неповторяющиеся номера штрихов")
    if (not isinstance(box, list) or len(box) != 4 or not all(map(_number, box))
            or box[0] > box[2] or box[1] > box[3]):
        raise ValueError("неверный bbox")
    if not isinstance(a.get("label"), str) or not a["label"].strip():
        raise ValueError("пустая подпись")
    if a.get("level", "fragment") not in LEVELS or type(a.get("verified", False)) is not bool:
        raise ValueError("неизвестный level или неверный verified")
    if a.get("level") == "char" and len(a["label"]) != 1:
        raise ValueError("для char нужен ровно один символ")
    if ids is not None:
        for i in refs:
            if (a["document"], a["page"], i) not in ids:
                raise ValueError(f'нет штриха {a["document"]}, стр. {a["page"]}, № {i}')


def validate_links(rows, ids):
    used = {}
    for n, a in enumerate(rows, 1):
        try:
            validate_annotation(a, ids)
            if a.get("level") == "char" and a.get("verified"):
                for i in a["stroke_ids"]:
                    k = (a["document"], a["page"], i)
                    if k in used:
                        raise ValueError(f"штрих {k} уже в подтверждённом символе № {used[k]}")
                    used[k] = n
        except ValueError as exc:
            raise ValueError(f"Аннотация № {n}: {exc}") from exc


def _reject_constant(v):
    raise ValueError(f"недопустимое число {v}")


def _rows(stream, name, validator):
    for n, line in enumerate(stream, 1):
        if line.strip():
            try:
                row = json.loads(line, parse_constant=_reject_constant)
                validator(row)
                yield row
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{name}, строка {n}: {exc}") from exc


def iter_strokes(path=None):
    path = Path(path) if path is not None else DS / STROKES
    if not path.is_file():
        raise ValueError(f"Нет {path.name}. Выполните извлечение или импорт.")
    seen = set()
    try:
        with gzip.open(path, "rt", encoding="utf-8-sig") as f:
            for stroke in _rows(f, path.name, validate_stroke):
                k = key(stroke)
                if k in seen:
                    raise ValueError(f"Повтор ключа {k}")
                seen.add(k)
                yield stroke
    except (OSError, EOFError, zlib.error, UnicodeError) as exc:
        raise ValueError(f"Не удалось прочитать {path.name}: {exc}") from exc
    if not seen:
        raise ValueError(f"Нет штрихов в {path.name}")


def read_annotations(path=None):
    path = Path(path) if path is not None else DS / ANN
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig") as stream:
        return list(_rows(stream, path.name, validate_annotation))


def write_labels(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for a in rows:
            out.write(dumps(a) + "\n")


def ready(base):
    if (base / JOURNAL).exists():
        raise ValueError("Незавершённое сохранение. Закройте редактор и запустите python app.py recover.")


@contextmanager
def locked(base):
    """Cross-process writer lock, automatically released on process death."""
    base.mkdir(exist_ok=True, parents=True)
    with (base / ".write.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("Датасет занят. Дождитесь окончания другой записи.") from exc
        yield


def _sync(path):
    with path.open("r+b") as f:
        os.fsync(f.fileno())


def recover(base):
    """Caller owns the write lock. Restore a complete pre-transaction snapshot."""
    path = base / JOURNAL
    if not path.is_file():
        return False
    info = json.loads(path.read_text(encoding="utf-8"))
    stamp = info["snapshot"]
    if not stamp or not all(c in "0123456789abcdefT_-" for c in stamp):
        raise ValueError("Неверный идентификатор копии")
    snap = base / "backups" / stamp
    if (snap / "snapshot.json").read_bytes() != path.read_bytes():
        raise ValueError("Журнал отличается от описи копии")
    for name, sha in info["files"].items():
        if name not in {STROKES, ANN, INDEX} or (sha and digest(snap/name) != sha):
            raise ValueError("Повреждена резервная копия, откат прерван")
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        for name, sha in info["files"].items():
            if sha is not None:
                staged = Path(tmp) / name
                shutil.copyfile(snap/name, staged)
                _sync(staged)
                os.replace(staged, base/name)
            elif (base/name).exists():
                # Keep the new file as well.
                shutil.copyfile(base/name, snap / (name + ".interrupted-" + uuid.uuid4().hex))
                (base/name).unlink()
    path.unlink()
    return True


def commit(base, stage, names):
    """Call under locked(). Replace files only after all backups are complete."""
    ready(base)
    if not names or not set(names) <= {STROKES, ANN, INDEX}:
        raise ValueError("Неверный список файлов")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_") + uuid.uuid4().hex[:10]
    backup = base / "backups" / stamp
    backup.mkdir(parents=True)
    info = {"snapshot": stamp, "files": {}}
    for name in names:
        _sync(stage / name)
        sha = None
        if (base/name).exists():
            sha = digest(base/name)
            shutil.copyfile(base/name, backup/name)
            _sync(backup/name)
            if digest(backup/name) != sha:
                raise OSError("Копия не совпадает с исходными данными")
        info["files"][name] = sha
    put_json(backup/"snapshot.json", info)
    shutil.copyfile(backup/"snapshot.json", stage/JOURNAL)
    _sync(stage/JOURNAL)
    os.replace(stage/JOURNAL, base/JOURNAL)
    try:
        for name in names:
            os.replace(stage/name, base/name)
        (base/JOURNAL).unlink()
    except BaseException:
        recover(base)
        raise
    if all(v is None for v in info["files"].values()):
        (backup/"snapshot.json").unlink()
        backup.rmdir()
    return stamp


@lru_cache(maxsize=3)
def _index(base, data_stat, meta_stat):
    info = json.loads((base/INDEX).read_text(encoding="utf-8"))
    if info.get("format") != 1 or info.get("sha256") != digest(base/STROKES):
        raise ValueError("Индекс устарел. Проверьте происхождение датасета и выполните python app.py reindex.")
    return info


def index(base=None):
    base = DS if base is None else Path(base)
    ready(base)
    if not (base/INDEX).is_file():
        return None
    def signature(path):
        st = path.stat()
        return st.st_size, st.st_mtime_ns, st.st_ino
    return _index(base, signature(base/STROKES), signature(base/INDEX))


def indexed_keys(meta):
    return {(p["document"], p["page"], n) for p in meta["pages"] for n in p["ids"]}


def catalog():
    meta = index()
    pages = {}
    for item in (meta["pages"] if meta else iter_strokes()):
        pages.setdefault(item["document"], set()).add(item["page"])
    return {d: sorted(p) for d, p in sorted(pages.items())}


def choose_page(document=None, page=None):
    docs = catalog()
    if not docs:
        raise ValueError("Нет непустых страниц")
    if document is None:
        document = next(iter(docs))
    if document not in docs:
        raise ValueError("Неизвестный документ. Имена доступны в python app.py stats")
    if page is None:
        page = docs[document][0]
    if page not in docs[document]:
        raise ValueError(f"Нет штрихов на странице {page}. Доступны {docs[document]}")
    return document, page


def load_page(doc, page):
    meta = index()
    if meta:
        p = next((p for p in meta["pages"] if (p["document"], p["page"]) == (doc, page)), None)
        if p is None:
            raise ValueError(f"Страница без штрихов или не найдена: {doc} / {page}")
        with (DS/STROKES).open("rb") as f:
            f.seek(p["offset"])
            data = gzip.decompress(f.read(p["length"]))
        rows = list(_rows(io.StringIO(data.decode("utf-8")), doc, validate_stroke))
        if [key(r) for r in rows] != [(doc, page, i) for i in p["ids"]]:
            raise ValueError("Ключи страницы расходятся с индексом")
        return rows
    return [s for s in iter_strokes() if (s["document"], s["page"]) == (doc, page)]


def save_annotations(records, previous):
    with locked(DS):
        ready(DS)
        if previous != read_annotations():
            raise ValueError("Файл разметки изменён в другом окне. Обновите страницу.")
        meta = index()
        validate_links(records, indexed_keys(meta) if meta else {key(s) for s in iter_strokes()})
        if records == previous:
            return
        with tempfile.TemporaryDirectory(dir=DS) as tmp:
            stage = Path(tmp)
            write_labels(stage/ANN, records)
            commit(DS, stage, [ANN])
