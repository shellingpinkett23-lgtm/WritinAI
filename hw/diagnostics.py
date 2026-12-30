"""Corpus statistics, reference integrity and environment checks."""
from collections import Counter
import importlib.metadata
import json
import platform
import struct
import sys
from pathlib import Path

from . import store as st, ingest


def _scan():
    pages, ids = {}, set()
    for s in st.iter_strokes():
        ids.add(st.key(s))
        p = pages.setdefault(st.key(s)[:2], dict(document=s["document"], page=s["page"], ids=[], points=0))
        p["ids"].append(s["stroke_id"])
        p["points"] += len(s["points"])
    return list(pages.values()), ids


def stats(full=False):
    st.ready(st.DS)
    meta = st.index()
    if meta is None or full:
        pages, ids = _scan()
        if meta is not None:
            cols = ("document","page","ids","points")
            if pages != [{k:p[k] for k in cols} for p in meta["pages"]]:
                raise ValueError("Штрихи не совпадают с оглавлением индекса")
            if meta["strokes"] != len(ids) or meta["points"] != sum(p["points"] for p in pages):
                raise ValueError("Нарушена контрольная сумма счётчиков")
    else:
        pages, ids = meta["pages"], st.indexed_keys(meta)
    labels = st.read_annotations()
    st.validate_links(labels, ids)
    classes = Counter(a["label"] for a in labels if a.get("level")=="char" and a.get("verified"))
    cfg = json.loads((st.ROOT/"config.json").read_text(encoding="utf-8-sig"))
    limit = cfg["target_per_class"]
    docs = {}
    for p in pages:
        record = docs.setdefault(p["document"],dict(ink_pages=0,strokes=0,points=0))
        record["ink_pages"] += 1
        record["strokes"] += len(p["ids"])
        record["points"] += p["points"]
    sources = {}
    for source in (meta or {}).get("sources", []):
        sources[source["filename"]] = dict(parsed_pages=len(source["pages"]),
            blank=[p["page"] for p in source["pages"] if p["strokes"] == 0], warnings=source["warnings"])
    return dict(documents=docs, sources=sources,
                total=dict(documents=len(docs), ink_pages=len(pages), strokes=len(ids),
                           points=sum(p["points"] for p in pages)),
                annotations=dict(total=len(labels), unverified=sum(not a.get("verified") for a in labels),
                    by_level=Counter(a.get("level","fragment") for a in labels),
                    verified_chars=sum(classes.values()), counts=classes,
                    missing="".join(c for c in cfg["alphabet"] if not classes[c]),
                    first_goal=limit, still_needed={c:max(0,limit-classes[c]) for c in cfg["first_classes"]}))


def doctor(full=False, checkpoint=None):
    info, errors, notices = {}, [], []
    info["python"] = platform.python_version()
    info["platform"] = platform.system()+" "+platform.machine()
    if sys.version_info[:2] != (3,12) or struct.calcsize("P") != 8:
        errors.append("Установите 64-разрядный CPython 3.12")
    for line in (st.ROOT/"requirements.txt").read_text(encoding="utf-8").splitlines():
        if "==" not in line or line.startswith("#"):
            continue
        name, expected = line.strip().split("==")
        try:
            actual = importlib.metadata.version(name)
            info[name] = actual
            if actual != expected:
                notices.append(f"Версия {name} {actual}, протестирована {expected}")
        except importlib.metadata.PackageNotFoundError:
            errors.append(f"Нет {name}. Повторите установку.")
    try:
        from goodparse.goodnotes import parse_goodnotes
        from PIL import Image
        import torch
        if not callable(parse_goodnotes):
            raise ValueError("Нет интерфейса parse_goodnotes")
        info["device"] = dict(default="cpu",cuda=torch.cuda.is_available())
        if torch.ones(1).item() != 1:
            raise RuntimeError("CPU")
    except Exception as exc:
        errors.append("Загрузка компонентов: "+str(exc))
    data = st.ROOT/"data"
    try:
        expected = ingest.manifest(data)
        files = ingest.inputs(data) if data.exists() else []
        info["archives"] = len(files)
        for missing in set(expected)-{p.name for p in files}:
            errors.append("Нет исходника: "+missing)
        if not files:
            notices.append("Нет GoodNotes. Для новых данных поместите файлы в data/.")
        for path in files:
            ingest.check_zip(path,expected.get(path.name))
    except Exception as exc:
        errors.append("Проверка конспектов: "+str(exc))
    try:
        if not st.DS.exists() or not any(p.name != ".write.lock" for p in st.DS.iterdir()):
            notices.append("Датасет пока пуст. Для примера выполните python app.py demo.")
        else:
            summary = stats(full)
            info["dataset"] = summary["total"]
            for doc, src in summary["sources"].items():
                if src["warnings"]:
                    notices.append(f'{doc}: предупреждений парсера {sum(src["warnings"].values())}. См. app.py stats.')
            info["annotations"] = summary["annotations"]["total"]
            info["verified_chars"] = summary["annotations"]["verified_chars"]
            if not info["verified_chars"]:
                notices.append("Пока нет подтверждённых символов. Личное обучение недоступно.")
            doc,page = st.choose_page()
            if not st.load_page(doc,page):
                raise ValueError("Сбой чтения выбранной страницы")
    except Exception as exc:
        errors.append("Проверка датасета: "+str(exc))
    default = st.ROOT/"checkpoints"
    paths = [Path(checkpoint)] if checkpoint else sorted(default.glob("*.pt"))
    if not paths:
        notices.append("Личных весов в checkpoints/ нет.")
    for path in paths:
        try:
            from .ml import check_checkpoint, read_manifest, PREPARED
            state = check_checkpoint(path)
            info[path.name] = state
            if state["synthetic"]:
                notices.append(f"{path.name} обучен только на искусственных примерах.")
            elif (PREPARED/"manifest.json").is_file():
                if state["manifest_sha256"] != read_manifest(PREPARED)[1]:
                    notices.append(f"{path.name} относится к другой выборке, resume с текущей недоступен.")
            else:
                notices.append(f"{path.name}: нет локальных выборок для проверки resume.")
        except Exception as exc:
            errors.append(f"Чекпойнт {path.name}: {exc}")
    return dict(ok=not errors,checks=info,notices=notices,errors=errors)
