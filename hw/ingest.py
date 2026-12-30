"""Transactional import from GoodNotes or a previous JSONL collection."""
from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import shutil
import struct
import tempfile
import warnings
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from . import store as st


def page_signature(rows):
    # Independent of the filename, page number, stroke IDs and paint order.
    # Preserve within-stroke order and width. A multiset retains coincident strokes.
    hashes = []
    for r in rows:
        h = hashlib.sha256()
        for x, y, w in r["points"]:
            h.update(struct.pack("<ddd", x, y, w))
        hashes.append(h.digest())
    return hashlib.sha256(b"".join(sorted(hashes))).hexdigest(), hashes


def pages_of(path):
    """Streaming import. Old extractor writes all rows for one page contiguously."""
    for _, rows in itertools.groupby(st.iter_strokes(path), lambda r: st.key(r)[:2]):
        yield list(rows)


def _encode_page(file, rows, signature):
    offset = file.tell()
    with gzip.GzipFile(filename="", fileobj=file, mode="wb", compresslevel=5, mtime=0) as stream:
        for r in rows:
            stream.write((st.dumps(r) + "\n").encode("utf-8"))
    return dict(document=rows[0]["document"], page=rows[0]["page"],
                ids=[r["stroke_id"] for r in rows], points=sum(len(r["points"]) for r in rows),
                offset=offset, length=file.tell()-offset, geometry=signature)


class Builder:
    def __init__(self, path):
        self.path, self.pages, self.sources = path, [], []
        self.by_name, self.by_geometry = {}, {}
        self.skipped = []
        self.related = set()
        self.scales = {}
        path.touch(exist_ok=False)

    def _index(self, entry):
        self.pages.append(entry)
        self.by_name[entry["document"], entry["page"]] = entry
        self.by_geometry.setdefault(entry["geometry"], entry)

    def copy_current(self, base, meta):
        shutil.copyfile(base/st.STROKES, self.path)
        self.related.update(map(tuple, meta.get("related_documents", [])))
        self.sources = list(meta["sources"])
        for entry in meta["pages"]:
            self._index(dict(entry))

    def add(self, rows, preserve=False):
        ident = st.key(rows[0])[:2]
        signature, hashes = page_signature(rows)
        same = self.by_name.get(ident)
        match = self.by_geometry.get(signature)
        if same and (same["geometry"] != signature or preserve):
            raise ValueError(f"Конфликт ключей или разрозненные строки страницы {ident}. "
                             "Ничего не заменено. Проверьте версии и имена документов.")
        if match and not preserve:
            target = same or match
            with self.path.open("rb") as f:
                f.seek(target["offset"])
                data = gzip.decompress(f.read(target["length"]))
            stored = [json.loads(line) for line in data.splitlines()]
            # Match full stroke content, not just its ordinal. Never transfer an
            # annotation between visually different strokes on colliding pages.
            scales = {r["page_scale"] for r in rows + stored if "page_scale" in r}
            target_page = (target["document"],target["page"])
            if target_page in self.scales:
                scales.add(self.scales[target_page])
            if len(scales) > 1:
                raise ValueError(f"Масштабы одинаковых страниц расходятся: {ident}")
            if scales and any("page_scale" not in r for r in stored):
                self.scales[target_page] = next(iter(scales))
            if target["document"] != ident[0]:
                self.related.add(tuple(sorted((target["document"], ident[0]))))
            def style(r, h):
                rgb = tuple(r["color"])
                return h, r["kind"], rgb if len(rgb)==4 else rgb+(1,), tuple(r.get("fill") or ())
            groups = {}
            for r, h in zip(stored, page_signature(stored)[1]):
                groups.setdefault(style(r,h), []).append(st.key(r))
            mapping = {}
            for r, h in zip(rows, hashes):
                group = groups.get(style(r,h))
                if not group:
                    raise ValueError(f"Геометрия совпадает, цвет или тип различается: {ident}. "
                                     "Нужна ручная проверка версий.")
                mapping[st.key(r)] = group.pop(0)
            self.skipped.append(dict(source=list(ident), kept=[target["document"], target["page"]]))
            return mapping
        with self.path.open("ab") as f:
            entry = _encode_page(f, rows, signature)
        self._index(entry)
        return {}

    def restore_scales(self):
        """Only for exactly matched pages. Copy other gzip members verbatim."""
        revised = self.path.with_suffix(".updated")
        with self.path.open("rb") as src, revised.open("wb") as dst:
            for entry in self.pages:
                src.seek(entry["offset"])
                compressed = src.read(entry["length"])
                k = entry["document"], entry["page"]
                if k in self.scales:
                    rows = [json.loads(line) for line in gzip.decompress(compressed).splitlines()]
                    for row in rows:
                        row.setdefault("page_scale",self.scales[k])
                    entry.update(_encode_page(dst,rows,entry["geometry"]))
                else:
                    entry["offset"] = dst.tell()
                    dst.write(compressed)
        revised.replace(self.path)

    def finalize(self, labels):
        if not self.pages:
            raise ValueError("Нет непустых штрихов. Запись отменена.")
        if self.scales:
            self.restore_scales()
        meta = dict(format=1, sha256=st.digest(self.path), pages=self.pages, sources=self.sources,
                    strokes=sum(len(p["ids"]) for p in self.pages),
                    points=sum(p["points"] for p in self.pages))
        if self.related:
            meta["related_documents"] = [list(pair) for pair in sorted(self.related)]
        keys = st.indexed_keys(meta)
        if len(keys) != meta["strokes"]:
            raise ValueError("Дублирование ключей")
        st.validate_links(labels, keys)
        st.put_json(self.path.parent/st.INDEX, meta)
        return meta


def check_zip(path, expected=None):
    if expected and (path.stat().st_size != expected["size_bytes"] or
                     st.digest(path) != expected["sha256"]):
        raise ValueError(f"Файл отличается от манифеста: {path.name}")
    with zipfile.ZipFile(path) as archive:
        if not any(n.startswith("notes/") for n in archive.namelist()):
            raise ValueError(f"Не найден каталог notes в {path.name}")
        if expected and len(archive.infolist()) != expected["zip_members"]:
            raise ValueError("Число элементов ZIP отличается от манифеста")
        broken = archive.testzip()
        if broken:
            raise ValueError(f"Ошибка CRC в {path.name}: {broken}")


def notebook(path, sha, builder):
    from goodparse.goodnotes import parse_goodnotes
    from importlib.metadata import version
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        doc = parse_goodnotes(str(path))
    if not doc.pages:
        raise ValueError(f"{path.name}: не найдено страниц")
    summary = dict(filename=path.name, sha256=sha, parser="goodparse "+version("goodparse"),
                   warnings=dict(Counter(str(w.message) for w in captured)),
                   pages=[], empty_strokes=0, strokes=0, points=0)
    for num, page in enumerate(doc.pages, 1):
        rows = []
        for i, stroke in enumerate(page.strokes, 1):
            if not stroke.points:
                summary["empty_strokes"] += 1
                continue
            row = dict(document=path.name, page=num, stroke_id=i, kind=stroke.kind,
                       color=list(stroke.color), page_scale=page.scale,
                       points=[[x*page.scale, y*page.scale, w] for x,y,w in stroke.points])
            if getattr(stroke, "fill", None) is not None:
                row["fill"] = list(stroke.fill)
            st.validate_stroke(row)
            rows.append(row)
        n = sum(len(r["points"]) for r in rows)
        detail = dict(page=num, width=page.width, height=page.height, scale=page.scale,
                      strokes=len(rows), points=n)
        if rows:
            mapping = builder.add(rows)
            if mapping:
                detail["duplicate_of"] = list(next(iter(mapping.values()))[:2])
        summary["pages"].append(detail)
        summary["points"] += n
        summary["strokes"] += len(rows)
    if not summary["strokes"]:
        raise ValueError(f"{path.name}: парсер не вернул штрихов")
    if st.digest(path) != sha:
        raise ValueError(f"Файл изменился во время чтения: {path.name}")
    builder.sources.append(summary)
    return summary


def _log(base, event, **info):
    with (base/"import.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(st.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), event=event, **info))+"\n")


def manifest(data):
    path = data/"source_manifest.json"
    if not path.exists():
        return {}
    return {f["filename"]: f for f in json.loads(path.read_text(encoding="utf-8-sig"))["files"]}


def inputs(data):
    return sorted(p for p in data.iterdir() if p.is_file() and p.suffix.lower() == ".goodnotes")


def _summary(meta):
    return dict(documents=len({p["document"] for p in meta["pages"]}), ink_pages=len(meta["pages"]),
                strokes=meta["strokes"], points=meta["points"], sha256=meta["sha256"])


def extract(data=None, base=None):
    data = st.ROOT/"data" if data is None else Path(data)
    base = st.DS if base is None else Path(base)
    with st.locked(base), tempfile.TemporaryDirectory(dir=base) as tmp:
        st.ready(base)
        current = None
        try:
            files, expected = inputs(data), manifest(data)
            if not files:
                raise ValueError("Нет файлов .goodnotes")
            labels, old = st.read_annotations(base/st.ANN), st.index(base)
            if old:
                st.validate_links(labels, st.indexed_keys(old))
            seen = {s["sha256"] for s in old["sources"]} if old else set()
            pending = []
            for current in files:
                sha = st.digest(current)
                check_zip(current, expected.get(current.name))
                if sha not in seen:
                    pending.append((current, sha))
                    seen.add(sha)
                else:
                    print("Уже учтён по SHA-256:", current.name, flush=True)
            if not pending and old:
                return dict(changed=False, **_summary(old))
            stage = Path(tmp)
            builder = Builder(stage/st.STROKES)
            if old:
                builder.copy_current(base, old)
            elif (base/st.STROKES).exists():
                for rows in pages_of(base/st.STROKES):
                    builder.add(rows, preserve=True)
            for current, sha in pending:
                print("Извлечение:", current.name, flush=True)
                info = notebook(current, sha, builder)
                print("Страниц", len(info["pages"]), "штрихов", info["strokes"],
                      "точек", info["points"], "предупреждения", info["warnings"], flush=True)
                _log(base, "parsed", filename=current.name, warnings=info["warnings"], sha256=sha)
            meta = builder.finalize(labels)
            names = [st.INDEX] if old and old["sha256"] == meta["sha256"] else [st.STROKES, st.INDEX]
            result = dict(changed=True, duplicate_pages=builder.skipped, **_summary(meta))
            _log(base, "validated", **result)
            st.commit(base, stage, names)
            return result
        except Exception as exc:
            _log(base, "error", filename=current.name if current else None, error=str(exc))
            raise


def _translate(a, translations):
    keys = [(a["document"], a["page"], i) for i in a["stroke_ids"]]
    result = [translations.get(k, k) for k in keys]
    if len({k[:2] for k in result}) != 1:
        raise ValueError("Штрихи фрагмента попали на разные страницы")
    return dict(a, document=result[0][0], page=result[0][1],
                stroke_ids=[k[2] for k in result])


def _merge_records(old, current, translations):
    def group(a):
        return a["document"], a["page"], tuple(sorted(a["stroke_ids"])), a.get("level","fragment")
    merged = list(old)
    groups = {group(a):a for a in old}
    for record in current:
        row = _translate(record, translations)
        prior = groups.get(group(row))
        if prior is not None:
            if row == prior:
                continue
            if row.get("source") == "starter_review_v1" and not row.get("verified"):
                # This proposed draft is superseded by a real existing label.
                continue
            if row["label"] != prior["label"]:
                raise ValueError(f'Конфликт меток {group(row)}. Оба исходных файла сохранены.')
            if prior.get("verified") and not row.get("verified"):
                continue
            if row.get("verified") and not prior.get("verified"):
                groups[group(row)] = merged[merged.index(prior)] = dict(prior, **row)
            # Same label and same status: keep the original historical fields.
            continue
        merged.append(row)
        groups[group(row)] = row
    return merged


def import_old(folder, apply=False, base=None):
    """Treat the historical dataset as canonical. Never write into its directory."""
    base = st.DS if base is None else Path(base)
    folder = Path(folder).expanduser().resolve(strict=True)
    if not (folder/st.STROKES).is_file() and (folder/"dataset"/st.STROKES).is_file():
        folder = folder/"dataset"
    if folder == base.resolve() or ((base/st.STROKES).exists() and
            (folder/st.STROKES).is_file() and (base/st.STROKES).samefile(folder/st.STROKES)):
        raise ValueError("Для импорта укажите другую, старую папку")
    with st.locked(base), tempfile.TemporaryDirectory(dir=base) as tmp:
        st.ready(base)
        st.ready(folder)
        try:
            def fingerprints():
                return tuple(st.digest(folder/name) if (folder/name).is_file() else None
                             for name in (st.STROKES,st.ANN,st.INDEX))
            expected = fingerprints()
            source_meta = st.index(folder)
            staged = Path(tmp)
            builder = Builder(staged/st.STROKES)
            old_labels, here = st.read_annotations(folder/st.ANN), st.read_annotations(base/st.ANN)
            meta = st.index(base)
            if meta:
                builder.sources = list(meta["sources"])
                builder.related.update(map(tuple,meta.get("related_documents",[])))
            if source_meta:
                builder.related.update(map(tuple,source_meta.get("related_documents",[])))
            # Copy all old keys, even when two historical pages were already identical.
            # Do not silently invalidate previous annotations.
            duplicates = []
            for rows in pages_of(folder/st.STROKES):
                if rows[0]["document"].startswith("SYNTHETIC_"):
                    raise ValueError("Тестовый набор нельзя импортировать в личную коллекцию.")
                builder.add(rows, preserve=True)
                entry = builder.pages[-1]
                ref = builder.by_geometry[entry["geometry"]]
                if ref is not entry:
                    duplicates.append([entry["document"], entry["page"], ref["document"], ref["page"]])
                    if ref["document"] != entry["document"]:
                        builder.related.add(tuple(sorted((entry["document"],ref["document"]))))
            historical = st.indexed_keys({"pages":builder.pages})
            st.validate_links(old_labels, historical)
            translations, current_keys = {}, set()
            if (base/st.STROKES).exists():
                for rows in pages_of(base/st.STROKES):
                    current_keys.update(st.key(s) for s in rows)
                    translations.update(builder.add(rows))
            st.validate_links(here, current_keys)
            combined = _merge_records(old_labels, here, translations)
            new = builder.finalize(combined)
            st.ready(folder)
            if fingerprints() != expected:
                raise ValueError("Во время импорта изменился старый датасет. Повторите с неподвижной копией.")
            fields = []
            if not meta or meta["sha256"] != new["sha256"]:
                fields.extend((st.STROKES, st.INDEX))
            elif meta != new:
                fields.append(st.INDEX)
            if here != combined:
                st.write_labels(staged/st.ANN, combined)
                fields.append(st.ANN)
            result = dict(mode="apply" if apply else "dry-run", changed=bool(fields) and apply,
                          files_to_update=fields, old_strokes=len(historical), old_labels=len(old_labels),
                          merged_labels=len(combined), historical_repeats=duplicates,
                          duplicate_pages=builder.skipped, scales_restored=len(builder.scales),
                          **_summary(new))
            if apply and fields:
                _log(base, "import_checked", **result)
                result["snapshot"] = st.commit(base, staged, fields)
            return result
        except Exception as exc:
            _log(base, "import_error", error=str(exc))
            raise


def reindex(base=None):
    """Explicit repair for a standalone old file; never trust a stale source registry."""
    base = st.DS if base is None else Path(base)
    with st.locked(base), tempfile.TemporaryDirectory(dir=base) as tmp:
        st.ready(base)
        stage = Path(tmp)
        builder = Builder(stage/st.STROKES)
        for rows in pages_of(base/st.STROKES):
            builder.add(rows, preserve=True)
        meta = builder.finalize(st.read_annotations(base/st.ANN))
        st.commit(base,stage,[st.STROKES,st.INDEX])
        return _summary(meta)
