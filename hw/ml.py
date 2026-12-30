"""Small conditional trajectory decoder, data preparation and training (CPU by default)."""
import hashlib
import json
import math
import os
import struct
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .store import index, iter_strokes, locked, read_annotations, ready

ROOT = Path(__file__).resolve().parents[1]
PREPARED = ROOT / "dataset" / "prepared"
CHECKPOINTS = ROOT / "checkpoints"
OUTPUT = ROOT / "output"
SCHEMA = "hw-char-gru/1"
LIMIT = 2048
SPLITS = ("train", "val", "test")
DOWN, UP, END = 0, 1, 2


def atomic(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)


def save_text(path, text):
    atomic(path, lambda f: f.write(text.encode("utf-8")))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def encode(strokes):
    """Preserve all points in source order. State describes what follows the point."""
    if not strokes or any(not s["points"] for s in strokes):
        raise ValueError("Нужны непустые штрихи.")
    pts = [p for s in strokes for p in s["points"]]
    if any(len(p) != 3 or not all(map(math.isfinite, p)) or p[2] < 0 for p in pts):
        raise ValueError("Некорректная точка или ширина пера.")
    x, y, _ = zip(*pts)
    cx, cy = (max(x) + min(x)) / 2, (max(y) + min(y)) / 2
    # Uniform scaling preserves aspect ratios. No page, time or pressure inference.
    scale = max(max(x) - min(x), max(y) - min(y), 1.0)
    lengths = [len(s["points"]) for s in strokes]
    width_factors = [s.get("page_scale") or 1.0 for s in strokes]
    if any(not math.isfinite(k) or k <= 0 for k in width_factors):
        raise ValueError("Некорректный масштаб страницы.")
    seq = []
    for s, k in zip(strokes, width_factors):
        for x, y, w in s["points"]:
            seq.append([(x - cx) / scale, (y - cy) / scale, w * k / scale, DOWN])
        seq[-1][3] = UP
    seq[-1][3] = END
    return {"xyws": seq, "origin": [cx, cy], "scale": scale,
            "width_factors": width_factors, "lengths": lengths}


def decode(sample):
    cx, cy = sample["origin"]
    scale = sample["scale"]
    strokes, current = [], []
    for i, (x, y, w, state) in enumerate(sample["xyws"]):
        if state not in (DOWN, UP, END) or (state == END) != (i == len(sample["xyws"]) - 1):
            raise ValueError("Нарушена последовательность состояний пера.")
        factor = sample["width_factors"][len(strokes)]
        current.append([x * scale + cx, y * scale + cy, w * scale / factor])
        if state in (UP, END):
            strokes.append(current)
            current = []
    if not strokes or list(map(len, strokes)) != sample["lengths"]:
        raise ValueError("Потеряны границы штрихов.")
    return strokes


def split_pages(pages, primary=None, related=()):
    """Choose splits from source inventory before looking at label frequencies."""
    docs = sorted(pages)
    if not docs:
        raise ValueError("Нет страниц.")
    if related:
        # A partial re-export can have a different name but share a page.
        # A component represents one source for the purpose of splitting.
        parents = {}
        def find(d):
            while d != parents.setdefault(d,d):
                d = parents[d]
            return d
        for a,b in related:
            i,j = find(a), find(b)
            parents[max(i,j)] = min(i,j)
        if primary is not None and primary not in pages:
            raise ValueError("Документ --primary не найден.")
        members = defaultdict(list)
        for d in docs:
            members[find(d)].extend((p,d) for p in pages[d])
        if len(members) < len(docs):
            grouped = {k:sorted(items) for k,items in members.items()}
            mode, allocation = split_pages(grouped,find(primary) if primary else None)
            return mode+"_grouped", {(d,p):part for (_, (p,d)),part in allocation.items()}
    if primary is not None:
        if primary not in pages:
            raise ValueError("Документ --primary не найден.")
        docs.remove(primary)
        docs.insert(0, primary)
    result = {}
    if len(docs) >= 3:
        n = max(1, len(docs) // 10)
        for i, doc in enumerate(docs):
            split = "train" if i < len(docs) - 2*n else "val" if i < len(docs) - n else "test"
            result.update({(doc, p): split for p in pages[doc]})
        return "by_document", result
    doc = docs[0]
    ordered = sorted(pages[doc])
    n = max(1, len(ordered) // 5) if len(ordered) > 1 else 0
    for i, p in enumerate(ordered):
        result[doc, p] = "train" if i < len(ordered)-n else "val"
    if len(docs) == 2:
        result.update({(docs[1], p): "test" for p in pages[docs[1]]})
    return "pages_plus_external" if len(docs) == 2 else "pages_only", result


def plan(source=ROOT/"dataset", primary=None):
    """Preview allocation before annotation. No labels are inspected."""
    source = Path(source)
    pages = defaultdict(set)
    meta = index(source)
    for row in (meta["pages"] if meta else iter_strokes(source/"strokes.jsonl.gz")):
        pages[row["document"]].add(row["page"])
    mode, split = split_pages(pages, primary, (meta or {}).get("related_documents",()))
    return {"mode": mode, **{name: {
        d: [p for p in sorted(pages[d]) if split[d,p] == name] for d in sorted(pages)
        if any(split[d,p] == name for p in pages[d])} for name in SPLITS}}


def prepare(source=ROOT/"dataset", out=PREPARED, primary=None, synthetic=False):
    source, out = Path(source), Path(out)
    if source.resolve() == out.resolve():
        raise ValueError("Для подготовленных выборок нужна отдельная папка.")
    if not source.is_dir():
        raise ValueError("Папка датасета не найдена.")
    with locked(source):
        ready(source)
        index(source)  # Reject stale stroke indexes if present.
        annotations = read_annotations(source/"annotations.jsonl")
        if not any(a.get("verified") is True and a.get("level") == "char" for a in annotations):
            raise ValueError("Нет подтверждённых отдельных символов. Сначала разметьте их в annotate.py.")
        with locked(out), tempfile.SpooledTemporaryFile(max_size=16*1024*1024, dir=out) as spool:
            prior = out/"manifest.json"
            if prior.exists() or any((out/f"{name}.jsonl").exists() for name in SPLITS):
                if not prior.is_file() or json.loads(prior.read_text(encoding="utf-8")).get("schema") != SCHEMA:
                    raise ValueError("Неизвестные файлы в папке выборок. Укажите новую --out-dir.")
            return _prepare(source, out, primary, synthetic, annotations, spool)


def _prepare(source, out, primary, synthetic, annotations, spool):
    active, wanted = [], set()
    for i, a in enumerate(annotations, 1):
        if a.get("verified") is not True or a.get("level") != "char":
            continue
        label = a["label"]
        if len(label) != 1 or not label.isprintable() or label.isspace():
            raise ValueError(f"Аннотация {i}: нужен один печатный символ.")
        keys = [(a["document"], a["page"], k) for k in a["stroke_ids"]]
        if not keys or len(set(keys)) != len(keys) or wanted.intersection(keys):
            raise ValueError(f"Аннотация {i}: пустой или повторно размеченный штрих.")
        wanted.update(keys)
        active.append((label, keys))
    pages, digests, selected = defaultdict(set), defaultdict(list), {}
    missing_width = 0
    for order, s in enumerate(iter_strokes(source/"strokes.jsonl.gz")):
        d, p = s["document"], s["page"]
        pages[d].add(p)
        key = (d, p, s["stroke_id"])
        # Ignore names, IDs, colour, pen width and paint-order permutations.
        line_hash = hashlib.sha256()
        for x, y, w in s["points"]:
            line_hash.update(struct.pack("<dd", round(float(x), 4), round(float(y), 4)))
        digests[d, p].append(line_hash.digest())
        if key in wanted:
            if key in selected:
                raise ValueError(f"Повторный ключ штриха {key}.")
            selected[key] = (order, spool.tell())
            spool.write((dump(s)+"\n").encode("utf-8"))
            missing_width += int(not s.get("page_scale"))
    if wanted - selected.keys():
        raise ValueError(f"Отсутствует штрих: {next(iter(wanted - selected.keys()))}")
    mode, split = split_pages(pages, primary, (index(source) or {}).get("related_documents",()))
    seen = {}
    if any(d.startswith("SYNTHETIC_") for d in pages) and not synthetic:
        raise ValueError("Обнаружены тестовые данные. Запускайте smoke_ml.py отдельно.")
    for page, fingerprints in digests.items():
        signature = hashlib.sha256(b"".join(sorted(fingerprints))).digest()
        prev = seen.setdefault(signature, page)
        if split[prev] != split[page]:
            raise ValueError(f"Дубли страниц в разных выборках: {prev} и {page}. Проверьте импорт.")
    counts = {name: Counter() for name in SPLITS}
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        temp = Path(temp)
        for name in SPLITS:
            with (temp/f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
                for label, keys in active:
                    doc, page, _ = keys[0]
                    if split[doc, page] != name:
                        continue
                    strokes, points = [], 0
                    for _, offset in sorted(selected[k] for k in keys):
                        spool.seek(offset)
                        s = json.loads(spool.readline())
                        points += len(s["points"])
                        if points > LIMIT:
                            raise ValueError(f"Более {LIMIT} точек в символе {keys[0]}. Проверьте выделение.")
                        strokes.append(s)
                    row = encode(strokes)
                    row.update(document=doc, page=page, stroke_ids=[s["stroke_id"] for s in strokes],
                               label=label)
                    f.write(dump(row) + "\n")
                    counts[name][label] += 1
        manifest = {"schema": SCHEMA, "synthetic": synthetic, "mode": mode, "counts": counts,
                    "ignored_annotations": len(annotations)-len(active), "unknown_scale_strokes": missing_width,
                    "pages": [[d, p, split[d, p]] for d, p in sorted(split)],
                    "project_source": source.resolve() == PREPARED.parent.resolve(),
                    "source_sha256": {file: sha(source/file) for file in ("strokes.jsonl.gz", "annotations.jsonl")},
                    "sha256": {name: sha(temp/f"{name}.jsonl") for name in SPLITS}}
        for name in SPLITS:
            os.replace(temp/f"{name}.jsonl", out/f"{name}.jsonl")
        # Commit manifest last. Interrupted replacement is caught by read_manifest.
        save_text(out/"manifest.json", dump(manifest)+"\n")
    return manifest


def read_manifest(folder):
    folder = Path(folder)
    m = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    if m["schema"] != SCHEMA or any(sha(folder/f"{n}.jsonl") != m["sha256"][n] for n in SPLITS):
        raise ValueError("Несовместимые или изменённые выборки. Повторите prepare.py.")
    if m["project_source"] and folder.resolve() == PREPARED.resolve():
        ready(PREPARED.parent)
        if any(sha(PREPARED.parent/file) != m["source_sha256"][file]
               for file in ("strokes.jsonl.gz", "annotations.jsonl")):
            raise ValueError("Текущая разметка или датасет изменились. Повторите prepare.py.")
    return m, sha(folder/"manifest.json")


def phases(lengths):
    """Explicit progression, topology and stroke-local position, without timestamps."""
    result = []
    total = sum(lengths)
    for k, length in enumerate(lengths):
        for i in range(length):
            t = i / max(1, length-1)
            result.append([len(result) / max(total-1, 1), t, k/max(1, len(lengths)-1),
                           math.log(len(lengths)), math.log(length)/5, float(i == 0),
                           float(i == length-1), math.sin(2*math.pi*t), math.cos(2*math.pi*t),
                           math.sin(4*math.pi*t), math.cos(4*math.pi*t)])
    return torch.tensor(result, dtype=torch.float32)


class CharDataset(Dataset):
    """Keep offsets, not full trajectories. Unknown held-out labels are counted separately."""
    def __init__(self, path, vocab):
        self.path = Path(path)
        self.ids = {label: i for i, label in enumerate(vocab)}
        self.offsets, self.oov = [], Counter()
        self.shapes = defaultdict(Counter)
        with self.path.open("rb") as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                row = json.loads(line)
                label = row["label"]
                if label not in self.ids:
                    self.oov[label] += 1
                    continue
                self.shapes[label][tuple(row["lengths"])] += 1
                self.offsets.append(offset)

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, idx):
        with self.path.open("rb") as f:
            f.seek(self.offsets[idx])
            row = json.loads(f.readline())
        seq = torch.tensor(row["xyws"], dtype=torch.float32)
        return {"label": self.ids[row["label"]], "phase": phases(row["lengths"]),
                "target": seq[:, :3], "pen": seq[:, 3].long(), "row": row}


def collate_fn(items):
    def pad(key, value=0):
        return pad_sequence([x[key] for x in items], batch_first=True, padding_value=value)
    pen = pad("pen", -1)
    return {"label": torch.tensor([x["label"] for x in items]), "phase": pad("phase"),
            "target": pad("target"), "pen": pen, "mask": pen != -1,
            "lengths": (pen != -1).sum(dim=1)}


class CharGRU(nn.Module):
    def __init__(self, num_chars):
        super().__init__()
        self.embedding = nn.Embedding(num_chars, 16)
        self.gru = nn.GRU(16 + 11, 64, batch_first=True)
        self.head = nn.Linear(64, 5)

    def forward(self, labels, phase):
        z = self.embedding(labels).unsqueeze(1).expand(-1, phase.size(1), -1)
        h, _ = self.gru(torch.cat((z, phase), -1))
        out = self.head(h)
        # Coordinate means, log width ratio, and axis-specific standard deviations.
        return out[..., :2], out[..., 2]-3, -2.65+1.25*torch.tanh(out[..., 3:])


def epoch(model, ds, batch, device, opt=None):
    model.train(opt is not None)
    if not ds:
        return None
    sums, points = [0.0]*3, 0
    for b in DataLoader(ds, batch_size=batch, shuffle=opt is not None, collate_fn=collate_fn):
        mask = b["mask"].to(device)
        y = b["target"].to(device)[mask]
        with torch.set_grad_enabled(opt is not None):
            xy, logw, logs = model(b["label"].to(device), b["phase"].to(device))
            error, logs = xy[mask]-y[:, :2], logs[mask]
            nll = (.5*(error*torch.exp(-logs)).square()+logs+.5*math.log(2*math.pi)).mean()
            width = (logw[mask] - y[:, 2].clamp_min(.001).log()).abs().mean()
            loss = nll + .25*width + 20*error.square().mean()
            if not torch.isfinite(loss):
                raise ValueError("Нечисловой loss. Проверьте масштаб и метки.")
            if opt is not None:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        for i, v in enumerate([loss, error.detach().square().mean(), width]):
            sums[i] += v.detach().item()*len(y)
        points += len(y)
    return {"loss": sums[0]/points, "rmse_xy": math.sqrt(sums[1]/points),
            "mae_log_width": sums[2]/points, "points": points, "examples": len(ds)}


def load_checkpoint(path):
    data = torch.load(path, weights_only=True, map_location="cpu")
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError("Неизвестный формат весов.")
    if not {"weights", "vocab", "shapes", "synthetic", "epoch", "manifest_sha256"} <= data.keys():
        raise ValueError("Неполный чекпойнт.")
    if type(data["synthetic"]) is not bool or type(data["epoch"]) is not int or data["epoch"] < 1:
        raise ValueError("Неверные метаданные чекпойнта.")
    vocab = data["vocab"]
    if (not vocab or len(set(vocab)) != len(vocab)
            or any(not isinstance(c, str) or len(c) != 1 for c in vocab)):
        raise ValueError("Неверный алфавит.")
    model = CharGRU(len(vocab))
    model.load_state_dict(data["weights"], strict=True)
    if not all(torch.isfinite(x).all() for x in model.parameters()):
        raise ValueError("Нечисловые веса.")
    for c in vocab:
        shapes = data["shapes"].get(c)
        if not shapes or any(type(n) is not int or n < 1 or not seq
                             or any(type(k) is not int or k <= 0 for k in seq)
                             or sum(seq) > LIMIT for seq, n in shapes):
            raise ValueError("Повреждены длины штрихов.")
    return model.eval(), data


def check_checkpoint(path):
    model, data = load_checkpoint(path)
    return {"schema": SCHEMA, "epoch": data["epoch"], "synthetic": data["synthetic"],
            "alphabet": "".join(data["vocab"]), "parameters": sum(p.numel() for p in model.parameters()),
            "manifest_sha256": data["manifest_sha256"]}


def train(prepared=PREPARED, run=CHECKPOINTS, epochs=30, batch=16, seed=42, device="cpu",
          resume=None, verbose=True):
    prepared, run = Path(prepared), Path(run)
    if prepared.resolve() == run.resolve():
        raise ValueError("Укажите отдельную папку --run-dir.")
    if not (prepared/"manifest.json").is_file():
        raise ValueError("Нет выборок. Разметьте символы и выполните prepare.py.")
    with locked(prepared), locked(run):
        return _train(prepared, run, epochs, batch, seed, device, resume, verbose)


def _train(prepared, run, epochs, batch, seed, device, resume, verbose):
    if not 1 <= batch <= 128 or epochs <= 0:
        raise ValueError("Нужны batch от 1 до 128 и положительное число эпох.")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Нет CUDA. Выберите --device cpu.")
    if device == "cpu":
        torch.set_num_threads(min(2, torch.get_num_threads()))
    manifest, fingerprint = read_manifest(prepared)
    if manifest["synthetic"] and run.resolve() == CHECKPOINTS.resolve():
        raise ValueError("Синтетические веса сохраняйте отдельно через --run-dir.")
    vocab = sorted(manifest["counts"]["train"])
    if not vocab:
        raise ValueError("Нет train-меток. Проверьте страницы в manifest.json или задайте --primary.")
    ds, val = [CharDataset(prepared/f"{n}.jsonl", vocab) for n in ("train", "val")]
    torch.manual_seed(seed)
    start, best = 0, math.inf
    if resume:
        model, state = load_checkpoint(resume)
        if state["manifest_sha256"] != fingerprint or vocab != state["vocab"]:
            raise ValueError("Выборка изменилась. Начните новый запуск с отдельным --run-dir.")
        start, best, seed = state["epoch"], state["best"], state["seed"]
        if (run/"last.pt").exists() and Path(resume).resolve() != (run/"last.pt").resolve():
            raise ValueError("В этой папке есть last.pt. Продолжайте его или выберите новый --run-dir.")
    else:
        model = CharGRU(len(vocab))
    if not resume or Path(resume).resolve() != (run/"last.pt").resolve():
        if any((run/n).exists() for n in ("last.pt", "best.pt", "metrics.jsonl")):
            raise ValueError("Есть сохранённый запуск. Используйте --resume или другой --run-dir.")
    run.mkdir(exist_ok=True, parents=True)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    if resume:
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
    shapes = {c: [(list(lengths), n) for lengths, n in counts.most_common()]
              for c, counts in ds.shapes.items()}
    for step in range(start+1, start+epochs+1):
        tr = epoch(model, ds, batch, device, opt)
        va = epoch(model, val, batch, device)
        metrics = {"epoch": step, "train": tr, "val": va, "val_oov": val.oov,
                   "synthetic": manifest["synthetic"]}
        if verbose:
            print(dump(metrics), flush=True)
        improved = va is not None and va["rmse_xy"] < best
        if improved:
            best = va["rmse_xy"]
        state = {"schema": SCHEMA, "synthetic": manifest["synthetic"], "vocab": vocab,
                 "epoch": step, "best": best, "seed": seed, "rng": torch.get_rng_state(),
                 "manifest_sha256": fingerprint, "weights": model.state_dict(),
                 "shapes": shapes, "optimizer": opt.state_dict(), "metrics": metrics}
        if improved:
            atomic(run/"best.pt", lambda f: torch.save(state, f))
        atomic(run/"last.pt", lambda f: torch.save(state, f))
        with (run/"metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(dump(metrics)+"\n")
    return metrics
