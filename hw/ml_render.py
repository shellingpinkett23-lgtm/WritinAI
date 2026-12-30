"""Generate editable pen paths and a held-out comparison sheet without network calls."""
import html
import json
import math
import random
from pathlib import Path

import torch

from .ml import (CHECKPOINTS, OUTPUT, PREPARED, CharDataset, epoch, load_checkpoint, phases,
                 read_manifest)


@torch.no_grad()
def sample(model, state, char, rng, temperature):
    """Sample lengths from the training inventory and coordinates from a smooth Gaussian field."""
    shapes = state["shapes"][char]
    lengths = (rng.choices([seq for seq, n in shapes], weights=[n for seq, n in shapes])[0]
               if temperature else shapes[0][0])
    x, w, logs = model(torch.tensor([state["vocab"].index(char)]), phases(lengths).unsqueeze(0))
    x, w, std = x[0], w[0].exp(), logs[0].exp()
    result = []
    offset = 0
    for length in lengths:
        t = torch.linspace(0, math.pi, length)
        # Shared low-frequency noise within each stroke avoids independent pixel jitter.
        basis = torch.stack([t.sin(), t.cos(), (2*t).sin(), (2*t).cos()], 1) / math.sqrt(2)
        noise = basis @ torch.tensor([[rng.gauss(0, 1), rng.gauss(0, 1)] for _ in range(4)])
        sl = slice(offset, offset+length)
        xy = x[sl] + temperature * noise * std[sl]
        result.append(torch.cat([xy, w[sl, None].clamp(.004, .18)], dim=1).tolist())
        offset += length
    return result


def move(strokes, dx, dy, size):
    return [[[dx+size*x, dy+size*y, size*w] for x, y, w in s] for s in strokes]


def draw(strokes, ink="#172e4f"):
    yield f'<g stroke="{ink}" stroke-linecap="round" fill="none">'
    for stroke in strokes:
        if len(stroke) == 1:
            x, y, w = stroke[0]
            yield f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{max(w/2, .4):.3f}" fill="{ink}" stroke="none"/>'
        for a, b in zip(stroke, stroke[1:]):
            w = max(.5, (a[2]+b[2])/2)
            yield f'<path d="M{a[0]:.3f} {a[1]:.3f}L{b[0]:.3f} {b[1]:.3f}" stroke-width="{w:.3f}"/>'
    yield '</g>'


def text(x, y, value, size=14):
    return (f'<text x="{x}" y="{y}" font-family="Segoe UI, sans-serif" font-size="{size}" '
            f'fill="#234563">{html.escape(value)}</text>')


def new_pair(svg, svg_text, metadata, data):
    """Exclusive creation protects existing SVG, editable JSON and project files."""
    svg.parent.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        for path, content in ((metadata, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n"),
                              (svg, svg_text)):
            with path.open("x", encoding="utf-8", newline="\n") as f:
                created.append(path)
                f.write(content)
    except BaseException as exc:
        for path in created:
            path.unlink(missing_ok=True)
        if isinstance(exc, FileExistsError):
            raise ValueError(f"Файл уже существует: {exc.filename}. Укажите новый --output или --out-dir.") from exc
        raise


def export(title, width, height, body, synthetic):
    banner = 36 if synthetic else 0
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height+banner}" '
             f'viewBox="0 0 {width} {height+banner}">', f"<title>{html.escape(title)}</title>",
             '<rect width="100%" height="100%" fill="white"/>']
    if banner:
        parts.append(text(12, 24, "Искусственные данные"))
    parts.extend([f'<g transform="translate(0 {banner})">', *body, '</g>', '</svg>'])
    return "\n".join(parts)+"\n"


def generate(value, checkpoint=CHECKPOINTS/"last.pt", output=OUTPUT/"generated.svg",
             seed=42, temperature=.18):
    output = Path(output)
    if output.suffix.lower() != ".svg":
        raise ValueError("Для --output укажите файл с расширением .svg.")
    if not value.strip() or len(value) > 256 or not 0 <= temperature <= 1:
        raise ValueError("Нужны 1–256 знаков с непустым текстом и температура от 0 до 1.")
    model, state = load_checkpoint(checkpoint)
    missing = set(value) - set(state["vocab"]) - {" ", "\n"}
    if missing:
        raise ValueError(f"В train нет символов {sorted(missing)!r}. Алфавит: {state['vocab']}")
    if value.count("\n") > 12:
        raise ValueError("Разбейте длинный текст на части.")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    rng, glyphs, body = random.Random(seed), [], []
    x, y, width = 24, 58, 240
    for idx, char in enumerate(value):
        if char == "\n":
            x, y = 24, y+118
        elif char == " ":
            x += 38
        else:
            strokes = sample(model, state, char, rng, temperature)
            xs = [p[0] for s in strokes for p in s]
            ys = [p[1] for s in strokes for p in s]
            size = 76 / max(1., max(ys)-min(ys), max(xs)-min(xs))
            paths = move(strokes, x-size*min(xs), y-size*(min(ys)+max(ys))/2, size)
            glyphs.append({"index": idx, "char": char, "strokes": paths})
            body += [f'<g id="glyph-{idx}">', *draw(paths), '</g>']
            x += (max(xs)-min(xs))*size+18
        width = max(width, math.ceil(x)+24)
    result = {"synthetic": state["synthetic"], "text": value, "epoch": state["epoch"],
              "seed": seed, "temperature": temperature, "units": "svg_px",
              "glyphs": glyphs, "canvas": [width, y+58]}
    svg = export(value, width, y+58, body, state["synthetic"])
    new_pair(output, svg, output.with_suffix(".json"), result)
    return result


def paths(row):
    strokes, cur = [], []
    for x, y, w, pen in row["xyws"]:
        cur.append([x, y, w])
        if pen:
            strokes.append(cur)
            cur = []
    return strokes


def sketch(strokes, n=32):
    """Binary centerline image after uniform normalization for coarse shape diagnostics."""
    cells = set()
    for s in strokes:
        for i, (x, y, _) in enumerate(s):
            px, py, _ = s[max(i-1, 0)]
            k = 1+int(n*max(abs(px-x), abs(py-y)))
            for j in range(k+1):
                u, v = round(n*(.5+x+(px-x)*j/k)), round(n*(.5+y+(py-y)*j/k))
                cells.update((u+a, v+b) for a,b in [(0,0), (1,0), (-1,0), (0,1), (0,-1)])
    return cells


def iou(a, b):
    return len(a & b) / max(len(a | b), 1)


def evaluate(prepared=PREPARED, checkpoint=CHECKPOINTS/"last.pt", split="test", out=OUTPUT):
    if split not in ("val", "test"):
        raise ValueError("Нужна выборка val или test.")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    prepared, out = Path(prepared), Path(out)
    model, state = load_checkpoint(checkpoint)
    m, fingerprint = read_manifest(prepared)
    if state["manifest_sha256"] != fingerprint:
        raise ValueError("Выборки и веса из разных запусков.")
    ds = CharDataset(prepared/f"{split}.jsonl", state["vocab"])
    total = sum(m["counts"][split].values())
    if not len(ds):
        raise ValueError(f"В {split} нет подходящих меток. Всего {total}, неизвестные {dict(ds.oov)}.")
    metrics = {"split": split, "synthetic": state["synthetic"], "mode": m["mode"],
               "epoch": state["epoch"], "total": total, "coverage": len(ds)/total,
               "oov": dict(ds.oov), "given_true_lengths": epoch(model, ds, 16, "cpu")}
    # Free generation uses training topology only. Compare against unseen normalized paths.
    rng, panel, overlap, diversity, count_agree = random.Random(42), {}, [], [], []
    for i in range(len(ds)):
        row = ds[i]["row"]
        char, original = row["label"], paths(row)
        a = sample(model, state, char, rng, .18)
        b = sample(model, state, char, rng, .18)
        sa, sb, ref = sketch(a), sketch(b), sketch(original)
        overlap.append(iou(sa, ref))
        diversity.append(1-iou(sa, sb))
        count_agree.append(len(a) == len(original))
        if char not in panel and len(panel) < 24:
            panel[char] = (original, a, b)
    metrics["free_generation"] = {"reference_iou": sum(overlap)/len(ds),
                                  "pair_distance": sum(diversity)/len(ds),
                                  "stroke_count_match": sum(count_agree)/len(ds), "seed": 42,
                                  "temperature": .18}
    # Sanity-check generated forms against one unseen reference per displayed class.
    # This is not OCR. The panel may be a small, biased subset of the alphabet.
    if len(panel) > 1:
        refs = {c: sketch(items[0]) for c, items in panel.items()}
        matches = {}
        for c, items in panel.items():
            shape = sketch(items[1])
            scores = {k: iou(shape, ref) for k, ref in refs.items()}
            winners = [k for k in scores if scores[k] == max(scores.values())]
            matches[c] = winners[0] if len(winners) == 1 else None
        metrics["panel_nearest_shape"] = matches
    body = [text(22, 32, f"{split}  /  эпоха {state['epoch']}", 16),
            text(180, 32, "Образец"), text(343, 32, "Вариант 1"), text(508, 32, "Вариант 2")]
    for j, (label, items) in enumerate(panel.items()):
        y = 106 + 114*j
        body.append(f'<path d="M20 {y-57}H625" stroke="#d6e0e7"/>')
        body.append(text(60, y+8, label, 26))
        for k, item in enumerate(items):
            body.extend(draw(move(item, 212+164*k, y, 78), "#455e76" if k == 0 else "#125947"))
    svg = export(split, 646, 62+114*len(panel), body, state["synthetic"])
    new_pair(out/"comparison.svg", svg, out/"metrics.json", metrics)
    return metrics
