"""Искусственные штрихи для редактора, демо и тестов."""
import gzip
from pathlib import Path
import random

from .store import dumps, write_labels


def fixture(folder, verified=True):
    """Known artificial L, T, i with deliberately variable lengths and pen states."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    rng = random.Random(37)
    shapes = {"L": [[(0, 0), (0, 1), (.68, 1)]],
              "T": [[(0, 0), (1, 0)], [(.5, 0), (.5, 1)]],
              "i": [[(.5, .28), (.5, 1)], [(.5, 0)]]}
    labels, lines = [], []
    for doc, repetitions in enumerate([12, 3, 3]):
        sid = 0
        for rep in range(repetitions):
            for col, (label, strokes) in enumerate(shapes.items()):
                x0, y0 = col*28, rep*28
                base = {"document": f"SYNTHETIC_{doc}", "page": 1}
                ids = []
                for polygon in strokes:
                    sid += 1
                    ids.append(sid)
                    p = [polygon[0]]
                    for a, b in zip(polygon, polygon[1:]):
                        n = rng.randint(8, 10)
                        p.extend((a[0]+(b[0]-a[0])*i/n, a[1]+(b[1]-a[1])*i/n) for i in range(1, n+1))
                    points = [[x0+20*x+rng.uniform(-.1, .1), y0+20*y+rng.uniform(-.1, .1), 1.1] for x,y in p]
                    lines.append(dumps(dict(base, stroke_id=sid, points=points, color=[0.,0.,0.],
                                            kind="pen", page_scale=1.)))
                labels.append(dict(base, stroke_ids=ids, label=label, verified=verified, level="char",
                                   bbox=[x0-1, y0-1, x0+21, y0+21]))
    (folder/"strokes.jsonl.gz").write_bytes(gzip.compress(("\n".join(lines)+"\n").encode(), mtime=0))
    write_labels(folder/"annotations.jsonl", labels)


def check_split(manifest):
    expected = {"train": 12, "val": 3, "test": 3}
    pages = [[f"SYNTHETIC_{i}", 1, name] for i, name in enumerate(expected)]
    counts = {name: dict.fromkeys("LTi", n) for name, n in expected.items()}
    if (not manifest["synthetic"] or manifest["mode"] != "by_document"
            or manifest["pages"] != pages or manifest["counts"] != counts):
        raise ValueError("Ожидались три отдельных документа и 36/9/9 символов.")
