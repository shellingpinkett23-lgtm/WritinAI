"""All training fixtures below are isolated synthetic data, never user notes."""
import gzip
import json
import tempfile
import unittest
from pathlib import Path

import torch

from hw.ml import (DOWN, END, UP, CharDataset, check_checkpoint, collate_fn, decode, encode,
                   prepare, read_manifest, split_pages, train)
from hw.ml_render import generate
from hw.synthetic import fixture
from smoke_ml import smoke


class Trajectories(unittest.TestCase):
    def test_roundtrip(self):
        strokes = [{"points": [[.5, 7, .35], [22., -3., .15]], "page_scale": .545},
                   {"points": [[-3., 1., 0.]]}]
        data = encode(strokes)
        self.assertEqual([p[3] for p in data["xyws"]], [DOWN, UP, END])
        self.assertEqual(data["lengths"], [2, 1])
        for before, after in zip(strokes, decode(data), strict=True):
            for a, b in zip(before["points"], after, strict=True):
                for x, y in zip(a, b, strict=True):
                    self.assertAlmostEqual(x, y, places=12)
        data["xyws"][0][3] = END
        with self.assertRaises(ValueError):
            decode(data)

    def test_dot_and_invalid(self):
        dot = [[123, 123, 1.25]]
        self.assertEqual(decode(encode([{"points": dot}])), [dot])
        for bad in ([], [{"points": []}], [{"points": [[0, 0, -1]]}]):
            with self.assertRaises(ValueError):
                encode(bad)

    def test_splits(self):
        for count in range(1, 8):
            pages = {str(k): {1, 2, 4} for k in range(count)}
            mode, splits = split_pages(pages)
            self.assertEqual(len(splits), count*3)
            if count > 2:
                self.assertEqual(mode, "by_document")
                self.assertEqual(set(splits.values()), {"train", "val", "test"})
                for d in pages:
                    self.assertEqual(len({splits[d, p] for p in pages[d]}), 1)
            else:
                self.assertEqual(splits["0", 1], "train")
                self.assertEqual(splits["0", 4], "val")
                if count == 2:
                    self.assertEqual(splits["1", 1], "test")
        self.assertEqual(split_pages({"a": [1], "b": [1]}, "b")[1]["b", 1], "train")


class TinyRun(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="Тест ML ")
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.source = self.base/"synthetic"
        self.prepared = self.base/"prepared"

    def test_mask_oov_and_shapes(self):
        fixture(self.source)
        prepare(self.source, self.prepared, synthetic=True)
        ds = CharDataset(self.prepared/"train.jsonl", ["L", "i"])
        self.assertEqual(ds.oov, {"T": 12})
        self.assertEqual(len(ds), 24)
        b = collate_fn([ds[0], ds[1]])
        self.assertEqual(b["target"].shape[:2], b["mask"].shape)
        self.assertEqual(b["mask"].sum(), len(ds[0]["pen"])+len(ds[1]["pen"]))
        self.assertTrue((b["pen"][~b["mask"]] == -1).all())
        self.assertEqual((b["pen"] == END).sum(), 2)
        with (self.prepared/"val.jsonl").open("a") as f:
            f.write(" ")
        with self.assertRaisesRegex(ValueError, "выборки"):
            read_manifest(self.prepared)

    def test_reject_duplicates_and_unverified(self):
        fixture(self.source)
        ann = self.source/"annotations.jsonl"
        example = json.loads(ann.read_text(encoding="utf-8").splitlines()[0])
        for update in ({"verified": False}, {"level": "word"}, {"level": "formula"}):
            ann.write_text(json.dumps(dict(example, **update)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Нет подтверждённых"):
                prepare(self.source, self.prepared)
        ann.write_text((json.dumps(example)+"\n")*2, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "повторно"):
            prepare(self.source, self.prepared)
        ann.write_text(json.dumps(dict(example, stroke_ids=[99999])), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Отсутствует"):
            prepare(self.source, self.prepared)

    def test_detect_duplicate_geometry(self):
        fixture(self.source)
        path = self.source/"strokes.jsonl.gz"
        rows = [json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()]
        same = [dict(x, document="SYNTHETIC_9", stroke_id=1000+x["stroke_id"])
                for x in reversed(rows) if x["document"] == "SYNTHETIC_0"]
        path.write_bytes(gzip.compress(b"\n".join(json.dumps(s).encode() for s in rows+same)))
        with self.assertRaisesRegex(ValueError, "Дубли"):
            prepare(self.source, self.prepared, synthetic=True)

    def test_generation_length_limits(self):
        fixture(self.source)
        prepare(self.source, self.prepared, synthetic=True)
        train(self.prepared, self.base/"run", epochs=1, verbose=False)
        checkpoint = self.base/"run"/"last.pt"
        for size in (1, 256):
            with self.subTest(size=size):
                result = generate("L"*size, checkpoint, self.base/f"text-{size}.svg")
                self.assertEqual(len(result["glyphs"]), size)
        for value in ("", "  ", "L"*257):
            with self.subTest(size=len(value)):
                output = self.base/"invalid.svg"
                with self.assertRaisesRegex(ValueError, "1–256"):
                    generate(value, checkpoint, output)
                self.assertFalse(output.exists())
                self.assertFalse(output.with_suffix(".json").exists())

    def test_synthetic_train_resume_svg(self):
        result = smoke(self.base, epochs=1)
        self.assertEqual(result["checkpoint"]["epoch"], 2)
        self.assertEqual(result["test"]["coverage"], 1.)
        self.assertTrue(result["synthetic"])
        checkpoint = self.base/"checkpoints"/"last.pt"
        self.assertTrue(check_checkpoint(checkpoint)["synthetic"])
        path = self.base/"demo.svg"
        with self.assertRaisesRegex(ValueError, "Алфавит"):
            generate("неизвестно", checkpoint, path)
        self.assertFalse(path.exists())
        a = generate("T i\nL", checkpoint, path, seed=7)
        with self.assertRaisesRegex(ValueError, "уже существует"):
            generate("L", checkpoint, path)
        self.assertEqual(json.loads(path.with_suffix(".json").read_text(encoding="utf-8")), a)
        b = generate("T i\nL", checkpoint, self.base/"demo2.svg", seed=7)
        self.assertEqual(a["glyphs"], b["glyphs"])
        self.assertEqual([g["index"] for g in a["glyphs"]], [0,2,4])
        self.assertEqual([len(g["strokes"]) for g in a["glyphs"]], [2,2,1])
        c = generate("T i\nL", checkpoint, self.base/"demo3.svg", seed=8)
        self.assertNotEqual(c["glyphs"], a["glyphs"])
        with self.assertRaisesRegex(ValueError, "сохранённый"):
            train(self.prepared, self.base/"checkpoints", epochs=1)
        manifest = self.prepared/"manifest.json"
        manifest.write_text(manifest.read_text(encoding="utf-8")+" ", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "изменилась"):
            train(self.prepared, self.base/"checkpoints", epochs=1, resume=checkpoint)
        torch.save({"schema": "unknown"}, self.base/"bad.pt")
        with self.assertRaises(ValueError):
            check_checkpoint(self.base/"bad.pt")
