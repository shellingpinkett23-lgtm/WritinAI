from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import demo
from hw.ml import OUTPUT


class DemoTests(unittest.TestCase):
    def test_default_and_explicit_output(self):
        with patch.object(demo, "demo") as run:
            demo.main([])
            run.assert_called_once_with(OUTPUT/"demo")
            demo.main(["--out-dir", "результат"])
            run.assert_called_with(Path("результат"))

    def test_second_run_preserves_first(self):
        with tempfile.TemporaryDirectory(prefix="Два запуска ") as tmp, redirect_stdout(io.StringIO()):
            out = Path(tmp)/"demo"
            first = demo.demo(out, epochs=1)
            saved = {p.name: p.read_bytes() for p in first.iterdir()}
            self.assertEqual(set(saved), {"generated.svg", "generated.json", "comparison.svg", "metrics.json"})
            second = demo.demo(out, epochs=1)
            self.assertNotEqual(first, second)
            self.assertEqual(set(out.iterdir()), {first, second})
            self.assertEqual(saved, {p.name: p.read_bytes() for p in first.iterdir()})
            for folder in (first, second):
                self.assertEqual({p.name for p in folder.iterdir()}, set(saved))
                data = json.loads((folder/"generated.json").read_text(encoding="utf-8"))
                self.assertEqual(data["text"], "LiT TiL")
                self.assertEqual("".join(g["char"] for g in data["glyphs"]), "LiTTiL")
                self.assertEqual([g["index"] for g in data["glyphs"]], [0, 1, 2, 4, 5, 6])
                svg = ET.parse(folder/"generated.svg")
                self.assertEqual(len(svg.findall(".//{*}circle")), data["text"].count("i"))
                ET.parse(folder/"comparison.svg")
                metrics = json.loads((folder/"metrics.json").read_text(encoding="utf-8"))
                self.assertEqual((metrics["mode"], metrics["total"]), ("by_document", 9))

    def test_interrupted_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with patch.object(demo, "evaluate", side_effect=OSError("ошибка записи")):
                with self.assertRaisesRegex(OSError, "ошибка записи"):
                    demo.demo(out, epochs=1)
            self.assertEqual(list(out.iterdir()), [])
