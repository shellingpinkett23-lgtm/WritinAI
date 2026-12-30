from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from hw import diagnostics, store


class FirstRunTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        shutil.copyfile(store.ROOT/"requirements.txt", root/"requirements.txt")
        self.enterContext(patch.multiple(store, ROOT=root, DS=root/"dataset"))

    def test_clean_install_without_notebooks(self):
        result = diagnostics.doctor(full=True)
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["checks"]["archives"], 0)
        self.assertFalse(store.DS.exists())

    def test_incomplete_dataset_is_reported(self):
        store.DS.mkdir()
        (store.DS/store.ANN).write_text("", encoding="utf-8")
        result = diagnostics.doctor(full=True)
        self.assertFalse(result["ok"])
        self.assertIn(store.STROKES, " ".join(result["errors"]))
