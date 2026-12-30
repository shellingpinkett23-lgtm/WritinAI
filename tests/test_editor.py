"""Локальная тестовая папка с тремя искусственными штрихами на каждой странице."""
import gzip
import json
from http.client import HTTPConnection
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

from hw import store
from hw.editor import Editor, create_server


class EditorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "Копия (1)"
        ds = root / "dataset"
        ds.mkdir(parents=True)
        for key, path in [("ROOT", root), ("DS", ds)]:
            p = patch.object(store, key, path)
            p.start()
            self.addCleanup(p.stop)
        self.doc = "Тест (1).goodnotes"
        self.key = {"document": self.doc, "page": 2}
        with gzip.open(ds / store.STROKES, "wt", encoding="utf-8") as f:
            for page in [2, 4]:
                for sid, pts in [(10, [[3, 5, 1], [3, 11, 1]]), (11, [[3, 2, 1]]), (35, [[18, 11, 1]])]:
                    row = dict(document=self.doc, page=page, stroke_id=sid, points=pts, kind="pen", color=[0, 0, 0, 1])
                    f.write(store.dumps(row) + "\n")
        self.ed = Editor()

    def post(self, route="/save", **changes):
        request = dict(self.key, label="i", level="char", verified=False,
                       stroke_ids=[11, 10], version=self.ed.version)
        request.update(changes)
        return self.ed.request(route, request)

    def test_suggestions_do_not_save(self):
        data = self.post("/page")
        self.assertTrue(data["suggestions"])
        self.assertTrue(all(not s["verified"] and s["label"] is None for s in data["suggestions"]))
        self.assertFalse((store.DS / store.ANN).exists())
        self.assertEqual(self.ed.page, 2)
        with self.assertRaises(ValueError):
            Editor(page=1)

    def test_draft_edit_confirm_delete_undo_across_pages(self):
        self.post()
        row = store.read_annotations()[0]
        self.assertEqual(row["stroke_ids"], [10, 11])
        self.assertEqual(row["bbox"], [3, 2, 3, 11])
        self.assertFalse(row["verified"])
        self.post(index=0, verified=True, label="і")
        self.assertTrue(Editor().records[0]["verified"])
        self.post("/delete", index=0)
        self.assertEqual(store.read_annotations(), [])
        result = self.post("/undo", page=4)
        self.assertEqual(result["page"], 2)
        self.assertEqual(store.read_annotations()[0]["label"], "і")
        self.post("/undo")
        self.assertEqual(store.read_annotations(), [row])
        self.post("/undo")
        self.assertEqual(store.read_annotations(), [])

    def test_parent_alignment_is_explicit(self):
        original = self.post(level="word", label="слово", stroke_ids=[10, 11, 35])["records"][0]
        self.assertEqual(original["level"], "word")
        self.assertEqual(len(store.read_annotations()), 1)
        self.post(parent=0, verified=True)
        self.assertEqual(len(store.read_annotations()), 2)
        for invalid in [dict(parent=1, stroke_ids=[35]), dict(parent=0, level="line"),
                        dict(verified=True, stroke_ids=[11]), dict(index=1, page=4)]:
            with self.assertRaises(ValueError):
                self.post(**invalid)
        self.post(parent=0, verified=True, stroke_ids=[35], label=".")
        self.assertEqual(len(store.read_annotations()), 3)
        self.assertEqual(store.read_annotations()[0]["label"], "слово")

    def test_legacy_and_lost_updates(self):
        legacy = dict(self.key, stroke_ids=[10, 11], label="i", bbox=[2, 1, 5, 12], tag="old")
        store.write_labels(store.DS / store.ANN, [legacy])
        with self.assertRaises(ValueError):
            self.post()
        self.assertFalse(self.ed.history)
        self.post("/init")
        self.post(index=0, verified=True)
        self.assertEqual(store.read_annotations()[0]["tag"], "old")
        with self.assertRaises(ValueError):
            self.post("/delete", index=0, version=0)
        self.post("/undo")
        self.assertEqual(store.read_annotations(), [legacy])
        with (store.DS / store.STROKES).open("ab") as f:
            f.write(b"changed")
        with self.assertRaises(ValueError):
            self.post("/delete", index=0)

    def test_invalid_input_never_commits(self):
        self.post(level="formula", label=r"\frac{a}{b}")
        for invalid in (dict(stroke_ids=[]), dict(stroke_ids=[35, 35]), dict(stroke_ids=[100]),
                        dict(parent=0, stroke_ids=[35]), dict(index=True), dict(label=""),
                        dict(label="abc"), dict(verified="yes"), dict(page=3)):
            with self.assertRaises(ValueError):
                self.post(**invalid)
        self.assertEqual(self.ed.version, 1)
        self.assertEqual(len(store.read_annotations()), 1)

    def test_loopback_requires_token_host_and_origin(self):
        server, url = create_server(self.ed)
        with server:
            self.assertEqual(server.server_address[0], "127.0.0.1")
            u = urlsplit(url)
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .025}, daemon=True)
            thread.start()
            try:
                def query(method, path, body=b"{}", **changes):
                    headers = {"Host": u.netloc, "Origin": "http://" + u.netloc,
                               "X-Editor-Key": u.path[1:], "Content-Type": "application/json"}
                    headers.update(changes)
                    c = HTTPConnection(u.hostname, u.port, timeout=4)
                    try:
                        c.request(method, path, body, headers)
                        response = c.getresponse()
                        return response.status, response.read()
                    finally:
                        c.close()

                self.assertEqual(query("GET", "/")[0], 403)
                self.assertEqual(query("GET", u.path)[0], 200)
                status, data = query("POST", "/init")
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(data)["document"], self.doc)
                for key in ("Host", "Origin", "X-Editor-Key", "Content-Type"):
                    self.assertEqual(query("POST", "/init", **{key: "invalid"})[0], 403)
                scope = json.dumps(self.key).encode()
                status, page = query("POST", "/page", scope)
                self.assertEqual(status, 200)
                before = json.loads(page)
                save = json.dumps(dict(self.key, label="i", level="char", verified=True,
                                       stroke_ids=[10, 11], version=before["version"])).encode()
                self.assertEqual(query("POST", "/save", save, **{"X-Editor-Key": "invalid"})[0], 403)
                self.assertEqual(query("POST", "/save", b'{"version":')[0], 400)
                self.assertFalse((store.DS / store.ANN).exists())
                status, data = query("POST", "/save", save)
                self.assertEqual(status, 200)
                saved, = store.read_annotations()
                self.assertEqual((saved["label"], saved["stroke_ids"]), ("i", [10, 11]))
                self.assertTrue(saved["verified"])
                undo = json.dumps(dict(self.key, version=json.loads(data)["version"])).encode()
                status, data = query("POST", "/undo", undo)
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(data)["records"], before["records"])
                self.assertEqual(store.read_annotations(), [])
            finally:
                server.shutdown()
                thread.join(timeout=3)
