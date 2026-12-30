"""Small artificial records in a disposable directory. No personal data used."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zipfile

from goodparse.goodnotes import Stroke, Page, GoodNotesDocument
from hw import store as s, ingest
from hw.render import render


def line(i=17,x=10,doc="Учебный (1).goodnotes",page=3):
    return dict(document=doc,page=page,stroke_id=i,kind="pen",color=[.25,.25,1,1],
                points=[[x,1,.5],[x+3,4,0]])


def ann(r, **extra):
    return dict(document=r["document"],page=r["page"],bbox=[1,1,15,6],
                stroke_ids=[r["stroke_id"]],label="A",**extra)


def write(path, records):
    path.mkdir(exist_ok=True,parents=True)
    with gzip.open(path/s.STROKES,"wt",encoding="utf-8") as f:
        for record in records:
            f.write(s.dumps(record)+"\n")


class StoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="Тест с пробелами (1)")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ds = self.root/"dataset"
        self.data = self.root/"data"
        self.old = self.root/"раньше"/"dataset"
        self.data.mkdir()
        patcher = patch.multiple(s,ROOT=self.root,DS=self.ds)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_parser_contract_and_skip_gaps(self):
        # Real classes. Mock only decoding, not the shape of the public interface.
        doc = GoodNotesDocument(pages=[Page(), Page(scale=.5,strokes=[
            Stroke(points=[]), Stroke(points=[(5,9,2)],color=(.1,.2,.3,.5))])])
        def parser(file):
            warnings.warn("bad item")
            return doc
        path = self.data/"Тест (1).goodnotes"
        with zipfile.ZipFile(path,"w") as f:
            f.writestr("notes/id",b"fixture")
        with patch("goodparse.goodnotes.parse_goodnotes",parser):
            first = ingest.extract()
            self.assertTrue(first["changed"])
            self.assertEqual(first["points"],1)
            row = s.load_page(path.name,2)[0]
            self.assertEqual(row["points"],[[2.5,4.5,2]])
            self.assertEqual(row["page_scale"],.5)
            self.assertEqual(row["color"],[.1,.2,.3,.5])
            self.assertEqual(row["stroke_id"],2)
            self.assertEqual(s.index()["sources"][0]["warnings"],{"bad item":1})
            self.assertEqual(s.choose_page(),(path.name,2))
            with self.assertRaises(ValueError):
                s.choose_page(page=1)
            path.rename(self.data/"Переименован.goodnotes")
            self.assertFalse(ingest.extract()["changed"])
            with zipfile.ZipFile(self.data/"Другой экспорт.goodnotes","w") as f:
                f.writestr("notes/id",b"other export")
            self.assertEqual(len(ingest.extract()["duplicate_pages"]),1)
            self.assertEqual(s.digest(self.ds/s.STROKES),first["sha256"])

    def test_reject_invalid_json_and_records(self):
        for updates in (dict(page=True),dict(stroke_id=0),dict(points=[]),dict(points=[[1,2,-1]]),
                        dict(points=[[1,2]]),dict(color=[255,0,0]),dict(page_scale=0)):
            write(self.ds,[dict(line(),**updates)])
            with self.assertRaises(ValueError):
                list(s.iter_strokes())
        with self.assertRaises(ValueError):
            s.validate_stroke(dict(line(),points=[[0,float("nan"),1]]))
        for rows in ([],[line(),line()]):
            write(self.ds,rows)
            with self.assertRaises(ValueError):
                list(s.iter_strokes())
        (self.ds/s.STROKES).write_bytes(b"broken")
        with self.assertRaises(ValueError):
            list(s.iter_strokes())

    def test_legacy_reindex_and_scale(self):
        rows = [line(),line(33,8),line(page=8),line(doc="Ещё")]
        write(self.ds,rows)
        a = ann(rows[0], note="старое поле")
        s.write_labels(self.ds/s.ANN,[a])
        ingest.reindex()
        self.assertEqual(list(s.iter_strokes()),rows)
        self.assertEqual(s.read_annotations(),[a])
        self.assertEqual(s.catalog()[rows[0]["document"]],[3,8])
        self.assertEqual(s.load_page(rows[0]["document"],3),rows[:2])
        with (self.ds/s.STROKES).open("ab") as f:
            f.write(b"oops")
        with self.assertRaisesRegex(ValueError,"Индекс"):
            s.index()

    def test_import_uses_old_ids_and_translates_new_labels(self):
        old = [line(22,20,"Старое",4),line(24,10,"Старое",4)]
        current = [line(),line(30,20),line(9,99,page=10)]
        write(self.old,old)
        write(self.ds,current)
        legacy = ann(old[0],note="оригинал")
        s.write_labels(self.old/s.ANN,[legacy])
        s.write_labels(self.ds/s.ANN,[ann(current[0],level="char",verified=False)])
        before = (self.ds/s.STROKES).read_bytes()
        original = (self.old/s.STROKES).read_bytes()
        plan = ingest.import_old(self.old.parent)
        self.assertEqual(plan["strokes"],3)
        self.assertEqual(before,(self.ds/s.STROKES).read_bytes())
        result = ingest.import_old(self.old,True)
        self.assertEqual((self.ds/"backups"/result["snapshot"]/s.STROKES).read_bytes(),before)
        self.assertEqual((self.old/s.STROKES).read_bytes(),original)
        self.assertEqual(list(s.iter_strokes()),old+[current[-1]])
        self.assertEqual(s.read_annotations(),[legacy,ann(old[1],level="char",verified=False)])
        self.assertFalse(ingest.import_old(self.old,True)["changed"])

    def test_conflicts_abort_without_replacement(self):
        write(self.ds,[line()])
        target = self.ds/s.STROKES
        initial = target.read_bytes()
        for test in (line(x=15),dict(line(),color=[0,0,0])):
            write(self.old,[test])
            with self.assertRaises(ValueError):
                ingest.import_old(self.old,True)
            self.assertEqual(initial,target.read_bytes())
        write(self.old,[line()])
        s.write_labels(self.old/s.ANN,[ann(line(300))])
        with self.assertRaisesRegex(ValueError,"нет штриха"):
            ingest.import_old(self.old,True)
        self.assertEqual(initial,target.read_bytes())
        (self.data/"broken.goodnotes").write_bytes(b"broken")
        with self.assertRaises(zipfile.BadZipFile):
            ingest.extract()
        self.assertEqual(initial,target.read_bytes())
        self.assertIn("error",(self.ds/"import.jsonl").read_text(encoding="utf-8"))

    def test_labels_and_backup(self):
        write(self.ds,[line()])
        a = ann(line(),verified=True,level="char")
        s.save_annotations([a],[])
        for changed in ([a,a], [dict(a,stroke_ids=[17,17])], [dict(a,label="AA")],
                        [dict(a,verified=1)],[dict(a,bbox=[1,1,0,0])],[dict(a,page=4)]):
            with self.assertRaises(ValueError):
                s.save_annotations(changed,[a])
        with self.assertRaises(ValueError):
            s.save_annotations([],[])
        s.save_annotations([],[a])
        self.assertEqual(s.read_annotations(),[])
        backups = list((self.ds/"backups").glob("*/annotations.jsonl"))
        self.assertEqual(s.read_annotations(backups[0]),[a])

    def test_interrupted_two_file_commit(self):
        write(self.ds,[line()])
        s.write_labels(self.ds/s.ANN,[ann(line())])
        stage = self.ds/"stage"
        write(stage,[line(x=15)])
        s.write_labels(stage/s.ANN,[])
        actual = s.os.replace
        def fail(src,dst):
            if src == stage/s.ANN:
                raise OSError("test failure")
            return actual(src,dst)
        with s.locked(self.ds),patch.object(s.os,"replace",fail):
            with self.assertRaises(OSError):
                s.commit(self.ds,stage,[s.STROKES,s.ANN])
        self.assertFalse((self.ds/s.JOURNAL).exists())
        self.assertEqual(list(s.iter_strokes()),[line()])
        self.assertEqual(s.read_annotations(),[ann(line())])

    def test_dot_alpha_width(self):
        r = dict(line(),points=[[1,1,1]],page_scale=.5,color=[0,0,1,.5])
        img = render([r],100,100)
        rr,g,b = img.getpixel((50,50))
        self.assertTrue(120 <= rr <= 135 and rr == g and b==255)
        self.assertEqual(img.getpixel((15,50)),(255,255,255))
        self.assertNotEqual(render([dict(r,page_scale=1)],100,100).getpixel((15,50)),(255,255,255))

    def test_scale_recovered_and_conflicting_scale_stops(self):
        from hw.ml import plan
        historic = line(doc="Было")
        write(self.old,[historic])
        current = [dict(line(),page_scale=.55),dict(line(page=5,x=30),page_scale=.55),
                   dict(line(doc="Второй",x=90),page_scale=.65)]
        write(self.ds,current)
        info = ingest.import_old(self.old,True)
        self.assertEqual(info["scales_restored"],1)
        self.assertEqual(s.load_page("Было",3),[dict(historic,page_scale=.55)])
        self.assertEqual(plan(self.ds)["mode"],"pages_plus_external_grouped")
        self.assertFalse(ingest.import_old(self.old,True)["changed"])
        write(self.old,[dict(historic,page_scale=.51)])
        with self.assertRaisesRegex(ValueError,"Масштабы"):
            ingest.import_old(self.old,True)

    def test_do_not_import_smoke(self):
        write(self.old,[line(doc="SYNTHETIC_0")])
        with self.assertRaisesRegex(ValueError,"Тестовый"):
            ingest.import_old(self.old,True)
        self.assertFalse((self.ds/s.STROKES).exists())

    def test_changed_draft_is_not_discarded(self):
        from hw.editor import Editor
        write(self.ds,[line()])
        draft = ann(line(),level="char",verified=False,source="starter_review_v1")
        s.write_labels(self.ds/s.ANN,[draft])
        editor = Editor()
        editor.request("/save", dict(draft,index=0,label="B",version=0))
        changed = s.read_annotations()
        self.assertEqual(changed[0]["source"],"manual")
        with self.assertRaisesRegex(ValueError,"Конфликт меток"):
            ingest._merge_records([draft],changed,{})

    def test_two_gzip_members_and_repeat(self):
        write(self.ds,[line(),line(page=5,x=31)])
        ingest.reindex()
        first = s.digest(self.ds/s.STROKES)
        self.assertEqual(len(gzip.decompress((self.ds/s.STROKES).read_bytes()).splitlines()),2)
        self.assertEqual(ingest.reindex()["sha256"],first)
        with s.locked(self.ds):
            with self.assertRaises(ValueError):
                with s.locked(self.ds):
                    self.fail("параллельная запись")
