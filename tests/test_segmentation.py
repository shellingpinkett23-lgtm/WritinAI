"""Small geometric fixtures. They never enter dataset/ or become labels."""
import copy
import unittest

from hw.segmentation import suggest
from segment import audit


def ink(i, x, y, w=0, h=10):
    pts = [[x, y, 1]]
    if w or h:
        pts.append([x+w, y+h, 1])
    return {"document": "Тест (2)", "page": 9, "stroke_id": i, "points": pts}


def ids(strokes, level):
    return [s["stroke_ids"] for s in suggest(strokes) if s["level"] == level]


class SegmentationTest(unittest.TestCase):
    def test_audit_stream(self):
        a = ink(9, 0, 0, 5)
        b = dict(a, page=12)
        result = audit(iter([a, b]))
        for key in ("line", "word", "char", "pages", "strokes"):
            self.assertEqual(result[key], 2)
        with self.assertRaises(ValueError):
            audit([a, b, a])
        with self.assertRaises(ValueError):
            audit([])

    def test_empty_and_mixed_pages(self):
        self.assertEqual(suggest([]), [])
        self.assertEqual(suggest([{"points": []}]), [])
        s = ink(1, 0, 0)
        with self.assertRaises(ValueError):
            suggest([s, dict(s, page=1)])
        with self.assertRaises(ValueError):
            suggest([s, s])

    def test_point(self):
        self.assertEqual(ids([ink(1, 0, 0, 0, 0)], "line"), [[1]])

    def test_rows_words_order_and_no_labels(self):
        strokes = [ink(8, 8, 1, 5), ink(3, 0, 0, 5), ink(4, 25, 0, 5), ink(1, 4, 30, 5)]
        before = copy.deepcopy(strokes)
        self.assertEqual(ids(strokes, "line"), [[8, 3, 4], [1]])
        self.assertEqual(ids(strokes, "word"), [[8, 3], [4], [1]])
        self.assertEqual(ids(strokes, "char"), [[3], [8], [4], [1]])
        for s in suggest(strokes):
            self.assertIsNone(s["label"])
            self.assertFalse(s["verified"])
            self.assertEqual(s["uncertain"], bool(s["reason"]))
        self.assertEqual(before, strokes)

    def test_detached_dot_and_crossing_strokes(self):
        strokes = [ink(8, 9, 0), ink(7, 18, 0, 5), ink(9, 9, -3, 0, 0)]
        self.assertIn([8, 9], ids(strokes, "char"))
        strokes = [ink(1, 5, 0), ink(2, 0, 5, 10, 0)]
        self.assertEqual(ids(strokes, "char"), [[1, 2]])

    def test_connected_cursive_is_not_cut(self):
        strokes = [ink(3, -1, 0, 40), ink(7, 100, 0, 7)]
        self.assertIn([3], ids(strokes, "word"))
        self.assertNotIn([3], ids(strokes, "char"))

    def test_fraction_with_two_bar_segments_and_detached_exponent(self):
        strokes = [ink(9, 0, 20, 20, 0), ink(2, 20, 20, 20, 0),
                   ink(3, 8, 4, 7), ink(4, 14, -2, 4, 5), ink(5, 12, 24, 6)]
        self.assertEqual(ids(strokes, "formula"), [[9, 2, 3, 4, 5]])
        self.assertEqual(ids(strokes, "char"), [])

    def test_superscript_subscript_and_equality(self):
        for y in (-14, 4):
            strokes = [ink(11, 0, -6, 8, 12), ink(12, 8, y, 4, 6)]
            self.assertEqual(ids(strokes, "formula"), [[11, 12]])
            self.assertEqual(ids(strokes, "char"), [])
        strokes = [ink(3, 1, 2, 7, 0), ink(4, 1, 6, 7, 0)]
        self.assertEqual(ids(strokes, "formula"), [[3, 4]])

    def test_scale_and_translation(self):
        strokes = [ink(4, 1, 1, 5), ink(8, 9, 0), ink(9, 9, -3, 0, 0), ink(10, 2, 22)]
        moved = copy.deepcopy(strokes)
        for stroke in moved:
            for p in stroke["points"]:
                p[0] = .4*p[0]-250
                p[1] = .4*p[1]+100
        for level in ("line", "word", "char", "formula"):
            self.assertEqual(ids(strokes, level), ids(moved, level))
