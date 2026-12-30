"""Reversible geometric proposals for one page. No OCR and no point splitting."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median


@dataclass(frozen=True, slots=True)
class _Box:
    # Positions in the page sequence, distinct from stroke_id (which may have gaps).
    idx: tuple[int, ...]
    left: float
    top: float
    right: float
    bottom: float
    axis: float
    math: str = ""

    @property
    def w(self):
        return self.right - self.left

    @property
    def h(self):
        return self.bottom - self.top

    @property
    def cx(self):
        return (self.right + self.left) / 2


def _box(index, stroke):
    x, y, _ = zip(*stroke["points"])
    t, b = min(y), max(y)
    return _Box((index,), min(x), t, max(x), b, (t + b) / 2)


def _combine(group, axis=None, math=""):
    return _Box(tuple(sorted(i for item in group for i in item.idx)),
                min(b.left for b in group), min(b.top for b in group),
                max(b.right for b in group), max(b.bottom for b in group),
                median(b.axis for b in group) if axis is None else axis, math)


def _height(boxes):
    sizes = [max(b.w, b.h) for b in boxes if b.w or b.h]
    if not sizes:
        return 1.0
    size = median(sizes)
    bodies = [b.h for b in boxes if b.h > .25 * size and b.h >= .22 * b.w]
    return median(bodies) if bodies else size


def _overlap(a, b):
    """Signed intersection of horizontal projections."""
    return min(a.right, b.right) - max(a.left, b.left)


def _order_cost(a, b):
    # The parser's list order need not be chronological. This is a soft tie-break.
    return .006 * min(10, abs(a.idx[0] - b.idx[0]))


def _continuous_bars(boxes, h):
    """Some long rules are encoded as adjacent, collinear pen strokes."""
    long = sorted((b for b in boxes if b.w > 1.5*h and b.h < .13*h), key=lambda b: b.left)
    remaining = set(long)
    pieces = []
    for start in long:
        if start not in remaining:
            continue
        remaining.remove(start)
        line = [start]
        for b in long:
            if (b in remaining and abs(b.left-line[-1].right) < .20*h
                    and abs(b.axis-start.axis) < .10*h):
                line.append(b)
                remaining.remove(b)
        pieces.append(_combine(line))
    combined = set(long)
    return [b for b in boxes if b not in combined] + pieces


def _fractions(boxes, h):
    """Collapse a bar and its two flanking rows BEFORE estimating line centres."""
    boxes = _continuous_bars(boxes, h)
    used = set()
    blocks = []
    bars = [b for b in boxes if b.w >= .76*h and b.h <= min(.29*h, .14*b.w)]
    for bar in sorted(bars, key=lambda b: -b.w):
        if bar in used:
            continue
        wide = bar.w > 3*h
        side = (.81 if wide else .60)*h
        reach = (3.02 if wide else 2.67)*h
        near = [b for b in boxes if b not in used and b != bar
                and bar.left-side <= b.cx <= bar.right+side
                and b.w <= bar.w + .35*h and b.h < 3.7*h
                and abs(b.axis-bar.axis) < 4.45*h]
        # A horizontal stroke across the body of a letter or a plus sign
        # is a weak fraction cue even if another row is nearby.
        if not wide and any(b.top < bar.axis-.18*h and b.bottom > bar.axis+.18*h
                            and _overlap(bar, b) > .25*bar.w for b in near):
            continue
        up = [b for b in near if b.bottom <= bar.axis+.10*h and b.h >= .3*h
              and .38*h <= bar.axis-b.axis <= reach]
        down = [b for b in near if b.top >= bar.axis-.10*h and b.h >= .3*h
                and .38*h <= b.axis-bar.axis <= reach]
        if not (up and down):
            continue
        # Avoid promoting remote, unrelated rows around an underline to a fraction.
        margin = (1.68 if wide else 1.48)*h
        if bar.axis-max(b.bottom for b in up) > margin or min(b.top for b in down)-bar.axis > margin:
            continue
        top = median(b.axis for b in up) - 2.10*h
        bottom = median(b.axis for b in down) + 2.10*h
        members = [bar] + [b for b in near if top <= b.axis <= bottom]
        used.update(members)
        blocks.append(_combine(members, bar.axis, "возможная дробь"))
    return [b for b in boxes if b not in used] + blocks


def _math_pairs(boxes, h):
    """Keep side scripts with a base and paired horizontal strokes together."""
    candidates = []
    raw = sorted((b for b in boxes if not b.math), key=lambda b: b.left)
    for i, a in enumerate(raw):
        if a.w > 2.6*h:
            continue
        for b in raw[i+1:]:
            dx = (b.left - a.right)/h
            if dx > .58:
                break
            dy = abs(b.axis - a.axis)/h
            if (max(a.h, b.h) < .24*h and min(a.w, b.w) >= .42*h
                    and .13 <= dy <= .74 and _overlap(a, b) > .54*max(a.w, b.w)):
                candidates.append((abs(a.cx-b.cx)/h, a, b, "пара горизонтальных черт"))
            elif (.62*h <= a.h <= 5.80*h and .26*h < b.h <= min(1.05*h, .87*a.h)
                  and b.w <= 1.32*h and -.28 <= dx and .56 <= dy <= max(1.53, .72*a.h/h)
                  and (b.axis < a.axis or b.bottom > a.bottom+.13*h)
                  and b.cx >= a.right - .04*h):
                score = abs(dx) + abs(dy-.9) * .35 + _order_cost(a, b)
                candidates.append((score, a, b, "возможный индекс или степень"))
    used = set()
    blocks = []
    for _, a, b, reason in sorted(candidates, key=lambda c: c[0]):
        if a in used or b in used:
            continue
        axis = (a.axis+b.axis)/2 if a.h < .24*h else a.axis
        blocks.append(_combine([a, b], axis, reason))
        used.update((a, b))
    return [b for b in boxes if b not in used] + blocks


def _rows(boxes, h):
    # Main bodies define vertical bands. Loose dots, accents, operators and
    # tall strokes are assigned in a second pass so they cannot move a band.
    bands, loose = [], []
    for b in sorted(boxes, key=lambda b: b.axis):
        if not b.math and (b.h < .54*h or b.h > 2.55*h or b.w > 8*h):
            loose.append(b)
        elif not bands or b.axis - median(c.axis for c in bands[-1]) > .79*h:
            bands.append([b])
        else:
            bands[-1].append(b)
    axes = [median(c.axis for c in row) for row in bands]
    extra = [[] for _ in bands]
    isolated = []
    for b in loose:
        best = (float("inf"), None)
        for i, (axis, row) in enumerate(zip(axes, bands)):
            offset = abs(b.axis-axis)/h
            if offset > 1.33:
                continue
            cost = offset + min(min(1.0, max(0., -_overlap(b, c)/h)) * .45
                                + _order_cost(b, c) for c in row)
            best = min(best, (cost, i))
        if best[1] is not None:
            extra[best[1]].append(b)
        elif not isolated or b.axis - median(c.axis for c in isolated[-1]) > .72*h:
            isolated.append([b])
        else:
            isolated[-1].append(b)
    rows = [row + added for row, added in zip(bands, extra)] + isolated
    return sorted(rows, key=lambda row: median(c.axis for c in row))


def _runs(boxes, gap):
    run = []
    right = float("-inf")
    for b in sorted(boxes, key=lambda c: c.left):
        if run and b.left-right > gap:
            yield run
            run = []
        run.append(b)
        right = max(right, b.right)
    if run:
        yield run


def _regions(row, h):
    # An equation can have larger gaps than text. Only expand around structural
    # evidence, stopping at a broad connected stroke (often ordinary cursive).
    if not any(b.math for b in row):
        yield from _phrases(row, h)
        return
    chain = []
    for b in sorted(row, key=lambda c: c.left):
        if not b.math and (b.w >= 2.4*h or b.h >= 3.5*h):
            if chain:
                yield from _phrases(chain, h)
                chain = []
            yield [b], ""
        else:
            chain.append(b)
    if chain:
        yield from _phrases(chain, h)


def _phrases(chain, h):
    for phrase in _runs(chain, 1.88*h):
        reasons = list(dict.fromkeys(b.math for b in phrase if b.math))
        if reasons:
            yield phrase, ", ".join(reasons)
        else:
            for word in _runs(phrase, .61*h):
                yield word, ""


def _characters(word, h):
    """Merge overlapping bodies, then attach isolated dots and diacritics."""
    groups, small = [], []
    for b in word:
        if max(b.h, b.w) < .38*h or (b.h <= .24*h and b.w <= .85*h):
            small.append(b)
            continue
        if groups:
            prev = _combine(groups[-1])
            overlap = _overlap(prev, b)
            intersect = prev.top <= b.bottom and b.top <= prev.bottom
            # Thin lines can cross even when their projected widths are zero.
            if (overlap >= .30*min(prev.w, b.w) and intersect
                    or overlap >= -.04*h and abs(prev.cx-b.cx) < .28*h):
                groups[-1].append(b)
                continue
        groups.append([b])
    if not groups:
        return
    anchors = [_combine(g) for g in groups]
    for dot in small:
        def score(i):
            c = anchors[i]
            return (max(0., -_overlap(dot, c)) + .35*abs(dot.cx-c.cx)
                    + .18*abs(dot.axis-c.axis))/h + _order_cost(dot, c)
        j = min(range(len(groups)), key=score)
        if _overlap(dot, anchors[j]) >= -.28*h and abs(dot.axis-anchors[j].axis) <= 1.43*h:
            groups[j].append(dot)
    for g in groups:
        box = _combine(g)
        if len(g) > 5 or box.w > 1.95*h or box.h > 2.88*h or box.h < .38*h:
            continue
        if len(g) > 1:
            yield g, "несколько штрихов или диакритика"
        elif box.w > 1.43*h or box.h > 2*h:
            yield g, "проверить размер и соединения"
        elif any(-.21*h < _overlap(box, c) for c in anchors if c.idx != box.idx):
            yield g, "соседние штрихи близки"
        else:
            yield g, ""


def suggest(strokes):
    """Return geometry only. All proposals need explicit human verification."""
    strokes = [s for s in strokes if s["points"]]
    if not strokes:
        return []
    document, page = strokes[0]["document"], strokes[0]["page"]
    if any((s["document"], s["page"]) != (document, page) for s in strokes):
        raise ValueError("Для сегментации выберите одну страницу одного документа.")
    if len({s["stroke_id"] for s in strokes}) != len(strokes):
        raise ValueError("Повтор stroke_id на странице.")
    boxes = [_box(i, s) for i, s in enumerate(strokes)]
    h = _height(boxes)
    blocks = _math_pairs(_fractions(boxes, h), h)
    out = []

    def emit(group, level, reason=""):
        b = _combine(group)
        out.append(dict(segment_id=len(out)+1, document=document, page=page,
                        bbox=[b.left, b.top, b.right, b.bottom],
                        stroke_ids=[strokes[i]["stroke_id"] for i in b.idx],
                        level=level, uncertain=bool(reason), reason=reason,
                        verified=False, label=None))

    rows = [(r, list(_regions(r, h))) for r in _rows(blocks, h)]
    protected = [_combine(g) for _, parts in rows for g, reason in parts if reason]
    for row, parts in rows:
        reason = "возможна формула" if any(b.math for b in row) else ""
        if not reason and (_combine(row).h > 2.4*h or len(row) == 1):
            reason = "проверить границы строки"
        emit(row, "line", reason)
        for region, formula in parts:
            if formula:
                emit(region, "formula", formula)
                continue
            reason = ""
            if any(f.left-.26*h <= b.cx <= f.right+.26*h and
                   f.top-.26*h <= b.axis <= f.bottom+.26*h for b in region for f in protected):
                reason = "возможно, часть соседней формулы"
            elif any(b.w > 1.95*h or b.h > 2.88*h for b in region):
                reason = "связное письмо, линия или рисунок"
            elif all(b.h < .38*h for b in region):
                reason = "отдельные точки или черты"
            emit(region, "word", reason)
            if not reason:
                for char, why in _characters(region, h):
                    emit(char, "char", why)
    return out
