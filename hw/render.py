"""Render decoded vector ink only. No PDFs or embedded images are opened."""
from __future__ import annotations

import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

from . import store as st


def _font(size):
    for name in ("DejaVuSans.ttf", "arial.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def _rgba(color):
    c = tuple(round(v*255) for v in color)
    return c if len(c) == 4 else (*c, 255)


def _draw_stroke(canvas, r, k, dx, dy):
    # x and y are already in page points. Only the width remains in canvas units.
    scale = r.get("page_scale", 1.0)
    pts = [(x*k+dx, y*k+dy, max(1.0, w*scale*k)) for x,y,w in r["points"]]
    color = _rgba(r["color"])
    alpha = color[3] < 255 or "fill" in r
    target = canvas
    if alpha:
        left = math.floor(min(x-w/2 for x,y,w in pts))-1
        top = math.floor(min(y-w/2 for x,y,w in pts))-1
        right = math.ceil(max(x+w/2 for x,y,w in pts))+2
        bottom = math.ceil(max(y+w/2 for x,y,w in pts))+2
        left, top = max(0,left), max(0,top)
        right, bottom = min(canvas.width,right), min(canvas.height,bottom)
        if left >= right or top >= bottom:
            return
        target = Image.new("RGBA", (right-left, bottom-top))
        pts = [(x-left,y-top,w) for x,y,w in pts]
    draw = ImageDraw.Draw(target)
    if r.get("fill") and len(pts) >= 3:
        draw.polygon([(x,y) for x,y,w in pts], fill=_rgba(r["fill"]))
    # Per-stroke alpha applied once, so the highlighter does not darken at joins.
    last = None
    for x,y,w in pts:
        if last:
            a,b,u = last
            draw.line((a,b,x,y), fill=color, width=max(1, round((u+w)/2)))
        radius = max(0.5,(w-1)/2)
        draw.ellipse((x-radius,y-radius,x+radius,y+radius),fill=color)
        last = x,y,w
    if alpha:
        canvas.paste(target, (left,top), mask=target.getchannel("A"))


def render(strokes, width, height, segments=None):
    if not strokes:
        raise ValueError("Нечего рисовать")
    ss = 2
    W,H = width*ss, height*ss
    canvas = Image.new("RGB", (W,H), "white")
    points = [(x,y,w*s.get("page_scale", 1)/2) for s in strokes for x,y,w in s["points"]]
    x0 = min(x-w for x,y,w in points)
    x1 = max(x+w for x,y,w in points)
    y0 = min(y-w for x,y,w in points)
    y1 = max(y+w for x,y,w in points)
    k = .94*min(W/max(1,x1-x0), H/max(1,y1-y0))
    dx,dy = (W-k*(x0+x1))/2, (H-k*(y0+y1))/2
    for r in strokes:
        _draw_stroke(canvas,r,k,dx,dy)
    if segments:
        draw = ImageDraw.Draw(canvas)
        font = _font(ss*14)
        for group in segments:
            x,y,a,b = group["bbox"]
            color = "#c94721" if group.get("uncertain") else "#008169"
            box = (x*k+dx-3, y*k+dy-3, a*k+dx+3, b*k+dy+3)
            draw.rectangle(box, outline=color, width=ss)
            if len(segments) <= 100:
                draw.text((box[0],max(1,box[1]-ss*17)),str(group.get("segment_id","")),
                          fill=color, font=font, stroke_width=ss, stroke_fill="white")
    return canvas.resize((width,height), Image.Resampling.LANCZOS)


def render_page(strokes, output, segments=None):
    output = Path(output)
    if output.suffix.lower() != ".png" or output.is_symlink():
        raise ValueError("Укажите обычный файл PNG")
    output.parent.mkdir(parents=True, exist_ok=True)
    render(strokes, 1550, 2150, segments).save(output, "PNG")
    return output


def contact_sheets(rows, path, per_sheet=8):
    """Check all annotations without constructing a single unbounded bitmap."""
    if not rows:
        print("Разметки пока нет. Запустите python annotate.py")
        return []
    meta = st.index()
    st.validate_links(rows, st.indexed_keys(meta) if meta else {st.key(s) for s in st.iter_strokes()})
    path = Path(path)
    if path.suffix.lower() != ".png" or path.is_symlink():
        raise ValueError("Укажите обычный файл PNG")
    path.parent.mkdir(parents=True, exist_ok=True)
    font, small = _font(24), _font(18)
    results, pagekey, strokes = [], None, {}
    for start in range(0,len(rows),per_sheet):
        group = rows[start:start+per_sheet]
        img = Image.new("RGB",(1350, 236*len(group)), "white")
        draw = ImageDraw.Draw(img)
        for i,a in enumerate(group):
            key = a["document"],a["page"]
            if pagekey != key:
                strokes = {s["stroke_id"]:s for s in st.load_page(*key)}
                pagekey = key
            ink = [strokes[s] for s in a["stroke_ids"]]
            y = i*236
            verified = a.get("verified",False)
            draw.rectangle((0,y,1349,y+34),fill="#e1f4ef" if verified else "#fff2dd")
            state = "подтверждено" if verified else "проверить"
            draw.text((12,y+5), f'{start+i+1}. {a["document"]} · {key[1]} · {a.get("level","fragment")} · {state}',
                      font=small,fill="#142039")
            draw.multiline_text((12,y+50),"\n".join(a["label"][j:j+25] for j in range(0,min(125,len(a["label"])),25)),
                                fill="#142039",font=font)
            img.paste(render(ink,860,190),(480,y+38))
        target = path if start == 0 else path.with_name(f"{path.stem}_{start//per_sheet+1:03}.png")
        img.save(target,"PNG")
        results.append(target)
    return results
