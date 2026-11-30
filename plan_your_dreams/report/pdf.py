"""report.pdf: a cover with the plan and numbered cameras, a page per room, a summary with cost and time.

Built with reportlab and its built-in Helvetica, so the only text that needs care is model-written text: it is
reduced to what that font can print (`_t`) and XML-escaped, so a stray symbol or angle bracket can't break a page.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    Flowable,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus import Image as RLImage

from plan_your_dreams.core import geom
from plan_your_dreams.report.data import UNCALIBRATED, Data, Shot, main_problems, money, why_failed

WIDTH = A4[0] - 3 * cm  # text width
IMG_W = 16.5 * cm
OUTCOME = {  # colour, label
    "pass": (colors.HexColor("#2e7d32"), "Passed the checks"),
    "needs_look": (colors.HexColor("#b26a00"), "Needs a look: best attempt, not right yet"),
    "failed": (colors.HexColor("#b3261e"), "Failed: no usable image"),
    "missing": (colors.HexColor("#6b6b6b"), "Not rendered yet"),
}


def _latin(s: str) -> str:
    return str(s).encode("cp1252", "replace").decode("cp1252")


def _t(s: str) -> str:
    """text the built-in font can print, XML-escaped for Paragraph."""
    return escape(_latin(s))


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=base["BodyText"], fontName="Helvetica", fontSize=10, leading=13.5)
    return {
        "title": ParagraphStyle("title", parent=body, fontSize=26, leading=30, spaceAfter=4),
        "h1": ParagraphStyle("h1", parent=body, fontName="Helvetica-Bold", fontSize=18, leading=22, spaceAfter=6),
        "h2": ParagraphStyle("h2", parent=body, fontName="Helvetica-Bold", fontSize=12, leading=15, spaceAfter=2),
        "body": body,
        "small": ParagraphStyle("small", parent=body, fontSize=8.5, leading=11, textColor=colors.HexColor("#555555")),
        "note": ParagraphStyle(
            "note", parent=body, fontSize=9, leading=12, backColor=colors.HexColor("#fff4e0"), borderPadding=6
        ),
    }


# ---- the plan with numbered cameras ---------------------------------------------------------------------------------
class PlanDrawing(Flowable):
    """walls, rooms, openings and numbered cameras with view cones, scaled to fit."""

    def __init__(self, data: Data, max_w: float, max_h: float):
        super().__init__()
        self.plan, self.shots_doc, self.shots = data.plan, data.shots_doc, data.shots
        xs, ys = [], []
        for w in self.plan["walls"]:
            t = w.get("thickness", 0.2) / 2
            for p in (w["a"], w["b"]):
                xs += [p[0] - t, p[0] + t]
                ys += [p[1] - t, p[1] + t]
        for s in self.shots:
            xs.append(s.shot["at"][0])
            ys.append(s.shot["at"][1])
        self.x0, self.y0 = min(xs), min(ys)
        span_x, span_y = max(xs) - self.x0, max(ys) - self.y0
        self.k = min(max_w / span_x, max_h / span_y)
        self.width, self.height = span_x * self.k, span_y * self.k
        self.reach = 0.14 * max(span_x, span_y)  # view cone length in metres

    def _p(self, x: float, y: float) -> tuple[float, float]:
        return (x - self.x0) * self.k, (y - self.y0) * self.k

    def draw(self) -> None:
        c, k = self.canv, self.k
        # rooms
        polys = geom.room_polygons(self.plan)
        for r in self.plan["rooms"]:
            pts = [self._p(*p) for p in r["polygon"]]
            c.setFillColor(colors.HexColor("#e6efe0") if r.get("outdoor") else colors.HexColor("#f4efe6"))
            c.setStrokeColor(colors.HexColor("#f4efe6"))
            path = c.beginPath()
            path.moveTo(*pts[0])
            for p in pts[1:]:
                path.lineTo(*p)
            path.close()
            c.drawPath(path, fill=1, stroke=0)
            poly = polys.get(r["id"])
            if poly is not None:
                cx, cy = self._p(*poly.representative_point().coords[0])
                c.setFillColor(colors.HexColor("#8a8478"))
                c.setFont("Helvetica", 6.5)
                c.drawCentredString(
                    cx, cy - 2, _short(r.get("name") or r["id"]).encode("cp1252", "replace").decode("cp1252")
                )
        # walls, then openings on top
        c.setLineCap(2)
        for w in self.plan["walls"]:
            low = w.get("kind") in ("railing", "parapet", "low")
            c.setStrokeColor(colors.HexColor("#9a9a9a" if low else "#3b3b3b"))
            c.setLineWidth(max(0.8, w.get("thickness", 0.2) * k))
            c.line(*self._p(*w["a"]), *self._p(*w["b"]))
        c.setLineCap(0)
        walls = geom.walls_by_id(self.plan)
        for o in self.plan["openings"]:
            w = walls[o["wall"]]
            a, b = geom.opening_ends(self.plan, o)
            window = o["kind"] in ("window", "glass_door", "sliding_door")
            c.setStrokeColor(colors.HexColor("#6fa8dc") if window else colors.HexColor("#f4efe6"))
            c.setLineWidth(max(0.8, w.get("thickness", 0.2) * k * (0.5 if window else 0.9)))
            c.line(*self._p(*a), *self._p(*b))
        # cameras
        sensor = self.shots_doc.get("sensor_mm", 36)
        for s in self.shots:
            sh = s.shot
            fov = 2 * math.atan(sensor / (2 * sh["lens"]))
            ox, oy = self._p(*sh["at"])
            col = OUTCOME[s.outcome][0]
            c.setFillColor(col)
            c.setFillAlpha(0.22)
            path = c.beginPath()
            path.moveTo(ox, oy)
            for i in range(13):
                ang = math.radians(sh["heading"]) - fov / 2 + fov * i / 12
                path.lineTo(ox + math.cos(ang) * self.reach * k, oy + math.sin(ang) * self.reach * k)
            path.close()
            c.drawPath(path, fill=1, stroke=0)
            c.setFillAlpha(1)
            c.setFillColor(col)
            c.circle(ox, oy, 6, fill=1, stroke=0)
            c.setFillColor(colors.white)
            c.setFont("Helvetica-Bold", 7)
            c.drawCentredString(ox, oy - 2.4, str(s.n))


def _short(s: str, n: int = 22) -> str:
    return s if len(s) <= n else s[: n - 1] + "."


# ---- pages ----------------------------------------------------------------------------------------------------------
def _jpeg(path: Path, max_w: int = 1600) -> io.BytesIO:
    """a re-encoded copy keeps the PDF small; the originals stay untouched in the run folder."""
    im = Image.open(path).convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    buf.seek(0)
    return buf


def _image(path: Path, width: float = IMG_W) -> RLImage:
    w, h = ImageReader(str(path)).getSize()
    img = RLImage(_jpeg(path), width=width, height=width * h / w)
    img.hAlign = "LEFT"
    return img


def _banner(text: str, color: colors.Color) -> Table:
    t = Table([[Paragraph(f"<font color='white'><b>{_t(text)}</b></font>", _styles()["body"])]], colWidths=[IMG_W])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), color),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    t.hAlign = "LEFT"
    return t


def _cover(d: Data, st: dict[str, ParagraphStyle]) -> list[Any]:
    n = d.counts()
    bits = [f"{n['pass']} passed"]
    if n["needs_look"]:
        bits.append(f"{n['needs_look']} need a look")
    if n["failed"]:
        bits.append(f"{n['failed']} failed")
    if n["missing"]:
        bits.append(f"{n['missing']} not rendered")
    style = d.style["name"] if d.style else "not set"
    out: list[Any] = [
        Paragraph("Plan Your Dreams", st["title"]),
        Paragraph(
            f"Style: <b>{_t(style)}</b> &nbsp;&middot;&nbsp; {d.date} &nbsp;&middot;&nbsp; run {_t(d.run_id)}",
            st["body"],
        ),
        Paragraph(f"{len(d.shots)} views: " + ", ".join(bits) + ".", st["body"]),
        Spacer(1, 10),
        PlanDrawing(d, WIDTH, 15 * cm),
        Spacer(1, 8),
    ]
    rows = []
    for s in d.shots:
        col = OUTCOME[s.outcome][0]
        rows.append(
            [
                Paragraph(f"<font color='{col.hexval().replace('0x', '#')}'><b>{s.n}</b></font>", st["small"]),
                Paragraph(f"<b>{_t(s.room_name)}</b>: {_t(s.shot.get('intent', s.id))}", st["small"]),
                Paragraph(_t(OUTCOME[s.outcome][1].split(":")[0]), st["small"]),
            ]
        )
    t = Table(rows, colWidths=[0.8 * cm, WIDTH - 5 * cm, 4.2 * cm])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    out.append(t)
    if d.uncalibrated:
        out += [Spacer(1, 8), Paragraph(UNCALIBRATED, st["note"])]
    return out


def _shot_block(s: Shot, st: dict[str, ParagraphStyle]) -> Any:
    col, label = OUTCOME[s.outcome]
    parts: list[Any] = [Paragraph(f"{s.n}. {_t(s.shot.get('intent') or s.id)}", st["h2"])]
    r = s.result
    img = s.chosen_path
    if r is None:
        parts.append(_banner(label, col))
    elif s.outcome == "failed" or img is None:
        parts.append(_banner(label, col))
        if s.clay:
            parts.append(_image(s.clay))
            parts.append(Paragraph("Shown: the clay render of this view, the 3D model without paint.", st["small"]))
        parts.append(Paragraph(_t(why_failed(r)), st["body"]))
    else:
        if s.outcome != "pass":
            parts.append(_banner(label, col))
        parts.append(_image(img))
    if r is not None:
        lines, more = main_problems(r)
        if lines and s.outcome != "pass":
            chosen = next((a for a in r["attempts"] if a["file"] == r.get("chosen")), None)
            judged = chosen is None or chosen["verdict"] is not None
            parts.append(
                Paragraph("What the judge found:" if judged else "Why this image was not judged:", st["small"])
            )
            parts += [Paragraph("&bull; " + _t(x), st["body"]) for x in lines]
            if more:
                parts.append(Paragraph(f"and {more} more.", st["small"]))
        elif lines:
            parts.append(Paragraph("Minor notes: " + _t("; ".join(lines)), st["small"]))
    parts.append(Spacer(1, 12))
    return KeepTogether(parts)


def _rooms(d: Data, st: dict[str, ParagraphStyle]) -> list[Any]:
    """a page per room, in the order of the views: the numbers on the cover list and the pages only ever go up. The
    views of one room share a page; a room whose views are not next to each other in shots.json starts a new page
    where its next views begin (never plan.json room order, which the view numbers do not follow)."""
    out: list[Any] = []
    previous = None
    for s in d.shots:
        if s.shot["room"] != previous:
            out += [PageBreak(), Paragraph(_t(s.room_name), st["h1"])]
            previous = s.shot["room"]
        out.append(_shot_block(s, st))
    return out


def _summary(d: Data, st: dict[str, ParagraphStyle]) -> list[Any]:
    head = ["#", "View", "Result", "Attempts", "Cost"]
    rows: list[list[Any]] = [head]
    for s in d.shots:
        r = s.result
        rows.append(
            [
                str(s.n),
                Paragraph(_t(f"{s.room_name}: {s.id}"), st["small"]),
                OUTCOME[s.outcome][1].split(":")[0],
                str(len(r["attempts"])) if r else "-",
                money(r["cost_usd"]) if r else "-",
            ]
        )
    t = Table(rows, colWidths=[0.8 * cm, WIDTH - 11.3 * cm, 5 * cm, 2.5 * cm, 3 * cm], repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("FONT", (0, 0), (-1, -1), "Helvetica", 8.5),
                ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.5),
                ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.grey),
                ("LINEBELOW", (0, 1), (-1, -1), 0.25, colors.lightgrey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ALIGN", (3, 0), (4, -1), "RIGHT"),
            ]
        )
    )
    budget = f" of a ${d.budget:.2f} budget" if d.budget is not None else ""
    out: list[Any] = [
        PageBreak(),
        Paragraph("Summary", st["h1"]),
        t,
        Spacer(1, 12),
        Paragraph(f"<b>Cost:</b> {money(d.spent)} spent{budget}, from the run's call ledger.", st["body"]),
    ]
    if d.elapsed:
        out.append(
            Paragraph(
                f"<b>Time:</b> {d.elapsed} from the start of the run to the last stage before this report "
                "(includes any time spent waiting for you).",
                st["body"],
            )
        )
    out.append(
        Paragraph(f"<b>Painter:</b> {_t(d.models['painter'])}. <b>Judge:</b> {_t(d.models['judge'])}.", st["body"])
    )
    if d.uncalibrated:
        out += [Spacer(1, 8), Paragraph(UNCALIBRATED, st["note"])]
    return out


def write_pdf(d: Data, path: Path) -> None:
    st = _styles()

    def footer(canvas: Any, doc: Any) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#888888"))
        canvas.drawString(1.5 * cm, 0.9 * cm, _latin(f"Plan Your Dreams - {d.run_id}"))
        canvas.drawRightString(A4[0] - 1.5 * cm, 0.9 * cm, str(doc.page))
        canvas.restoreState()

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    doc = SimpleDocTemplate(
        str(tmp),
        pagesize=A4,
        leftMargin=1.5 * cm,
        rightMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.6 * cm,
        title=f"Plan Your Dreams: {d.run_id}",
        author="Plan Your Dreams",
    )
    doc.build(_cover(d, st) + _rooms(d, st) + _summary(d, st), onFirstPage=footer, onLaterPages=footer)
    tmp.replace(path)
