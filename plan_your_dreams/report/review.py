"""review.html: a static page, opened from disk, for a person to look at every attempt and label images good or bad.

No server and no libraries. The page is built in the browser from one JSON block (so model-written text is always set
with textContent, never as markup). Images are linked relative to `report/`, so the run folder can be moved or zipped
whole. The sha256 of each image comes from `result.json`: the page never hashes a file. "Export labels" downloads
`labels.jsonl` lines in the `dreams.label` format, which `dreams eval` and `core.evals.load_labels` read.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

from plan_your_dreams import spec
from plan_your_dreams.report.data import UNCALIBRATED, Data, Shot


def _rel(run_dir: Path, p: Path | None) -> str | None:
    """a path as the page links it: from report/ up to the run folder, URL-quoted."""
    return None if p is None else "../" + quote(p.relative_to(run_dir).as_posix())


def page_data(d: Data, run_dir: Path) -> dict[str, Any]:
    shots = []
    for s in d.shots:
        r = s.result
        shots.append(
            {
                "n": s.n,
                "id": s.id,
                "room": s.room_name,
                "intent": s.shot.get("intent", ""),
                "outcome": s.outcome,
                "clay": _rel(run_dir, s.clay),
                "chosen_sha256": r["chosen_sha256"] if r else None,
                "problems": r["problems"] if r else [],
                "left_out": r.get("left_out", []) if r else [],
                "repeated": r.get("repeated", []) if r else [],
                "stopped_by": r.get("stopped_by") if r else None,
                "cost_usd": r["cost_usd"] if r else 0,
                "attempts": [
                    {
                        "n": a["n"],
                        "kind": a["kind"],
                        "of": a.get("of"),
                        "file": a["file"],
                        "path": (s.render_dir / a["file"]).relative_to(run_dir).as_posix(),
                        "src": _rel(run_dir, s.render_dir / a["file"]),
                        "sha256": a["sha256"],
                        "verdict": a["verdict"],
                        "framing_ok": a["framing"]["ok"],
                        "why": a.get("x_why", ""),
                        "cost_usd": a["cost_usd"],
                    }
                    for a in (r["attempts"] if r else [])
                ],
            }
        )
    return {
        "run": d.run_id,
        "date": d.date,
        "uncalibrated": UNCALIBRATED if d.uncalibrated else "",
        "label_schema": spec.tag("label"),
        "shots": shots,
    }


def render_review(d: Data, run_dir: Path) -> str:
    # inside a script block "</script" ends it and "<!--<script" stops "</script" from ending it; "\u003c" is "<" to
    # JSON.parse, so no "<" is left in the blob for the HTML parser to look at
    blob = json.dumps(page_data(d, run_dir), ensure_ascii=False).replace("<", "\\u003c")
    return TEMPLATE.replace("__TITLE__", "Plan Your Dreams: review").replace("__DATA__", blob)


def write_review(d: Data, run_dir: Path, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(render_review(d, run_dir), encoding="utf-8")
    tmp.replace(path)


__all__ = ["Shot", "page_data", "render_review", "write_review"]

TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { --bg:#fafaf7; --fg:#1d1d1b; --mute:#6b6b66; --card:#fff; --line:#e3e1da; --pass:#2e7d32; --look:#b26a00;
          --fail:#b3261e; --none:#6b6b6b; --good:#2e7d32; --bad:#b3261e; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#16160f; --fg:#ecebe4; --mute:#9a9990; --card:#202019; --line:#38372f; }
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.45 system-ui, sans-serif; }
  header { position:sticky; top:0; z-index:5; background:var(--bg); border-bottom:1px solid var(--line);
           padding:10px 16px; display:flex; flex-wrap:wrap; gap:10px 16px; align-items:center; }
  header h1 { font-size:17px; margin:0; }
  header .sp { flex:1; }
  main { max-width:1100px; margin:0 auto; padding:16px; }
  section.shot { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px;
                 margin-bottom:22px; }
  h2 { font-size:17px; margin:0 0 2px; }
  .intent { color:var(--mute); margin:0 0 10px; }
  .badge { display:inline-block; color:#fff; border-radius:4px; padding:1px 8px; font-size:12.5px; font-weight:600;
           margin-left:8px; vertical-align:2px; }
  .hero { position:relative; width:100%; background:#000; border-radius:6px; overflow:hidden; }
  .hero img { display:block; width:100%; height:auto; }
  .hero img.clay { position:absolute; inset:0; opacity:.5; pointer-events:none; }
  .tools { display:flex; flex-wrap:wrap; gap:8px 18px; align-items:center; margin:8px 0; color:var(--mute);
           font-size:13.5px; }
  ul.probs { margin:6px 0 10px 18px; padding:0; }
  ul.probs li.major { font-weight:600; }
  .grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(250px, 1fr)); gap:12px; margin-top:8px; }
  .att { border:1px solid var(--line); border-radius:8px; padding:8px; font-size:13.5px; }
  .att.chosen { border-color:var(--pass); box-shadow:0 0 0 1px var(--pass); }
  .att img { width:100%; height:auto; display:block; border-radius:4px; }
  .att code { font-size:11.5px; color:var(--mute); word-break:break-all; }
  .att small { color:var(--mute); }
  .label { display:flex; gap:6px; margin-top:6px; align-items:center; flex-wrap:wrap; }
  button, input[type=text] { font:inherit; font-size:13.5px; padding:4px 10px; border-radius:6px;
                             border:1px solid var(--line); background:var(--card); color:var(--fg); }
  button { cursor:pointer; }
  button.good[aria-pressed=true] { background:var(--good); color:#fff; border-color:var(--good); }
  button.bad[aria-pressed=true] { background:var(--bad); color:#fff; border-color:var(--bad); }
  button.primary { background:var(--fg); color:var(--bg); }
  button:disabled { opacity:.45; cursor:default; }
  input.note { flex:1; min-width:90px; }
  .warn { background:#fff4e0; color:#5a3b00; border-radius:6px; padding:8px 12px; margin-bottom:14px; }
  .mute { color:var(--mute); }
</style>
</head>
<body>
<header>
  <h1>__TITLE__</h1>
  <span class="mute" id="meta"></span>
  <span class="sp"></span>
  <label class="mute">Your name <input type="text" id="labeller" size="12" placeholder="optional"></label>
  <span id="count" class="mute"></span>
  <button class="primary" id="export" disabled>Export labels</button>
</header>
<main>
  <div class="warn" id="uncal" hidden></div>
  <p class="mute">Mark each image <b>good</b> (walls, windows, doors and main furniture are right; decor may differ) or
  <b>bad</b>. Labels are saved in this browser as you go. Export writes <code>labels.jsonl</code>, one line per image,
  keyed by the image's sha256; append it to the labels file of the judge calibration set.</p>
  <div id="shots"></div>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const KEY = "dreams-labels:" + D.run;
let labels = {};          // sha256 -> {verdict, notes, image, shot}
try { labels = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { labels = {}; }
const $ = (id) => document.getElementById(id);
const OUT = { pass: ["Passed the checks", "var(--pass)"], needs_look: ["Needs a look", "var(--look)"],
              failed: ["Failed", "var(--fail)"], missing: ["Not rendered", "var(--none)"] };

function el(tag, props, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (k === "class") e.className = v; else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else e.setAttribute(k, v);
  }
  for (const k of kids) if (k != null) e.append(k);
  return e;
}
function save() { try { localStorage.setItem(KEY, JSON.stringify(labels)); } catch (e) { /* private mode */ } }
function refreshCount() {
  const n = Object.keys(labels).length;
  $("count").textContent = n + " labelled";
  $("export").disabled = n === 0;
}

// good / bad buttons for one image; every control for the same sha256 stays in step
const controls = {};
function labelBox(sha, path, shot) {
  const box = el("div", { class: "label" });
  const g = el("button", { class: "good", type: "button", text: "Good" });
  const b = el("button", { class: "bad", type: "button", text: "Bad" });
  const note = el("input", { type: "text", class: "note", placeholder: "note (optional)" });
  const sync = () => {
    const l = labels[sha];
    g.setAttribute("aria-pressed", String(!!l && l.verdict === "good"));
    b.setAttribute("aria-pressed", String(!!l && l.verdict === "bad"));
    if (l && note.value !== (l.notes || "")) note.value = l.notes || "";
  };
  const set = (v) => {
    if (labels[sha] && labels[sha].verdict === v) delete labels[sha];
    else labels[sha] = { verdict: v, notes: note.value, image: path, shot: shot };
    save(); refreshCount(); (controls[sha] || []).forEach((f) => f());
  };
  g.onclick = () => set("good"); b.onclick = () => set("bad");
  note.addEventListener("change", () => { if (labels[sha]) { labels[sha].notes = note.value; save(); } });
  box.append(g, b, note);
  (controls[sha] = controls[sha] || []).push(sync); sync();
  return box;
}

function verdictText(v) {
  if (!v) return "not judged";
  return "judge: " + v.verdict + ", " + v.score + "/10";
}
function problemList(list) {
  const ul = el("ul", { class: "probs" });
  for (const p of list) ul.append(el("li", { class: p.severity, text: p.text }));
  return ul;
}

function shotSection(s) {
  const [label, color] = OUT[s.outcome];
  const sec = el("section", { class: "shot", id: "shot-" + s.id });
  sec.append(el("h2", {}, document.createTextNode(s.n + ". " + s.room),
    el("span", { class: "badge", text: label, style: "background:" + color })));
  sec.append(el("p", { class: "intent", text: s.intent + " (" + s.id + ")" }));
  const chosen = s.attempts.find((a) => a.sha256 === s.chosen_sha256);
  const hero = el("div", { class: "hero" });
  if (chosen) hero.append(el("img", { src: chosen.src, alt: s.id + " chosen paint" }));
  else if (s.clay) hero.append(el("img", { src: s.clay, alt: s.id + " clay render" }));
  let clayImg = null;
  if (chosen && s.clay) {
    clayImg = el("img", { class: "clay", src: s.clay, alt: "", hidden: "" });
    hero.append(clayImg);
  }
  if (hero.childNodes.length) sec.append(hero);
  const tools = el("div", { class: "tools" });
  if (clayImg) {
    const cb = el("input", { type: "checkbox", id: "clay-" + s.id });
    const rg = el("input", { type: "range", min: "10", max: "100", value: "50" });
    cb.onchange = () => { clayImg.hidden = !cb.checked; };
    rg.oninput = () => { clayImg.style.opacity = rg.value / 100; };
    tools.append(el("label", {}, cb, document.createTextNode(" Clay overlay ")), rg);
  }
  if (chosen) tools.append(labelBox(chosen.sha256, chosen.path, s.id));
  sec.append(tools);
  const note = (t) => sec.append(el("p", { class: "mute", text: t }));
  const stops = {
    cap: "the attempt limit", budget: "the run budget", credit: "the account's credit", judge: "an unreachable judge",
  };
  if (s.stopped_by) note("Stopped by: " + (stops[s.stopped_by] || s.stopped_by));
  if (s.problems.length) { sec.append(el("b", { text: "Open problems" })); sec.append(problemList(s.problems)); }
  if (s.repeated.length) note("Seen in several paints (likely a pipeline cause): " + s.repeated.join("; "));
  if (s.left_out.length) note("Left out of later prompts: " + s.left_out.join(", "));
  if (s.attempts.length) {
    sec.append(el("b", { text: "All attempts (" + s.attempts.length + ", $" + s.cost_usd.toFixed(3) + ")" }));
    const grid = el("div", { class: "grid" });
    for (const a of s.attempts) {
      const card = el("div", { class: "att" + (a.sha256 === s.chosen_sha256 ? " chosen" : "") });
      card.append(el("img", { src: a.src, loading: "lazy", alt: s.id + " attempt " + a.n }));
      card.append(el("div", {}, el("b", { text: "#" + a.n + " " + a.kind + (a.of ? " of #" + a.of : "") }),
        document.createTextNode(a.sha256 === s.chosen_sha256 ? " (chosen)" : "")));
      const info = verdictText(a.verdict) + (a.why ? " (" + a.why + ")" : a.framing_ok ? "" : ", framing drifted")
        + ", $" + a.cost_usd.toFixed(3);
      card.append(el("small", { text: info }));
      if (a.verdict && a.verdict.problems.length) card.append(problemList(a.verdict.problems));
      card.append(el("div", {}, el("code", { text: a.sha256, title: a.path })));
      card.append(labelBox(a.sha256, a.path, s.id));
      grid.append(card);
    }
    sec.append(grid);
  }
  return sec;
}

// BEGIN labelLines
function labelLines(labels, meta) {
  return Object.entries(labels).map(([sha, l]) => {
    const o = { schema: meta.schema, image_sha256: sha, image: l.image, shot: l.shot, run: meta.run,
                verdict: l.verdict };
    if (l.notes) o.notes = l.notes;
    if (meta.labeller) o.labeller = meta.labeller;
    o.ts = meta.ts;
    return JSON.stringify(o);
  });
}
// END labelLines

function exportLabels() {
  const lines = labelLines(labels, { schema: D.label_schema, run: D.run, labeller: $("labeller").value.trim(),
                                     ts: new Date().toISOString() });
  const url = URL.createObjectURL(new Blob([lines.join("\n") + "\n"], { type: "application/x-ndjson" }));
  const a = el("a", { href: url, download: "labels.jsonl" });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

$("meta").textContent = D.run + " / " + D.date;
if (D.uncalibrated) { $("uncal").textContent = D.uncalibrated; $("uncal").hidden = false; }
try { $("labeller").value = localStorage.getItem("dreams-labeller") || ""; } catch (e) { /* ignore */ }
$("labeller").addEventListener("change", () => {
  try { localStorage.setItem("dreams-labeller", $("labeller").value); } catch (e) { /* ignore */ }
});
$("export").onclick = exportLabels;
for (const s of D.shots) $("shots").append(shotSection(s));
refreshCount();
</script>
</body>
</html>
"""
