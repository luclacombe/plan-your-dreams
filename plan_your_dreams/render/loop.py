"""The render loop (spec 04, sections 4 and 5): paint, framing check, judge, then pass, edit or repaint, per shot,
breadth-first across shots under the run budget.

Per shot:
1. a paint with no major problem passes;
2. up to two object majors of fixable types get one targeted edit, on fresh paints only (never an edit of an edit);
3. anything bigger gets a repaint, with a new prompt version when the judge found barely visible items painted wrong;
4. caps: `cap` fresh paints and `edits` edits per shot;
5. a major seen in several fresh paints is reported in `repeated` (a likely pipeline cause, not sampling noise);
6. state is saved after every attempt (render/<shot>/state.json), so a stopped run resumes where it was.

Money: each round, every open shot gets one step (shots that have no paint yet go first), and a step starts only when
the budget left covers its estimate (paints plus their judge calls). A shot the budget stops ends `needs_look` with
`stopped_by: budget`, and one the OpenRouter account's credit stops with `stopped_by: credit`; the render stage then
raises (exit code 4) after the results are written. A paint the budget left unjudged is judged first on the resumed run.
A judge that cannot be reached (`stopped_by: judge`) stops the shot the same way, with no further paints bought, and the
stage fails with exit code 1; a judge that answered but was rejected three times is a failed verdict, the loop goes on.
"""

from __future__ import annotations

import json
import re
import threading
import urllib.error
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from plan_your_dreams import spec
from plan_your_dreams.core import openrouter, tasks
from plan_your_dreams.core.models import role as get_role
from plan_your_dreams.core.runfolder import BudgetExceeded, Run, read_json, sha256_bytes, sha256_path, write_json
from plan_your_dreams.render import compile as C
from plan_your_dreams.render import framing, inventory, judge
from plan_your_dreams.render.passes import Passes

BATCH = 2  # paints per repaint step, made in parallel
PARALLEL = True  # tests switch it off for a fixed call order
CAP, EDITS = 6, 2
UNJUDGED = "not judged: budget"  # x_why of a paint whose judge call the budget refused
UNAVAILABLE = "not judged: judge unavailable"  # x_why of a paint whose judge call hit a transport failure
UNJUDGED_WHY = (UNJUDGED, UNAVAILABLE)  # paints the loop judges first on a resumed run, before it plans anything else
MONEY_STOPS = ("budget", "credit")  # why a shot can stop for money: the run's cap, or the account out of credit
RESUMES = (*MONEY_STOPS, "judge")  # stops that end a shot for now: the result is written and a rerun resumes it


class JudgeUnavailable(openrouter.ProviderError):
    """the judge model could not be reached (provider error, rate limit, network). Unlike a judge that answered
    badly, this says nothing about the paint: it is kept, unjudged, and no more paints are bought until it is judged."""


FIX_PROMPT = (Path(__file__).parent / "prompts" / "edit.md").read_text(encoding="utf-8")


# ---- one shot's fixed inputs ---------------------------------------------------------------------------------------
@dataclass
class ShotCtx:
    """what is compiled once per shot (free): inventory, prompt versions, checklist, the painter's first image."""

    run: Run
    scene: C.Scene
    shot: dict[str, Any]
    passes: Passes
    inv: inventory.Inventory
    dir: Path  # render/<shot>
    labels: set[str]
    faint: set[str]
    prompts: dict[int, C.Compiled] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return self.shot["id"]

    def rel(self, p: Path) -> str:
        return p.relative_to(self.run.dir).as_posix()

    def prompt(self, version: int, left_out: list[str]) -> C.Compiled:
        if version not in self.prompts:
            c = C.compile_prompt(self.scene, self.inv, version, left_out, run_dir=self.run.dir)
            c.checklist = self.prompts[1].checklist if 1 in self.prompts else ""
            self.prompts[version] = c
            f = self.dir / "prompts" / f"v{version}.txt"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(c.text, encoding="utf-8")
        return self.prompts[version]

    @property
    def clay_lines(self) -> Path:
        return self.dir / "clay_lines.png"


def clay_with_lines(ps: Passes) -> Image.Image:
    """the painter's first image: the clay render with the line art over it (lines are dark on white)."""
    clay = np.asarray(Image.open(ps.file("clay")).convert("RGB"), np.float32)
    lines = np.asarray(Image.open(ps.file("lines")).convert("L"), np.float32)[..., None] / 255.0
    return Image.fromarray(np.clip(clay * (0.25 + 0.75 * lines), 0, 255).astype(np.uint8))


def prepare(run: Run, scene: C.Scene, shot: dict[str, Any], out_dir: Path | None = None) -> ShotCtx:
    """compile prompt v1 and the checklist for one shot (free). out_dir: render/<shot> (or work/render/<shot>)."""
    folder = run.path("passes", shot["id"])
    ps = Passes.load(folder, eye=shot.get("eye"))
    room = scene.room(shot.get("room"))
    outdoor = shot.get("kind") == "outdoor" or bool(room.get("outdoor"))
    inv = inventory.build(ps, shot.get("room") or "", outdoor_cam=outdoor)
    d = out_dir or run.path("render", shot["id"])
    d.mkdir(parents=True, exist_ok=True)
    ctx = ShotCtx(run, scene, shot, ps, inv, d, C.labels(inv), inv.faint_labels())
    c = ctx.prompt(1, [])
    c.checklist = C.checklist(scene, inv, c.rows)
    (d / "checklist.txt").write_text(c.checklist, encoding="utf-8")
    write_json(d / "checklist.json", {"labels": sorted(ctx.labels), "faint": sorted(ctx.faint)})
    clay_with_lines(ps).save(ctx.clay_lines)
    return ctx


# ---- state ---------------------------------------------------------------------------------------------------------
@dataclass
class Step:
    kind: str  # paint | edit | judge (a paint the budget left unjudged)
    n: int = 1  # paints in this step
    parent: dict[str, Any] | None = None

    def usd(self) -> float:
        judge_usd = get_role("judge").usd_estimate
        return judge_usd if self.kind == "judge" else self.n * (get_role("painter").usd_estimate + judge_usd)


class ShotState:
    """the loop's memory for one shot, saved after every attempt."""

    def __init__(self, ctx: ShotCtx, fingerprint: str):
        self.ctx, self.lock = ctx, threading.Lock()
        self.path = ctx.dir / "state.json"
        s = read_json(self.path) if self.path.exists() else {}
        if s.get("fingerprint") != fingerprint:  # passes or specs changed: the old attempts say nothing about them
            if s:
                self._supersede(s["fingerprint"])
            s = {}
        self.fingerprint = fingerprint
        self.version: int = s.get("version", 1)
        self.left_out: list[str] = s.get("left_out", [])
        self.attempts: list[dict[str, Any]] = s.get("attempts", [])
        self.failed_calls: list[dict[str, Any]] = s.get("failed_calls", [])
        self.stopped_by: str | None = s.get("stopped_by")
        self.done: bool = s.get("done", False) and self.stopped_by not in RESUMES  # these stops resume
        if not self.done:
            self.stopped_by = None
        self.next_n = max([a["n"] for a in self.attempts] + [c["n"] for c in self.failed_calls] + [0]) + 1

    def _supersede(self, old: str) -> None:
        """move the old attempts aside (superseded/<fingerprint>/) so new paints never overwrite them."""
        dst = self.ctx.dir / "superseded" / old[:12]
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("paints", "verdicts", "state.json", "result.json"):
            if (self.ctx.dir / name).exists():
                (self.ctx.dir / name).rename(dst / name)

    def save(self) -> None:
        write_json(
            self.path,
            {
                "shot": self.ctx.id,
                "fingerprint": self.fingerprint,
                "version": self.version,
                "left_out": self.left_out,
                "attempts": self.attempts,
                "failed_calls": self.failed_calls,
                "stopped_by": self.stopped_by,
                "done": self.done,
            },
        )

    def take_n(self) -> int:
        with self.lock:
            n, self.next_n = self.next_n, self.next_n + 1
            return n

    def add(self, attempt: dict[str, Any] | None = None, failed: dict[str, Any] | None = None) -> None:
        with self.lock:
            if attempt:
                self.attempts.append(attempt)
            if failed:
                self.failed_calls.append(failed)
            self.save()

    @property
    def fresh(self) -> list[dict[str, Any]]:
        return [a for a in self.attempts if a["kind"] == "paint"]

    def paints_made(self) -> int:
        return len(self.fresh) + sum(1 for c in self.failed_calls if c["kind"] == "paint")

    def edits_made(self) -> int:
        return sum(1 for a in self.attempts if a["kind"] == "edit") + sum(
            1 for c in self.failed_calls if c["kind"] == "edit"
        )

    def next_step(self, cap: int, edits: int) -> Step | None:
        if any(a["x_status"] == "pass" for a in self.attempts):
            return None
        unjudged = [a for a in self.attempts if a.get("x_why") in UNJUDGED_WHY]
        if unjudged:
            return Step("judge", 1, unjudged[0])
        edited = {a["of"] for a in self.attempts if a["kind"] == "edit"}
        fixable = [a for a in self.fresh if a["x_status"] == "small" and a["n"] not in edited]
        if fixable and self.edits_made() < edits:
            return Step("edit", 1, max(fixable, key=rank))
        left = cap - self.paints_made()
        if left > 0:
            flagged = {x for a in self.fresh for x in ((a.get("verdict") or {}).get("faint_items_wrong") or [])}
            new = {x for x in flagged if x in self.ctx.faint} - set(self.left_out)
            if new:
                self.version += 1
                self.left_out = sorted(set(self.left_out) | new)
                self.save()
            return Step("paint", min(BATCH, left))
        return None


def rank(a: dict[str, Any]) -> tuple:
    """better first (as a max key): judged before unjudged, then passes, fixable, fewer majors, fewer minors, higher
    score, steadier framing. An unjudged paint (it failed the framing check, or the judge never answered) stores 0
    majors because nothing was counted; it must never beat a judged paint that has some."""
    v = a.get("verdict") or {}
    minors = sum(p["severity"] == "minor" for p in v.get("problems", []))
    f = a["framing"]
    return (
        a.get("verdict") is not None,
        bool(f["ok"]),
        a["x_status"] == "pass",
        a["x_status"] == "small",
        -a.get("majors", 99),
        -minors,
        v.get("score", -1),
        -max(abs(f["zoom"]), abs(f["dx"]), abs(f["dy"])),
    )


# ---- one attempt ---------------------------------------------------------------------------------------------------
def _cost(run: Run, call_ids: list[str]) -> float:
    total = 0.0
    for c in call_ids:
        p = run.path("calls", f"{c}.json")
        if p.exists():
            r = read_json(p)
            total += r["usd"] if r.get("usd") is not None else r.get("usd_estimate", 0.0)
    return round(total, 5)


def _judge(ctx: ShotCtx, paint: Path, left_out: list[str]) -> tuple[dict[str, Any] | None, list[str]]:
    run = ctx.run
    stem = paint.stem
    cd = judge.card(
        f"judge-{ctx.id}-{stem}",
        ctx.rel(ctx.passes.file("clay")),
        ctx.rel(paint),
        ctx.rel(ctx.dir / "checklist.txt"),
        ctx.rel(ctx.dir / "verdicts" / f"{stem}.json"),
        ctx.labels,
        ctx.faint,
    )
    try:
        v = tasks.run_task(run, cd, check=judge.check)
    except (BudgetExceeded, openrouter.CreditError, openrouter.MissingKey, openrouter.AuthError):
        raise
    except tasks.TaskFailed:
        v = None  # the judge answered and every answer was rejected: a failed verdict, the loop goes on
    except (openrouter.OpenRouterError, urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise JudgeUnavailable(f"{type(e).__name__}: {e}"[:300]) from e
    card_file = run.path("tasks", f"{cd['id']}.json")
    calls = (read_json(card_file).get("answered_by") or {}).get("calls", []) if card_file.exists() else []
    return v, calls


def attempt(ctx: ShotCtx, st: ShotState, kind: str, parent: dict[str, Any] | None = None) -> None:
    """make one paint (or edit of `parent`), check its framing, judge it, record it."""
    run = ctx.run
    if st.stopped_by == "judge":  # an earlier paint of this step found the judge unreachable
        return
    n = st.take_n()
    if kind == "paint":
        version, left_out = st.version, list(st.left_out)
        c = ctx.prompt(version, left_out)
        text, images = c.text, [ctx.clay_lines, *c.images]
    else:
        assert parent
        version, left_out = parent["prompt_version"], parent["x_left_out"]
        ms = judge.majors(parent["verdict"], left_out, ctx.faint)
        text = FIX_PROMPT.format(problems="\n".join(f"- {p['text']}" for p in ms))
        images = [ctx.dir / parent["file"], ctx.clay_lines]
    name = f"v{version}-{n}.png"
    w, h = ctx.passes.size
    try:
        reply = openrouter.image(run, "painter", text, images, size=(w, h), stage="render", ref=f"{ctx.id}/{name}")
    except (BudgetExceeded, openrouter.CreditError, openrouter.MissingKey, openrouter.AuthError):
        raise
    except Exception as e:  # a timeout or provider failure: recorded and counted, never resubmitted here
        st.add(failed={"n": n, "kind": kind, "error": f"{type(e).__name__}: {e}"[:300], "calls": []})
        return
    if reply.png is None:
        st.add(
            failed={
                "n": n,
                "kind": kind,
                "error": f"no image: {reply.text[:200]}",
                "calls": [reply.call_id],
                "cost_usd": reply.usd or 0.0,
            }
        )
        return
    out = ctx.dir / "paints" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(reply.png)
    img = Image.open(out).convert("RGB")
    fr = framing.check(Image.open(ctx.passes.file("clay")), img.resize((w, h)) if img.size != (w, h) else img)
    fr["ok"] = fr["ok"] and reply.aspect_ok
    verdict, jcalls, stop = None, [], None
    if fr["ok"]:
        try:
            verdict, jcalls = _judge(ctx, out, left_out)
        except (BudgetExceeded, openrouter.CreditError, JudgeUnavailable) as e:  # keep the paint; judged on a rerun
            stop = e
            if isinstance(e, JudgeUnavailable):
                st.stopped_by = "judge"  # the paint still queued in this step is not bought
    calls = [reply.call_id, *jcalls]
    status = judge.classify(fr["ok"], verdict, left_out, ctx.faint)
    a = {
        "n": n,
        "kind": kind,
        "of": parent["n"] if parent else None,
        "prompt_version": version,
        "prompt_sha256": sha256_bytes(text.encode()),
        "file": f"paints/{name}",
        "sha256": sha256_path(out),
        "calls": calls,
        "framing": fr,
        "verdict": judge.inline(verdict) if verdict else None,
        "majors": len(judge.majors(verdict, left_out, ctx.faint)) if verdict else 0,
        "cost_usd": _cost(run, calls),
        "x_status": status,
        "x_left_out": left_out,
    }
    if not fr["ok"]:
        a["x_why"] = (
            f"framing check failed: {framing.describe(fr)}; not judged"
            if reply.aspect_ok
            else f"aspect check failed: the image came back as {reply.raw_size}, not the camera's shape; not judged"
        )
    elif verdict is None:
        a["x_why"] = UNAVAILABLE if isinstance(stop, JudgeUnavailable) else UNJUDGED if stop else "judge failed"
    st.add(attempt=a)
    if stop:
        raise stop


def rejudge(ctx: ShotCtx, st: ShotState, a: dict[str, Any]) -> None:
    """judge a paint the budget or an unreachable judge left unjudged, and update its attempt in place."""
    verdict, jcalls = _judge(ctx, ctx.dir / a["file"], a["x_left_out"])  # a stop raises: still unjudged
    with st.lock:
        a["calls"] = [*a["calls"], *jcalls]
        a["verdict"] = judge.inline(verdict) if verdict else None
        a["majors"] = len(judge.majors(verdict, a["x_left_out"], ctx.faint)) if verdict else 0
        a["cost_usd"] = _cost(ctx.run, a["calls"])
        a["x_status"] = judge.classify(True, verdict, a["x_left_out"], ctx.faint)
        if verdict:
            a.pop("x_why", None)
        else:
            a["x_why"] = "judge failed"
        st.save()


# ---- the result ----------------------------------------------------------------------------------------------------
def _words(t: str) -> set[str]:
    stop = set(
        [
            "the",
            "and",
            "with",
            "from",
            "into",
            "that",
            "this",
            "than",
            "are",
            "was",
            "its",
            "has",
            "have",
            "been",
            "for",
            "not",
            "one",
            "two",
        ]
    )
    return {w for w in re.findall(r"[a-z]+", t.lower()) if len(w) > 2 and w not in stop}


def repeated(st: ShotState) -> list[str]:
    """majors seen in two or more fresh paints: the same item and type, else similar wording."""
    groups: list[dict[str, Any]] = []
    for a in st.fresh:
        for p in judge.majors(a.get("verdict"), a["x_left_out"], st.ctx.faint):
            key = (p.get("item") or "").lower(), p["type"]
            w = _words(p["text"])
            for g in groups:
                same = (key[0] and g["key"] == key) or (
                    not key[0] and not g["key"][0] and len(w & g["w"]) / max(1, len(w | g["w"])) >= 0.3
                )
                if same and a["n"] not in g["paints"]:
                    g["paints"].append(a["n"])
                    break
            else:
                groups.append({"key": key, "w": w, "paints": [a["n"]], "p": p})
    return [
        f"{g['p'].get('item') or g['p']['part']}: {g['p']['type']} in {len(g['paints'])} paints "
        f"({g['p']['text'][:120]})"
        for g in groups
        if len(g["paints"]) >= 2
    ]


def result(ctx: ShotCtx, st: ShotState) -> dict[str, Any]:
    best = max(st.attempts, key=rank) if st.attempts else None
    if best is None:
        outcome = "needs_look" if st.stopped_by in RESUMES else "failed"
    else:
        outcome = "pass" if best["x_status"] == "pass" else "needs_look"
    problems = []
    if best and best.get("verdict"):
        waived = {judge._norm(x) for x in [*best["x_left_out"], *ctx.faint]}
        problems = [
            p
            for p in best["verdict"]["problems"]
            if not (p["type"] == "missing" and judge._norm(p.get("item", "")) in waived)
        ]
    elif best:
        problems = [
            {
                "severity": "major",
                "part": "view",
                "type": "framing" if not best["framing"]["ok"] else "other",
                "item": "",
                "text": best.get("x_why", "not judged"),
            }
        ]
    cost = sum(a["cost_usd"] for a in st.attempts) + sum(c.get("cost_usd", 0.0) for c in st.failed_calls)
    res = {
        "schema": spec.tag("result"),
        "shot": ctx.id,
        "outcome": outcome,
        "chosen": best["file"] if best else None,
        "chosen_sha256": best["sha256"] if best else None,
        "problems": problems,
        "left_out": st.left_out,
        "repeated": repeated(st),
        "judge": judge.stamp(),
        "painter": {"model": get_role("painter").model},
        "attempts": sorted(st.attempts, key=lambda a: a["n"]),
        "cost_usd": round(cost, 4),
        "stopped_by": st.stopped_by if outcome != "pass" else None,
    }
    if st.failed_calls:
        res["x_failed_calls"] = st.failed_calls
    return spec.validate(res, "result")


# ---- the breadth-first scheduler -----------------------------------------------------------------------------------
class Budget:
    """steps hold their estimate while they run, so parallel steps cannot together start more than the budget left
    covers (each call still reserves its own estimate in core)."""

    def __init__(self, run: Run):
        self.run, self.lock, self.held = run, threading.Lock(), 0.0

    def take(self, usd: float) -> bool:
        with self.lock:
            left = self.run.budget_left()
            if left is not None and left - self.held < usd - 1e-9:
                return False
            self.held += usd
            return True

    def give(self, usd: float) -> None:
        with self.lock:
            self.held = max(0.0, self.held - usd)


def _in_view(o: dict[str, Any]) -> bool:
    """an object whose projected box (not clipped to the frame) overlaps the frame; no box: wholly behind the camera."""
    b = o.get("bbox")
    return bool(b) and b[2] > 0 and b[0] < 1 and b[3] > 0 and b[1] < 1


def semantic_inputs(ctx: ShotCtx) -> dict[str, Any]:
    """everything that decides what this view should look like and how it is prompted, as data: the camera, the
    objects in the frame with their geometry and their spec entries, the rooms they stand in, the style and the view
    outside. No rendered pixels: the clay is not byte-identical between two renders of the same scene, so hashing it
    would repaint a view whose inputs did not change. Object keys are left out too (they renumber when any object is
    added), and so are objects outside the frame (they cannot change this picture)."""
    meta, sc = ctx.passes.meta, ctx.scene
    objs = sorted(
        (
            {k: o.get(k) for k in ("spec", "ref", "part", "side", "seg", "opening", "kind", "room", "glass")}
            | {k: o.get(k) for k in ("dist", "bbox", "center")}
            | {"entry": sc.entry_of(o["spec"], o.get("ref"))}
            for o in meta["objects"]
            if _in_view(o)
        ),
        key=lambda o: json.dumps(o, sort_keys=True),
    )
    rooms = {r for r in [ctx.shot.get("room"), *(o["room"] for o in objs)] if r and r != "outside"}
    return {
        "shot": {k: ctx.shot.get(k) for k in ("room", "at", "eye", "heading", "pitch", "lens", "kind", "doors")},
        "camera": meta["camera"],
        "resolution": meta["resolution"],
        "depth": meta["depth"],
        "objects": objs,
        "rooms": {r: sc.room(r) for r in sorted(rooms)},
        "style": sc.style,
        "view_outside": (sc.site.get("context") or {}).get("view"),
    }


def fingerprint(ctx: ShotCtx) -> str:
    """identifies this view's inputs: the old attempts of a view are kept while it stays the same (spec 04, 4)."""
    blob = {
        "inputs": semantic_inputs(ctx),
        "prompt_rules": sha256_bytes("\n".join([C.RULES, C.RULES_LEFT_OUT, C.RULES_LAMPS, C.FRAMING]).encode()),
        "edit_prompt": sha256_bytes(FIX_PROMPT.encode()),
        "judge": judge.prompt_sha256(),
        "painter": get_role("painter").model,
        "judge_model": get_role("judge").model,
    }
    return sha256_bytes(json.dumps(blob, sort_keys=True).encode())


def run_loop(
    ctxs: list[ShotCtx], cap: int = CAP, edits: int = EDITS, workers: int = 4, say: Callable[[str], None] = print
) -> dict[str, dict[str, Any]]:
    """render every shot; returns shot -> result. Results are written as each shot finishes."""
    if not ctxs:
        return {}
    run = ctxs[0].run
    states = {c.id: ShotState(c, fingerprint(c)) for c in ctxs}
    budget = Budget(run)
    results: dict[str, dict[str, Any]] = {}
    stop_all = threading.Event()  # the account is out of credit
    judge_down = threading.Event()  # the judge model cannot be reached

    def finish(st: ShotState, stopped_by: str | None) -> None:
        st.done, st.stopped_by = True, stopped_by
        st.save()
        res = result(st.ctx, st)
        write_json(st.ctx.dir / "result.json", res)
        results[st.ctx.id] = res
        say(
            f"{st.ctx.id}: {res['outcome']}"
            + (f" (stopped by {stopped_by})" if stopped_by else "")
            + f", {len(st.attempts)} attempts, ${res['cost_usd']:.3f}"
        )

    def do(st: ShotState, step: Step) -> None:
        try:
            if judge_down.is_set():  # another shot found it out this round: buy nothing more
                st.stopped_by = "judge"
                return
            if step.kind == "judge":
                assert step.parent
                rejudge(st.ctx, st, step.parent)
            elif step.kind == "edit":
                attempt(st.ctx, st, "edit", step.parent)
            else:
                with ThreadPoolExecutor(step.n if PARALLEL else 1) as pool:
                    for f in [pool.submit(attempt, st.ctx, st, "paint") for _ in range(step.n)]:
                        f.result()
        except openrouter.CreditError:
            st.stopped_by = "credit"
            stop_all.set()
        except BudgetExceeded:
            st.stopped_by = "budget"
        except JudgeUnavailable:
            st.stopped_by = "judge"
            judge_down.set()
        finally:
            budget.give(step.usd())
        for a in [] if step.kind == "judge" else st.attempts[-step.n :]:
            say(
                f"{st.ctx.id}: {a['kind']} {a['file']} -> {a['x_status']}"
                + (f" ({a.get('x_why')})" if a.get("x_why") else "")
            )

    for st in states.values():
        if st.done:
            finish(st, st.stopped_by)
    while True:
        open_ = [s for s in states.values() if not s.done]
        if not open_:
            break
        open_.sort(key=lambda s: (s.paints_made() > 0, len(s.attempts)))
        jobs: list[tuple[ShotState, Step]] = []
        for st in open_:
            if st.stopped_by in RESUMES or stop_all.is_set() or judge_down.is_set():
                finish(st, st.stopped_by or ("credit" if stop_all.is_set() else "judge"))
                continue
            step = st.next_step(cap, edits)
            if step is None:
                finish(st, None if any(a["x_status"] == "pass" for a in st.attempts) else "cap")
            elif not budget.take(step.usd()):
                finish(st, "budget")
            else:
                jobs.append((st, step))
        if jobs:
            with ThreadPoolExecutor(max(1, min(workers, len(jobs)))) as pool:
                for f in [pool.submit(do, st, step) for st, step in jobs]:
                    f.result()
    return results
