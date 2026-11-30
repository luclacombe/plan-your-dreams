"""Generate the JSON Schemas in plan_your_dreams/spec/ from this file.

The schemas are the contract; this script only keeps them consistent (shared definitions, strict objects, kind
enums taken from kinds.json). `tests/test_schemas.py` fails when the committed schemas differ from what this script
writes, so edit here and rerun:

    uv run python tools/gen_schemas.py
"""

from __future__ import annotations

import json
from pathlib import Path

SPEC = Path(__file__).resolve().parent.parent / "plan_your_dreams" / "spec"
VERSION = "0.1"
KINDS = json.loads((SPEC / "kinds.json").read_text(encoding="utf-8"))["kinds"]
FIXTURE_KINDS = sorted(k for k, v in KINDS.items() if v["category"] == "fixture")
ITEM_KINDS = sorted(k for k, v in KINDS.items() if v["category"] != "fixture")
ROOM_KINDS = [
    "living",
    "kitchen",
    "living_kitchen",
    "dining",
    "bedroom",
    "bathroom",
    "toilet",
    "hall",
    "corridor",
    "storage",
    "utility",
    "study",
    "balcony",
    "terrace",
    "loggia",
    "garden",
    "other",
]
OPENING_KINDS = ["door", "front_door", "double_door", "sliding_door", "glass_door", "window", "opening"]
DOOR_KINDS = ["door", "front_door", "double_door"]
HEATING = ["underfloor", "radiators", "convector_pits", "mixed", "unknown"]
OBJECT_KINDS = [
    "wall",
    "floor",
    "ceiling",
    "door_leaf",
    "door_frame",
    "window_frame",
    "glass",
    "railing",
    "fixture",
    "furniture",
    "decor",
    "light",
    "outdoor",
    "context",
    "other",
]
ROLES = ["plan_triage", "plan_text", "plan_reader", "plan_verifier", "designer", "judge", "painter"]
EXECUTORS = ["openrouter", "claude", "codex"]
PROBLEM_TYPES = ["missing", "added", "moved", "resized", "changed", "duplicated", "framing", "style", "other"]


# ---- helpers -------------------------------------------------------------------------------------------------------
def ref(name: str) -> dict:
    return {"$ref": f"#/$defs/{name}"}


def s(**kw) -> dict:
    return {"type": "string", **kw}


def num(**kw) -> dict:
    return {"type": "number", **kw}


def pos(**kw) -> dict:
    return {"type": "number", "exclusiveMinimum": 0, **kw}


def nonneg(**kw) -> dict:
    return {"type": "number", "minimum": 0, **kw}


def integer(**kw) -> dict:
    return {"type": "integer", **kw}


def boolean(**kw) -> dict:
    return {"type": "boolean", **kw}


def arr(items: dict, **kw) -> dict:
    return {"type": "array", "items": items, **kw}


def enum(values: list, **kw) -> dict:
    return {"enum": list(values), **kw}


def nullable(schema: dict) -> dict:
    return {"anyOf": [schema, {"type": "null"}]}


def obj(props: dict, required: list | tuple = (), **kw) -> dict:
    """a strict object: unknown fields are errors, except extension fields named x_<anything>."""
    return {
        "type": "object",
        "properties": props,
        "required": list(required),
        "additionalProperties": False,
        "patternProperties": {"^x_": {}},
        **kw,
    }


def string_map(values: dict | None = None, keys: list | None = None, **kw) -> dict:
    m = {"type": "object", "additionalProperties": values or s(), **kw}
    if keys:
        m["propertyNames"] = {"enum": keys}
    return m


COMMON = {
    "id": s(pattern="^[a-z0-9][a-z0-9_-]*$"),
    "sha256": s(pattern="^[0-9a-f]{64}$"),
    "xy": arr(num(), minItems=2, maxItems=2),
    "xyz": arr(num(), minItems=3, maxItems=3),
    "polygon": arr(ref("xy"), minItems=3),
    "prov": obj(
        {
            "src": enum(["vector", "raster", "ocr", "vision", "legend", "default", "user", "hand", "derived"]),
            "conf": num(minimum=0, maximum=1),
            "note": s(),
            "call": s(),
        },
        ["src"],
        description="Where a fact came from; call = the model call record id when a model produced it.",
    ),
    "box": obj(
        {"at": ref("xy"), "size": arr(pos(), minItems=3, maxItems=3), "facing": num(), "z": num()},
        ["at", "size", "facing"],
        description="at = footprint centre (m); size = [width across the front, depth front-to-back, "
        "height]; facing = heading (deg) the front faces (kinds.json says what the front is); "
        "z = base height above the floor, default 0.",
    ),
    "texts": string_map(),
    "surfaces": obj({"wall": s(), "floor": s(), "ceiling": s()}),
    "problem": obj(
        {
            "severity": enum(["major", "minor"]),
            "part": enum(["building", "object", "view"]),
            "type": enum(PROBLEM_TYPES),
            "item": s(description="checklist label, or empty"),
            "text": s(),
        },
        ["severity", "part", "type", "text"],
    ),
}


def schema(name: str, title: str, description: str, props: dict, required: list) -> dict:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": f"dreams.{name}/{VERSION}",
        "title": title,
        "description": description,
        **obj({"schema": {"const": f"dreams.{name}/{VERSION}"}, **props}, ["schema", *required]),
    }


S: dict[str, dict] = {}

# ---- plan.json -----------------------------------------------------------------------------------------------------
S["plan"] = schema(
    "plan",
    "PlanSpec",
    "Everything the floor plan says, in metres.",
    {
        "source": obj(
            {
                "file": s(),
                "page": integer(minimum=1),
                "px_per_m": pos(),
                "origin_px": ref("xy"),
                "skew_deg": {"type": "number", "description": "drawing turned counter-clockwise on the page"},
            },
            description=(
                "Plan image px -> metres: turn the page clockwise by skew_deg about its centre (canvas size kept), "
                "then x = (px - ox) / px_per_m, y = (oy - py) / px_per_m."
            ),
        ),
        "storey": obj(
            {
                "ceiling_height": pos(),
                "floor_level": integer(),
                "slab": nonneg(),
                "heating": enum(
                    HEATING,
                    description="how the home is heated, as the plan shows it (legend, notes, symbols); a radiator "
                    "in a home heated another way needs its own symbol",
                ),
            },
            ["ceiling_height"],
        ),
        "walls": arr(
            obj(
                {
                    "id": ref("id"),
                    "a": ref("xy"),
                    "b": ref("xy"),
                    "thickness": pos(),
                    "kind": enum(["exterior", "facade", "party", "interior", "railing", "parapet", "low"]),
                    "height": nullable(pos()),
                    "prov": ref("prov"),
                },
                ["id", "a", "b", "thickness", "kind"],
            )
        ),
        "openings": arr(
            obj(
                {
                    "id": ref("id"),
                    "wall": ref("id"),
                    "kind": enum(OPENING_KINDS),
                    "at": num(description="distance from wall.a to the opening centre along the wall (m)"),
                    "width": pos(),
                    "height": pos(),
                    "sill": nonneg(),
                    "door": obj(
                        {"hinge": enum(["a", "b"]), "swing": s(description="room id the leaf opens into, or outside")},
                        ["hinge", "swing"],
                        description="hinge = the end of the opening nearer wall.a or wall.b",
                    ),
                    "prov": ref("prov"),
                },
                ["id", "wall", "kind", "at", "width", "height"],
            )
        ),
        "rooms": arr(
            obj(
                {
                    "id": ref("id"),
                    "name": s(),
                    "kind": enum(ROOM_KINDS),
                    "polygon": ref("polygon"),
                    "outdoor": boolean(),
                    "printed_area": nullable(pos()),
                    "ceiling_height": pos(),
                    "prov": ref("prov"),
                },
                ["id", "kind", "polygon"],
                description="polygon = clear interior (inside faces of the walls), counter-clockwise",
            )
        ),
        "fixtures": arr(
            obj(
                {
                    "id": ref("id"),
                    "kind": enum(FIXTURE_KINDS),
                    "room": ref("id"),
                    "box": ref("box"),
                    "desc": s(),
                    "parts": ref("texts"),
                    "prov": ref("prov"),
                },
                ["id", "kind", "room", "box"],
            )
        ),
        "points": arr(
            obj(
                {
                    "id": ref("id"),
                    "kind": enum(
                        ["ceiling_light", "wall_light", "socket", "switch", "data", "tv", "thermostat", "other"]
                    ),
                    "at": ref("xy"),
                    "height": nullable(nonneg()),
                    "room": ref("id"),
                    "serves": s(
                        description="what a light point lights (mirror, basin, table): it is placed at that thing, "
                        "not where its symbol is drawn beside it"
                    ),
                    "prov": ref("prov"),
                },
                ["id", "kind", "at"],
            )
        ),
        "unknowns": arr(obj({"field": s(), "value": {}, "reason": s()}, ["field", "reason"])),
        "questions": arr(
            obj(
                {
                    "id": ref("id"),
                    "text": s(description="one question a person can answer by looking at the plan"),
                    "about": arr(s(), description="ids of the plan entries it concerns"),
                    "at": nullable(ref("xy")),
                    "impact": num(minimum=0, maximum=1, description="how visible a wrong answer would be in 3D"),
                    "source": enum(["reader", "check", "verify", "default"]),
                    "kind": enum(
                        ["choice", "yes_no", "number", "position", "text"],
                        description="how it is answered: one of the options, yes or no, a number (unit), a "
                        "position (metres along the element it is about), or free text (recorded, not applied)",
                    ),
                    "unit": s(description="the unit of a number or position answer (m)"),
                    "options": arr(s()),
                    "proposal": {
                        "type": "object",
                        "description": "what is held back until confirmed: {list, item}, the entry to add on yes; "
                        "{action: remove, list, item}, an element verify would remove on yes; {measure}, what the "
                        "scale question asks about",
                    },
                    "default": {
                        "description": "the answer that stands until someone answers (a held entry stays out, a "
                        "proposed removal is not made, the scale stays the model's estimate)"
                    },
                },
                ["id", "text", "impact", "source"],
            ),
            description="open questions for the user, most visible first; held-back entries are not built. "
            "Answers go to plan_answers.json in the run folder, keyed by question id (stable across reruns)",
        ),
    },
    ["storey", "walls", "openings", "rooms"],
)

# ---- site.json / style.json / furnish.json --------------------------------------------------------------------------
S["site"] = schema(
    "site",
    "SiteSpec",
    "What is around the dwelling. The storey level is in plan.json.",
    {
        "dwelling": enum(["apartment", "house", "other"]),
        "storeys_above": integer(minimum=0),
        "north_deg": num(description="plan heading of north"),
        "context": obj({"kind": enum(["city", "suburb", "rural", "waterfront", "other"]), "view": s()}),
        "neighbours": arr(
            obj({"box": ref("box")}, ["box"]),
            description="box z is measured from street level (not the storey floor); box height = building height",
        ),
    },
    ["dwelling"],
)

S["style"] = schema(
    "style",
    "StyleSpec",
    "Look, surfaces, materials and reference images.",
    {
        "name": s(),
        "look": s(description="style paragraph that ends every paint prompt"),
        "daylight": s(),
        "palette": arr(s()),
        "surfaces": ref("surfaces"),
        "by_kind": string_map(ref("surfaces"), ROOM_KINDS, description="surfaces per room kind"),
        "by_room": string_map(ref("surfaces"), description="surfaces per room id (wins over by_kind)"),
        "materials": string_map(
            keys=[*sorted(KINDS), "door", "window_frame", "railing"], description="material per object kind"
        ),
        "refs": arr(obj({"id": ref("id"), "file": s(), "about": s(), "kinds": arr(s())}, ["id", "file", "about"])),
    },
    ["name", "look", "surfaces"],
)

S["furnish"] = schema(
    "furnish",
    "FurnishSpec",
    "Movable furniture, decor and lights.",
    {
        "items": arr(
            obj(
                {
                    "id": ref("id"),
                    "kind": enum(ITEM_KINDS),
                    "room": ref("id"),
                    "box": ref("box"),
                    "desc": s(),
                    "parts": ref("texts"),
                    "params": {"type": "object"},
                    "refs": arr(ref("id")),
                    "layer": enum(["shell", "style", "brief"], description="which design pass added it"),
                    "reason": s(),
                    "prov": ref("prov"),
                },
                ["id", "kind", "room", "box"],
            )
        ),
    },
    ["items"],
)

# ---- shots.json ----------------------------------------------------------------------------------------------------
S["shots"] = schema(
    "shots",
    "ShotSpec",
    "Cameras. heading: 0 = +x, 90 = +y. pitch: degrees, positive looks up. sensor_mm: horizontal sensor width.",
    {
        "resolution": arr(integer(minimum=16), minItems=2, maxItems=2),
        "sensor_mm": pos(),
        "shots": arr(
            obj(
                {
                    "id": ref("id"),
                    "room": ref("id"),
                    "at": ref("xy"),
                    "eye": pos(description="camera height above floor"),
                    "heading": num(),
                    "pitch": num(minimum=-60, maximum=60),
                    "lens": pos(),
                    "kind": enum(["interior", "outdoor"]),
                    "intent": s(),
                    "user_directed": boolean(),
                    "doors": string_map(
                        num(minimum=0, maximum=180),
                        description="opening id -> leaf angle for this shot (0 = closed); "
                        "defaults: front doors closed, other doors 90",
                    ),
                    "score": {"type": "object", "description": "camera planner's score breakdown"},
                    "warnings": arr(s()),
                },
                ["id", "room", "at", "heading", "lens"],
            )
        ),
    },
    ["resolution", "shots"],
)

# ---- passes: objects.json ------------------------------------------------------------------------------------------
S["objects"] = schema(
    "objects",
    "Passes of one shot",
    "Written by build next to the passes of one shot; read by render.",
    {
        "shot": ref("id"),
        "camera": obj(
            {
                "at": ref("xy"),
                "z": num(description="world height of the lens"),
                "heading": num(),
                "pitch": num(),
                "lens": pos(),
                "sensor_mm": pos(),
            },
            ["at", "z", "heading", "pitch", "lens", "sensor_mm"],
        ),
        "resolution": arr(integer(minimum=16), minItems=2, maxItems=2),
        "files": obj(
            {"clay": s(), "id": s(), "id_glass": s(), "depth": s(), "lines": s(), "normal": s()},
            ["clay", "id", "id_glass", "depth", "lines"],
        ),
        "depth": obj(
            {"near": pos(), "far": pos(), "encoding": {"const": "ray-distance-linear-16bit"}},
            ["near", "far", "encoding"],
            description="16-bit grey: value = (far - d) / (far - near) clamped to 0..1, d = distance from the lens "
            "along the ray (not planar z)",
        ),
        "objects": arr(
            obj(
                {
                    "key": integer(minimum=1),
                    "color": arr(integer(minimum=0, maximum=255), minItems=3, maxItems=3),
                    "name": s(),
                    "spec": enum(["plan", "furnish", "site", "context"]),
                    "ref": nullable(
                        s(
                            description="id of the plan / furnish entry this object builds; site neighbours "
                            "are neighbour_<index>"
                        )
                    ),
                    "part": nullable(s(description="seg, lintel, sill, leaf, frame, glass, or a kinds.json part name")),
                    "side": nullable(enum(["left", "right"], description="wall skins: side of the a->b centreline")),
                    "seg": nullable(
                        integer(minimum=0, description="wall skins: index along the wall from a, per side")
                    ),
                    "opening": nullable(s(description="opening id for lintels, sills, leaves, frames and glass")),
                    "kind": enum(OBJECT_KINDS),
                    "room": nullable(s(description="room id, or outside")),
                    "glass": boolean(),
                    "dist": nonneg(),
                    "bbox": nullable(
                        arr(
                            num(),
                            minItems=4,
                            maxItems=4,
                            description="projected box [x0, y0, x1, y1] in frame units (0..1, y down), "
                            "NOT clipped to the frame; null when wholly behind the camera",
                        )
                    ),
                    "behind": boolean(description="part of the box is behind the camera"),
                    "center": ref("xyz"),
                },
                [
                    "key",
                    "color",
                    "name",
                    "spec",
                    "ref",
                    "part",
                    "side",
                    "seg",
                    "opening",
                    "kind",
                    "room",
                    "glass",
                    "dist",
                    "bbox",
                    "behind",
                    "center",
                ],
            )
        ),
    },
    ["shot", "camera", "resolution", "files", "depth", "objects"],
)

# ---- judge verdict, render result, human label ----------------------------------------------------------------------
S["verdict"] = schema(
    "verdict",
    "Judge verdict",
    "The judge's answer for one painted image (the judge task's output schema).",
    {
        "verdict": enum(["pass", "fail"]),
        "score": integer(minimum=0, maximum=10),
        "problems": arr(ref("problem")),
        "faint_items_wrong": arr(
            s(), description="barely visible checklist items painted bigger, clearer, moved or more than once"
        ),
        "notes": s(),
    },
    ["verdict", "score", "problems", "faint_items_wrong"],
)

ATTEMPT = obj(
    {
        "n": integer(minimum=1),
        "kind": enum(["paint", "edit"]),
        "of": nullable(integer(minimum=1)),
        "prompt_version": integer(minimum=0),
        "prompt_sha256": ref("sha256"),
        "file": s(),
        "sha256": ref("sha256"),
        "calls": arr(s(), description="call record ids (paint, judge)"),
        "framing": obj({"zoom": num(), "dx": num(), "dy": num(), "ok": boolean()}, ["zoom", "dx", "dy", "ok"]),
        "verdict": nullable(ref("verdict_inline")),
        "majors": integer(minimum=0),
        "cost_usd": nonneg(),
    },
    ["n", "kind", "prompt_version", "file", "sha256", "calls", "framing", "verdict", "cost_usd"],
)

S["result"] = schema(
    "result",
    "Render result of one shot",
    "render/<shot>/result.json; read by report.",
    {
        "shot": ref("id"),
        "outcome": enum(["pass", "needs_look", "failed"]),
        "chosen": nullable(s(description="paints/<file>.png")),
        "chosen_sha256": nullable(ref("sha256")),
        "problems": arr(ref("problem"), description="open problems of the chosen image"),
        "left_out": arr(s(), description="barely visible items left out of later prompt versions"),
        "repeated": arr(s(), description="majors seen in several paints: likely pipeline causes"),
        "judge": obj(
            {
                "model": s(),
                "prompt_sha256": ref("sha256"),
                "calibration": nullable(s(description="calibration entry id, or null = uncalibrated")),
            },
            ["model", "prompt_sha256", "calibration"],
        ),
        "painter": obj({"model": s()}, ["model"]),
        "attempts": arr(ATTEMPT),
        "cost_usd": nonneg(),
        "stopped_by": nullable(enum(["cap", "budget", "credit", "judge"])),
    },
    ["shot", "outcome", "chosen", "problems", "judge", "painter", "attempts", "cost_usd"],
)

S["label"] = schema(
    "label",
    "Human label",
    "One line of labels.jsonl: a person's verdict on one image, keyed by its content hash.",
    {
        "image_sha256": ref("sha256"),
        "image": s(description="path when labelled, informative only"),
        "shot": s(),
        "run": s(),
        "verdict": enum(["good", "bad"]),
        "notes": s(),
        "labeller": s(),
        "ts": s(),
    },
    ["image_sha256", "verdict"],
)

# ---- model calls, task cards, evals, run ---------------------------------------------------------------------------
S["call"] = schema(
    "call",
    "Model call record",
    "calls/<id>.json: one record per model call, written by core.openrouter or core.executors.",
    {
        "id": s(),
        "ts": s(),
        "role": enum(ROLES),
        "stage": s(),
        "ref": s(description="task id or shot id"),
        "kind": enum(["chat", "image"]),
        "model": s(description="requested"),
        "served": nullable(s()),
        "generation": nullable(s(description="OpenRouter generation id")),
        "params": {"type": "object"},
        "prompt_sha256": ref("sha256"),
        "system_sha256": nullable(ref("sha256")),
        "inputs": arr(
            obj(
                {
                    "path": s(),
                    "sha256": ref("sha256"),
                    "size": arr(integer(minimum=1), minItems=2, maxItems=2, description="[w, h] px as sent"),
                },
                ["path", "sha256"],
            )
        ),
        "request_text": s(),
        "reply_text": nullable(s()),
        "reply_image": nullable(
            obj({"sha256": ref("sha256"), "size": arr(integer(), minItems=2, maxItems=2)}, ["sha256", "size"])
        ),
        "finish_reason": nullable(s()),
        "usage": {"type": "object"},
        "usd": nullable(nonneg()),
        "usd_estimate": nonneg(),
        "usd_equiv": nullable(nonneg(description="API-equivalent cost of a subscription call (not spent)")),
        "executor": enum(EXECUTORS),
        "billing": enum(["api", "subscription"]),
        "fallback": nullable(
            s(description="why this paid call ran: the role's preferred subscription executor was unavailable")
        ),
        "latency_s": nonneg(),
        "attempt": integer(minimum=1),
        "error": nullable(s()),
    },
    [
        "id",
        "ts",
        "role",
        "stage",
        "kind",
        "model",
        "prompt_sha256",
        "inputs",
        "request_text",
        "usd",
        "usd_estimate",
        "latency_s",
        "attempt",
        "error",
    ],
)

S["task"] = schema(
    "task",
    "Task card",
    "tasks/<id>.json: one judgement step, answered by OpenRouter or by the host agent.",
    {
        "id": ref("id"),
        "role": enum(ROLES),
        "stage": s(),
        "prompt": s(description="markdown, or @path in the run"),
        "inputs": arr(obj({"path": s(), "about": s()}, ["path"])),
        "output_schema": {"type": "object"},
        "output": s(description="result path in the run folder"),
        "max_tokens": integer(minimum=1, description="longest reply allowed, in tokens (default 8000)"),
        "input_hash": ref("sha256"),
        "status": enum(["pending", "done", "failed"]),
        "attempts": integer(minimum=0),
        "errors": arr(s()),
        "answered_by": nullable(
            obj(
                {"executor": enum([*EXECUTORS, "host"]), "model": s(), "calls": arr(s())},
                ["executor", "model", "calls"],
            )
        ),
    },
    ["id", "role", "stage", "prompt", "output_schema", "output", "input_hash", "status", "attempts"],
)

S["eval"] = schema(
    "eval",
    "Eval result",
    "evals/results/<name>/<file>.json: one measured run of an eval.",
    {
        "name": s(),
        "created": s(),
        "git": obj({"sha": s(), "dirty": boolean()}, ["sha", "dirty"]),
        "dataset": obj(
            {"name": s(), "sha256": ref("sha256"), "n": integer(minimum=0), "public": boolean()},
            ["name", "sha256", "n", "public"],
        ),
        "models": string_map(description="role -> model"),
        "executors": string_map(description="role -> executor the measured calls ran on"),
        "prompts": string_map(description="name -> sha256"),
        "metrics": {"type": "object"},
        "cost_usd": nonneg(),
        "notes": s(),
    },
    ["name", "created", "git", "dataset", "models", "prompts", "metrics", "cost_usd"],
)

STAGE_STATE = obj(
    {
        "status": enum(["pending", "running", "done", "failed"]),
        "at": s(),
        "note": s(),
        "inputs": string_map(ref("sha256")),
        "outputs": string_map(ref("sha256")),
        "protected": arr(s(), description="outputs provided or edited by hand: never replaced without --force"),
    },
    ["status"],
)
S["run"] = schema(
    "run",
    "Run",
    "run.json at the root of a run folder.",
    {
        "id": s(),
        "created": s(),
        "mode": enum(["auto", "guided"]),
        "executor": enum(["openrouter", "host"]),
        "budget_usd": nonneg(),
        "inputs": obj({"plan": s(), "plan_name": s(), "brief": s(), "refs": arr(s())}),
        "stages": string_map(STAGE_STATE),
    },
    ["id", "mode", "executor"],
)

# verdicts are embedded in attempts without their schema tag
VERDICT_INLINE = {k: v for k, v in S["verdict"].items() if k not in ("$schema", "$id", "title", "description")}
VERDICT_INLINE = {
    **VERDICT_INLINE,
    "properties": {k: v for k, v in VERDICT_INLINE["properties"].items() if k != "schema"},
    "required": [r for r in VERDICT_INLINE["required"] if r != "schema"],
}
COMMON["verdict_inline"] = VERDICT_INLINE


def files() -> dict[str, str]:
    """file name -> text, for every generated file (tests compare this with the committed files)."""
    out = {"common.json": json.dumps({"$defs": COMMON}, indent=1) + "\n"}
    out.update({f"{name}.schema.json": json.dumps(sch, indent=1) + "\n" for name, sch in S.items()})
    return out


def main() -> None:
    for name, text in files().items():
        (SPEC / name).write_text(text, encoding="utf-8")
    print("wrote", ", ".join(sorted(S)))


if __name__ == "__main__":
    main()
