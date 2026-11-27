# SPEC 00: System

Status: draft for review (27 Nov 2026). Component specs: `01-plan-reading.md` to `05-report-and-packaging.md`.
Interfaces between components: `docs/CONTRACTS.md`.

## 1. Problem

Someone with a floor plan (buying, renting, renovating) cannot see the home. Image models can paint photoreal rooms,
but on their own they invent geometry: extra doors, missing windows, rooms the wrong size. Plan Your Dreams keeps the
geometry exact by building the home in 3D from the plan first and using the image model only for surfaces and light,
then checks every image against the 3D model before showing it.

An earlier private prototype (one apartment, nine views, a few hundred paints graded by a person) proved the
approach and produced most of the lessons in these specs. Its code was specific to one home; this project is the
general version.

## 2. Goals (v1)

1. Input: one storey's floor plan as an image or PDF; optional brief (free text), style name and reference images.
2. Output: at least one daytime photoreal image per room (more for large or multi-use rooms), a PDF, a review page.
3. Faithful: walls, windows, doors and main furniture match the plan.
4. Honest: an image that fails its checks is flagged as such, never presented as right.
5. Bounded: a run has a budget and stops at it.
6. Portable: driven from an agent host (Codex and Claude Code first) or headless. End users install Blender and
   provide an OpenRouter key; everything else installs itself.
7. Inspectable and resumable: every intermediate result is a file; any stage can be rerun alone; hand edits to a
   spec file are respected by later stages.

Non-goals for v1: video, night scenes, multiple storeys, millimetre accuracy (5 cm is enough), a hosted service or
GUI, training or fine-tuning models, photoreal rendering inside Blender.

## 3. Success bar

On a plan the pipeline was not tuned on:
- an acceptable image for at least 80% of rooms. Acceptable = no major problem: walls, windows, doors and main
  furniture right; decor may differ. The judge uses the same line, so its verdicts and a person's are comparable;
- every room that misses is flagged in the PDF with its best attempt;
- about $3 of model spend and 1 hour unattended per apartment.

Each component also has its own measurable targets (in its spec), so most progress can be checked without paying
for images or asking a person.

## 4. Architecture

```mermaid
flowchart LR
  P[plan image or PDF] --> R[read-plan] --> PJ[plan.json]
  PJ --> D[design] --> DJ[site / style / furnish.json]
  PJ --> C[cameras] --> SJ[shots.json]
  DJ --> C
  PJ & DJ & SJ --> B[build: Blender] --> PS[passes per shot]
  PS --> RE[render: compile, paint, check, judge, loop] --> RS[result per shot]
  RS --> RP[report] --> PDF[report.pdf + review.html]
```

- **Stages** read and write files in one run folder. A stage depends only on the contracts (`pyd/spec`) and the
  shared core (`pyd/core`), never on another stage's code. That is what lets five people (or sessions) build them in
  parallel and lets any stage be replaced.
- **Code does geometry, models do reading and judging.** Each stage is mostly deterministic code; where judgement is
  needed (read a room label, propose furniture for a brief, judge a painted image) the stage issues a *task card*
  with an output schema, and code validates the answer.
- **Two adapters** isolate the outside world: Blender (a headless subprocess) and OpenRouter (one HTTP client). A
  new Blender version or a different model provider touches one module each.
- **Front ends:** the `pyd` CLI, and a skill that lets an agent host drive the CLI conversationally.

| Stage | Code | Model steps (task cards) | Spec |
|---|---|---|---|
| read-plan | raster/vector geometry, scale solver, validators | sheet triage, labels and dimensions, legend, symbols | 01 |
| design | defaults, furniture layout engine, validators | style from brief, furniture adjustments from brief | 02 |
| cameras | candidate generation and 2D visibility scoring | none | 02 |
| build | geometry, Blender scene, passes, line art | none | 03 |
| render | inventory, prompt compiler, framing check, loop | paint (image model), judge (vision model) | 04 |
| report | PDF and review page | none | 05 |

## 5. Decisions

Each decision names the alternative and the project constraint that settled it.

**D1. State is a run folder of JSON files.** Alternative: SQLite or an in-memory workflow engine. Settled by: agents
and people must be able to read and hand-edit every intermediate; stages run in different processes (Blender's own
Python included); runs must resume after a crash or a budget stop. Atomic writes; one stage writes a file at a time.

**D2. Contracts are JSON Schema files.** Alternative: pydantic models. Settled by: the Blender side runs Blender's
bundled Python with no third-party packages, and the same schemas are handed to models as output schemas for task
cards. Python code may wrap them in typed helpers, but the schema is the source of truth.

**D3. A Python CLI owns the pipeline; the agent host is a front end.** Alternatives: LangGraph; an agent SDK as the
orchestrator; host-native workflows. Settled by: it must work in any agent host and headless, and the expensive,
fiddly parts (geometry, Blender, image loops) need ordinary tests, not an agent in the loop.

**D4. Judgement steps are task cards with two executors.** `host`: the agent running the skill answers the card
(using the host's models, no extra cost). `openrouter`: the CLI calls a model for the card's tier (headless runs and
evals). Validators are the same either way, so a weaker host model gets caught and retried, not trusted.

**D5. Blender is a headless subprocess with a thin, stdlib-only script.** Settled by: Blender's Python cannot
reliably install packages and changes between versions. Geometry is computed in normal Python (unit-testable
without Blender); the Blender script only instantiates meshes, materials, lights and cameras and renders passes.
Image analysis (line art, inventory) runs in normal Python with numpy.

**D6. Paint-over with a general image-edit model, steered by a compiled prompt.** The painter gets the clay render
with edge lines plus a prompt compiled from scene data (only what is visible, where it is, how big). Alternatives
tried in the prototype: hand-written prompts per home (objects from other rooms appeared), depth and edge
ControlNet models (not offered through OpenRouter; through another provider they kept geometry but lost material
and light quality), depth and normal maps or colour-coded ID maps as extra inputs (no gain). Settled by: best
faithfulness per dollar with a single key.

**D7. Every image is checked cheaply first, then judged, inside a bounded loop.** A free code check rejects framing
drift (the most common failure: the model zooms out). A vision judge then compares the paint with a checklist from
the scene. Small problems get one targeted edit; big ones get a repaint; caps per shot. The judge is calibrated
against human labels before its verdicts are trusted (prototype: caught 28 of 30 bad images; 5 of 7 passes right).

**D8. OpenRouter is the only model gateway.** One key, many models, real cost per call in the response. Models are
chosen per role (`pyd/core/models.py`) and re-chosen with the calibration data when better ones appear.

**D9. Plan reading combines computer vision and a vision model, measured on synthetic plans.** Code measures walls,
openings and scale; the model reads text, legends and symbols. No floor plan dataset has a licence compatible with
an MIT repo, so we draw our own plans from known specs and measure the round trip.

**D10. Small, permissive dependencies.** Python 3.11+, uv, numpy, Pillow, jsonschema, shapely, OpenCV (headless),
pypdfium2, reportlab. HTTP through the standard library: one endpoint does not justify a provider SDK. Licences must
allow MIT distribution (PyMuPDF, AGPL, is excluded).

## 6. Cross-cutting rules

- **Validate at every boundary.** `Run.save` validates against the schema; `pyd/spec/checks.py` adds the checks a
  schema cannot express (a door inside its wall, an item inside its room). Stages validate their inputs on load.
- **Rerunnable stages.** A stage overwrites only its own outputs. Paid work is cached by its inputs (render: a paint
  for the same prompt version and inputs is not paid for twice).
- **Money.** Every paid call goes through `pyd/core/openrouter.py`, which records the real cost in `ledger.jsonl`
  and refuses calls past the run's budget. Stages estimate cost before starting long loops.
- **Assumptions are explicit.** Anything the plan does not say goes in `plan.json` `unknowns` with the value used;
  entries carry provenance and confidence where they came from a model.
- **The user's explicit choices win.** A user-directed camera or a hand-edited spec is never changed by a later
  stage; at most it gets a warning.
- **Fix the pipeline, not the instance.** A defect found in review becomes a general rule, check or test, never a
  per-image prompt tweak.
- **Errors say what to do.** Missing Blender, missing key, budget reached, invalid spec: one line naming the fix.
- **Secrets and privacy.** The key is read from the environment or `~/.config/plan-your-dreams/.env`, never written
  to a run folder or log. Inputs go only to OpenRouter. No telemetry.
- **Platforms.** macOS first; Linux and Windows by design (pathlib, Blender discovery per OS).

## 7. Testing and evaluation

| Level | What | Cost | When |
|---|---|---|---|
| Unit | pure functions: geometry, scale solver, inventory, compiler, layout | free | every change |
| Contract | example files against schemas and cross checks | free | every change |
| Prompt checks | invariants on compiled prompts (no hidden part described, no visible item called cut off ...) | free | every change |
| Blender | build the sample, check passes and object coverage (`@pytest.mark.blender`) | free, ~1 min | before merge |
| Plan eval | round trip over synthetic plans: wall IoU, opening recall, scale error | cents | per plan-reading change |
| Judge calibration | judge verdicts vs human labels | ~$0.01 per image | when judge or painter changes |
| End to end | sample plan to PDF, rooms acceptable, cost, time | ~$2-3 | per milestone |

Paid tests are opt-in (`@pytest.mark.paid`, `PYD_ALLOW_PAID=1`).

## 8. Milestones

1. M0 contracts and shared core (done).
2. M1 components in parallel against the sample apartment's hand-written specs.
3. M2 integration: sample specs to PDF.
4. M3 end to end from the sample's drawn plan.
5. M4 a real plan kept outside the repo, then at most two quality rounds against the success bar.
6. M5 package and release v0.1.

## 9. Open questions

- How a host executor should pick a model per tier in hosts without sub-agents.
- Image model availability changes on OpenRouter: the calibration set decides replacements, but it is small.
- Windows support for the Blender subprocess is untested.
