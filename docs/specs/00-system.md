# SPEC 00: System

Status: M0 built (27 Nov 2026). Component specs: `01-plan-reading.md` to `05-report-and-packaging.md`.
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
5. Bounded: a run has a budget (3 USD unless `--budget` or `--no-budget` says otherwise) and stops at it.
6. Portable: driven from an agent host (Codex and Claude Code first) or headless. End users install Blender and
   provide an OpenRouter key; everything else installs itself.
7. Inspectable and resumable: every intermediate result is a file; any stage can be rerun alone; hand edits to a
   spec file are respected by later stages.

Non-goals for v1: video, night scenes, exterior views, multiple storeys, millimetre accuracy (5 cm is enough), a
hosted service or GUI, training or fine-tuning models, photoreal rendering inside Blender.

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
  P[plan image or PDF] --> R[plan] --> PJ[plan.json]
  PJ --> D[design] --> DJ[site / style / furnish.json]
  PJ --> C[cameras] --> SJ[shots.json]
  DJ --> C
  PJ & DJ & SJ --> B[build: Blender] --> PS[passes per shot]
  PS --> RE[render: compile, paint, check, judge, loop] --> RS[result per shot]
  RS --> RP[report] --> PDF[report.pdf + review.html]
```

- **Stages** read and write files in one run folder. A stage depends only on the contracts (`plan_your_dreams/spec`)
  and the shared core (`plan_your_dreams/core`), never on another stage's code. That is what lets five sessions build
  them in parallel and lets any stage be replaced.
- **Code does geometry, models do reading and judging.** Each stage is mostly deterministic code; where judgement is
  needed (read a room label, propose furniture for a brief, judge a painted image) the stage issues a *task card*
  with an output schema and a check, and code validates the answer.
- **Adapters** isolate the outside world: Blender (a headless subprocess, `core/tools.py`) and the model executors
  (`core/executors.py`: OpenRouter's HTTP API in `core/openrouter.py`, or a subscription CLI such as Claude Code). A new
  Blender version or model provider touches one module.
- **Front ends:** the `dreams` CLI, and a skill that lets an agent host drive the CLI conversationally.

| Stage | Code | Model steps | Spec |
|---|---|---|---|
| plan | registration to the ink, scale from printed dimensions, snapping, plausibility checks | the structured reading (reader v2), a redraw check by a second model family; reader v1: triage, labels, symbols | 01 |
| design | defaults, furniture layout engine, validators | style from brief, furniture adjustments from brief | 02 |
| cameras | candidate generation and 2D visibility scoring | none | 02 |
| build | geometry, Blender scene, passes, line art | none | 03 |
| render | inventory, prompt compiler, framing check, loop | paint (image model), judge (vision model) | 04 |
| report | PDF and review page | none | 05 |

## 5. AI engineering

The model calls are where this pipeline is most likely to be wrong, cost money or drift silently, so they get the same
engineering as the geometry: every call is accountable, every judgement is checked, and every model choice is measured.

**Roles, not model names.** Stages ask for a role; `core/models.py` maps it to a model.

| Role | Does | Measured by | Host may answer |
|---|---|---|---|
| `plan_reader` | reader v2: the whole plan as structure (walls, doors, glazing, rooms, structure, fixtures) | plan-real eval | no |
| `plan_verifier` | reader v2: compare a clean redraw with the original, list differences | plan-real eval | no |
| `plan_triage` | reader v1: find the plan on the sheet, legend, scale bar | plan-reading eval | no |
| `plan_text` | reader v1: room labels, dimensions, symbols | plan-reading eval | no |
| `designer` | style from the brief, furnishing adjustments | (taste: not measured) | yes |
| `judge` | compare a paint with the scene's checklist | judge calibration vs human labels | no |
| `painter` | paint over the clay render | end-to-end acceptance | no |

A measured role always runs on its pinned model, so its numbers stay true. Only unmeasured roles may be answered by
the agent host (with its own model, at no extra cost); a run says whether the host answers its cards.

**Executors: the same role, a different transport.** How a call reaches the pinned model is the role's executor
(`core/executors.py`), decided per call: `DREAMS_EXECUTOR_<ROLE>`, else `DREAMS_EXECUTOR`, else the first available
for the model's family (`codex` is never picked this way).

| Executor | Serves | Billing | Status |
|---|---|---|---|
| `claude` | Claude models, through headless Claude Code (`claude -p`) on the user's Claude login | the user's subscription | default for Claude models when the CLI is logged in |
| `codex` | OpenAI models, through `codex exec` on a ChatGPT plan | the user's subscription | experimental and unconfined (a read-only sandbox still lets the agent read any file, and its config loads); only with an explicit `DREAMS_EXECUTOR[_<ROLE>]=codex`; a seam with a test double, untested against the real CLI |
| `openrouter` | every model | per call, from the key | default for everything else, and the fallback (never a silent one, see below) |

Why: a user who already pays for Claude or ChatGPT should not pay again per token for the same model, and Opus reads
are the plan reader's main cost. The claude executor keeps each call lean (its own short system prompt instead of
Claude Code's, only the Read tool, no session saved, no settings, CLAUDE.md or MCP servers loaded), passes images as
files in a fresh temporary folder and refuses an answer given without opening every image. The prompt goes to the CLI on
stdin (never in argv), and every `@` in it is replaced by a full-width look-alike, because Claude Code turns an
`@path` into a file attachment that the read check cannot see. On Windows a `.cmd`/`.bat` shim is refused (install the
native binary). A subscription call is recorded
like any other, with tokens, the served model, `billing: subscription`, `usd` 0 and the API-equivalent cost in
`usd_equiv`; it reserves nothing against the run budget. That holds only for a Claude.ai login (`claude auth status`
says `authMethod: claude.ai`); a CLI logged in with an API key, a key helper or a cloud provider is billed per token, so
its calls are recorded as `billing: api` and reserve and settle against the run budget like an OpenRouter call. A usage limit stops the stage like a credit error.

The executor is part of what is measured: eval results record each role's executor, a calibration entry matches only
the same model, executor and prompt, and a cached card answer is reused only from the same executor. `dreams doctor`
shows which executor each role uses and whether that costs money.

**No silent paid fallback.** When a role prefers a subscription executor and it is unavailable (the `claude` CLI
missing or logged out), its calls go to OpenRouter and cost money. That is announced once per role and process on
stderr (the role, the reason, that calls are now paid and the estimated cost per call), recorded as `fallback` in every
call record it covers, and shown by `dreams doctor` ("FALLBACK ... paid"). Forcing an executor with
`DREAMS_EXECUTOR[_<ROLE>]` is a choice, not a fallback. A failed call never overwrites a good cached task card: its
failure is written to `tasks/<id>.failed` and the card and its answer stay as they were.

**Every call is a record.** Whatever the executor, `calls/<id>.json` holds the full request text, input file hashes, parameters, the reply,
the model that actually served it, the generation id, token usage, real cost and latency, and is written even when
the call fails. `ledger.jsonl` adds one line per call. A bad image or a wrong reading can be traced to the exact
prompt and model, and a run's cost is a sum, not an estimate.

**Judgement is governed.** A task card carries an output schema; structured output is requested from the provider and
the answer is validated anyway. The stage adds a semantic `check` (a wall inside the sheet, a sofa inside its room).
A rejected answer goes back with the reasons, up to three attempts; unparseable or cut-off replies are retried;
budget and credit errors stop at once. Answers are cached by a hash of everything that shaped them, so a rerun never
pays twice and a changed prompt never reuses an old answer.

**Evals decide models and prompts.** Each measured role has an eval (`dreams eval`) whose result pins the git commit,
dataset hash, models, prompt hashes, metrics and cost. The judge is trusted only when its model and prompt hash match
a calibration entry (at least 100 human labels, at least 30 of them good); otherwise results say "uncalibrated".
Human labels are keyed by image content hash, so they cannot attach to the wrong image.

**Money is bounded.** Each OpenRouter call reserves its estimated cost against the run budget before it is sent (thread-safe,
so parallel paints cannot overshoot together) and settles the real cost after. A call can still cost more than its
estimate, so a run can end above its cap by that difference; each card's `max_tokens` (set from measured reply
lengths) keeps it to cents. A budget is a finite number, 0 or more; `dreams new` defaults to 3 USD and `dreams eval`
to 1 USD, `--no-budget` lifts the cap, and `dreams budget <run> [usd]` shows or changes it. Plan reading is bounded by
input size too: a page is scaled down to 7200 px on its longest side and read in at most 9 tiles. Render spreads the budget breadth first: every shot gets a first paint before any shot gets a retry.

## 6. Decisions

Each decision names the alternative and the project constraint that settled it.

**D1. State is a run folder of JSON files.** Alternative: SQLite or a workflow engine. Settled by: agents and people
must be able to read and hand-edit every intermediate; stages run in different processes (Blender's Python
included); runs must resume after a crash or a budget stop. Atomic writes; each file has one writer.

**D2. Contracts are JSON Schema, generated from one script.** Alternative: pydantic models. Settled by: the same
schema is the model's structured-output schema, the reference for a person hand-editing a file, and the validator,
so it is the source of truth rather than a by-product of Python classes. `tools/gen_schemas.py` builds them (enums
from `kinds.json`) and a test keeps the committed files in sync. Strict objects with `x_` extension fields: a typo
fails loudly, an experiment does not need a schema change.

**D3. A Python CLI owns the pipeline; the agent host is a front end.** Alternatives: LangGraph; an agent SDK as the
orchestrator; host-native workflows. Settled by: it must work in any agent host and headless, and the expensive,
fiddly parts (geometry, Blender, image loops) need ordinary tests, not an agent in the loop. Exit codes are part of
the interface (`docs/CONTRACTS.md`), so a host can react to "tasks pending" or "budget reached" without parsing text.

**D4. Judgement steps are task cards with two executors, chosen per role.** Alternative: let the host answer
everything when one is present. Settled by: measured roles must use the model their eval measured, or the numbers
mean nothing; taste (style, furnishing) is not measured and the host's model is free. Validators and checks are the
same for both executors, so a weaker host answer is caught and returned, not trusted.

**D5. Blender is a headless subprocess with a thin, stdlib-only script.** Settled by: Blender's Python cannot
reliably install packages and changes between versions. Geometry is computed in normal Python (unit-testable without
Blender); the Blender script only instantiates meshes, materials, lights and cameras and renders passes. A failed
script fails the stage (`--python-exit-code 1`, return code checked, log kept).

**D6. Paint-over with a general image-edit model, steered by a compiled prompt.** The painter gets the clay render
with edge lines plus a prompt compiled from scene data (only what is visible, where it is, how big). Alternatives
tried in the prototype: hand-written prompts per home (objects from other rooms appeared), depth and edge ControlNet
models (not offered through OpenRouter; elsewhere they kept geometry but lost material and light quality), depth,
normal or colour-coded ID maps as extra inputs (no gain). Settled by: best faithfulness per dollar with one key.

**D7. Every image is checked cheaply first, then judged, inside a bounded loop.** A free code check rejects framing
drift (the most common failure: the model zooms out). A vision judge then compares the paint with a checklist from
the scene. Small problems get one targeted edit; big ones a repaint; caps per shot. In the prototype the judge caught
28 of 30 bad images and passed 5 of 7 good ones.

**D8. OpenRouter is the only model gateway.** One key, many models, the real cost of each call in the response.

**D9. Plan reading combines computer vision and a vision model, measured on drawn plans.** Code measures walls,
openings and scale; the model reads text, legends and symbols. No floor plan dataset has a licence compatible with an
MIT repo, so we draw sheets from hand-made plan specs in several drafting styles and measure the round trip; a public
dataset is a download-on-demand held-out check, never committed.

**D10. Stages are make-like.** Core records input and output hashes per stage, skips stages that are up to date,
uses files a person provided, keeps hand edits and refuses to overwrite one silently. Alternative: always rerun
everything. Settled by: paid stages, and people correcting a plan reading by hand.

**D11. Small, permissive dependencies.** Python 3.11+, uv, numpy, Pillow, jsonschema, shapely, OpenCV (headless),
pypdfium2, reportlab. HTTP through the standard library: one endpoint does not justify a provider SDK. Licences must
allow MIT distribution (PyMuPDF, AGPL, is excluded).

## 7. Cross-cutting rules

- **Validate at every boundary.** `Run.save` validates against the schema; `spec/checks.py` adds the checks a schema
  cannot express (a door inside its wall, an item inside its room, a camera clear of door leaves).
- **One meaning per field.** Shared geometry and defaults live in `core/geom.py`; no stage re-derives them.
- **The user's explicit choices win.** A user-directed camera or a hand-edited spec is never changed by a later
  stage; at most it gets a warning.
- **Fix the pipeline, not the instance.** A defect found in review becomes a general rule, check or test, never a
  per-image prompt tweak.
- **Errors say what to do.** Missing Blender, missing key, budget reached, invalid spec: one line naming the fix, and a
  distinct exit code.
- **Secrets and privacy.** The key is read from the environment or `~/.config/plan-your-dreams/.env`, never written
  to a run folder, record or log. Inputs go to OpenRouter, and to the host agent for the cards it answers. No
  telemetry.
- **Platforms.** macOS first; Linux and Windows by design (pathlib, utf-8 everywhere, Blender discovery per OS); CI
  runs the free tests on all three.

## 8. Testing and evaluation

| Level | What | Cost | When |
|---|---|---|---|
| Unit | geometry, scale solver, inventory, compiler, layout | free | every change |
| Core | calls, task runner, budget and stage protocol against a fake OpenRouter | free | every change |
| Contract | schemas in sync, examples and fixtures against schemas and cross checks | free | every change |
| Prompt checks | invariants on compiled prompts (no hidden part described, no visible item called cut off) | free | every change |
| Blender | build the sample, check passes and object coverage (`@pytest.mark.blender`) | free, about 1 min | before merge |
| Plan eval | round trip over drawn plans: wall IoU, opening recall, scale error | cents | per plan-reading change |
| Judge calibration | judge verdicts vs human labels | about $0.01 per image | when judge or painter changes |
| End to end | sample plan to PDF: rooms acceptable, cost, time | about $2-3 | per milestone |

Paid tests are opt-in (`@pytest.mark.paid`, `DREAMS_ALLOW_PAID=1`). Shared fixtures let downstream components start
before upstream ones exist: `tests/fixtures/passes-minimal/` (what build writes) and `tests/fixtures/render-minimal/`
(what render writes).

## 9. Milestones

1. M0 contracts, shared core, task runner, evals harness, stage protocol, CLI, fixtures (done).
2. M1 components in parallel against the sample apartment's hand-written specs and the fixtures.
3. M2 integration: sample specs to PDF.
4. M3 end to end from the sample's drawn plan.
5. M4 a real plan kept outside the repo, then at most two quality rounds against the success bar.
6. M5 package and release v0.1.

## 10. Open questions

- Image model availability changes on OpenRouter: the calibration set decides replacements, but it is small.
- Windows support for the Blender subprocess is untested.
