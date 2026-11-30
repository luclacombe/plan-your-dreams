# Plan Your Dreams

Floor plan in, photoreal room renders and a PDF out.

![Floor plan to 3D model to photoreal rooms](docs/img/demo.gif)

<sub>The banner shows the prototype this project grew out of. The images under <a href="#results">Results</a> come
from one automatic run of the current code.</sub>

Give it a floor plan (image or PDF). It reads the plan, builds the home in 3D with Blender, furnishes it, places
cameras, and paints each view into a photoreal image with an image model, checking every image against the 3D model
before it keeps it. You get at least one daytime image per room and a PDF.

Requirements: [uv](https://docs.astral.sh/uv/) (installs Python and the `dreams` tool), [Blender](https://www.blender.org/)
4.2+ and an [OpenRouter](https://openrouter.ai/) API key. Developed on macOS; CI runs the free tests on Linux and Windows too.

**Status: early, works end to end.** The sample plan runs from drawing to PDF for under $2. Real drawings read
fairly well but not yet at the bar this project sets, so the plan step shows you what it read and asks about what it
is unsure of (see [Results](#results)).

## Install

The `dreams` command line does the work; an agent host is an optional front end that drives it conversationally.

```bash
git clone https://github.com/luclacombe/plan-your-dreams
cd plan-your-dreams
uv tool install .          # puts `dreams` on your PATH
```

Give it your OpenRouter key: create `~/.config/plan-your-dreams/.env` in a text editor, with one line in it:

```
OPENROUTER_API_KEY=...
```

Use an editor, not `echo`, so the key stays out of your shell history. The `OPENROUTER_API_KEY` environment variable
works too. The key is never written to a run folder. Then check the setup:

```bash
dreams doctor              # checks Python, uv, Blender, your OpenRouter key and the model roles
```

**Claude Code** (the repository is its own plugin marketplace):

```bash
claude plugin marketplace add luclacombe/plan-your-dreams
claude plugin install plan-your-dreams@plan-your-dreams
```

Note: from a local checkout, give its path instead: `claude plugin marketplace add /path/to/plan-your-dreams`.

Then ask: "render my floor plan". The skill checks `dreams doctor`, asks for the plan, and drives the run.

**Codex** (untested: the manifest is there, but these commands have not been run on a machine with Codex):

```bash
codex plugin marketplace add /path/to/plan-your-dreams
codex plugin add plan-your-dreams@plan-your-dreams
```

Other agent hosts are not supported yet. The skill is one Agent Skills `SKILL.md`
([`skills/plan-your-dreams/`](skills/plan-your-dreams/SKILL.md)); the plugin manifests are `.claude-plugin/` and
`.codex-plugin/`.

## Headless quick start

```bash
dreams new runs/home --plan my-floor-plan.png --brief brief.md   # --mode guided pauses to check
dreams run runs/home                  # every stage in order; stages that are up to date are skipped
dreams status runs/home               # stages, spend, waiting task cards
open runs/home/report/report.pdf      # macOS; use xdg-open on Linux or start on Windows
```

`report/review.html` lets you label images good or bad. Every run is capped at 3 USD of model calls (`--budget N` for
another cap, `--no-budget` for none); `dreams budget runs/home` shows spend and cap, and `dreams budget runs/home 5`
sets a new one. The plan is read once by Claude Opus (on your Claude subscription when the `claude` CLI is logged
in, else on OpenRouter) and checked by a second model. After the plan step, `work/plan/check.html` shows the drawing
next to a clean redraw of what was read, with the open questions; answers go in `plan_answers.json` in the run
folder (the agent skill does this for you), and the next run applies them.

Try the sample apartment: `dreams new runs/demo --from examples/sample-01`. `dreams report runs/home`
rebuilds the PDF and the review page alone. Exit codes (0 done, 3 task cards wait for a host, 4 budget, 6 missing tool
or key, 7 hand edit conflict, 8 guided pause) are listed in [`docs/CONTRACTS.md`](docs/CONTRACTS.md).

## How it works

```
floor plan -> plan.json -> site / style / furniture -> cameras -> Blender model + passes
           -> per-view prompt -> paint -> judge (repaint or fix) -> report.pdf
```

Each stage reads and writes plain JSON files in a run folder, so every step can be checked, rerun or edited by hand.
Geometry is code; reading the plan, designing and judging images are model calls. See
[`docs/specs/00-system.md`](docs/specs/00-system.md) for the design, [`docs/CONTRACTS.md`](docs/CONTRACTS.md) for the
file formats and `docs/specs/01` to `05` for each component.

The report (`report/report.pdf`) shows the chosen image per view, flags every view that is not a pass (a best attempt
with the judge's problems, or the clay render when nothing usable came out), says when the judge is uncalibrated, and
lists cost and time. `report/review.html` is a static page for labelling images; its export feeds the judge
calibration.

## AI engineering choices

- **Roles, not model names.** Stages ask for a role (`plan_reader`, `designer`, `judge`, `painter`); a pinned model
  serves each. Measured roles always run on their pinned model, so their numbers stay true whichever host drove the
  run. Only taste (style, furnishing) can be answered by the host agent.
- **Every call is a record.** Prompt, input hashes, reply, serving model, tokens and real cost are written for each
  call, even failed ones. A run's cost is a sum from a ledger, not an estimate, and the run budget is reserved before
  a call and settled after.
- **Judgement is governed.** Task cards carry an output schema; answers are validated, checked against the plan,
  retried with the reasons, and cached by a hash of everything that shaped them.
- **Evals decide.** Each measured role has an eval; the judge is trusted only when its model and prompt match a
  calibration entry made from human labels keyed by image hash, otherwise every result says "uncalibrated".
- **Honest output.** An image that fails its checks is flagged, never presented as right.

## Results

Measured 27-28 Nov 2026. Each eval writes a result file to [`evals/results/`](evals/results/) with the git commit,
dataset hash, models, prompt hashes and cost.

![One automatic run on the sample drawing](docs/img/sample-run.jpg)

<sub>One automatic run on `examples/sample-01/plan.png`. Top: the plan, the 3D model as the painter sees it, and the
kept image. Bottom: three more rooms. The judge flagged the middle one "needs a look" after six attempts (a closed
door painted as an open doorway, an added window on the balcony), and the PDF says so.</sub>

**End to end** (`dreams run`, $3 budget):

| Input | Rooms / views | Pass | Needs a look | Cost | Time |
| --- | --- | --- | --- | --- | --- |
| Sample specs (`--from examples/sample-01`, no plan reading) | 6 / 7 | 7 | 0 | $1.33 | ~9 min |
| Sample drawing (`--plan examples/sample-01/plan.png`, all automatic) | 6 / 7 | 6 | 1 | $1.63 | ~10 min |

**Plan reading** (reader v2: a vision model reads the plan, code registers and measures it, rules check it, a
second model looks for differences, and what stays unsure becomes a question for you; [spec](docs/specs/01-plan-reading.md)).
Measured 30 Nov 2026 on 20 held-out CubiCasa5K test plans that were never used for tuning (`dreams eval plan-real`;
the reads are Claude Opus, the verify step Gemini). Each row is one step of the pipeline:

| Step | Walls P / R | Room IoU | Doors P / R | Glazing found | Invented windows | Columns | Fixtures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Opus reading, as read | 0.96 / 0.94 | 0.79 | 0.86 / 0.80 | 0.92 | 2 | 0.25 | 0.71 |
| After the code checks | 0.96 / 0.94 | 0.79 | 0.86 / 0.77 | 0.87 | 2 | 0.25 | 0.69 |
| plan.json | 0.96 / 0.94 | 0.79 | 0.86 / 0.75 | 0.87 | 2 | 0.25 | 0.67 |
| plan.json after you answer the door and window questions | 0.96 / 0.94 | 0.79 | 0.86 / 0.78 | 0.89 | 2 | 0.25 | 0.67 |
| With the verify step, after you answer | 0.96 / 0.95 | 0.79 | 0.87 / 0.80 | 0.89 | 3 | 0.25 | 0.66 |

Gate (what "reads real plans well" means here): walls 0.95 / 0.95, doors 0.9 / 0.9 after you confirm, room IoU 0.9,
no invented window, every column and shaft. **Passing:** wall precision. **Failing:** wall recall (0.94-0.95),
doors (0.87 / 0.80 at best), room IoU (0.79), invented windows (2-3), columns (0.25). The "after you answer" rows
simulate a user who answers the plan's door and window questions truthfully; every other question keeps its
default. The verify step (a second model compares a clean redraw with the drawing, about $0.015 a plan) adds a
little door recall; what it would remove it asks about instead.

Known gaps: most of the room IoU gap is already in the reading (balconies and attic zones not read at all, and
CubiCasa splits open-plan rooms at lines nobody drew: counting those as one room gives 0.83). Small columns are often
missed. Moving a door onto the gap in its wall sometimes moves it to the wrong gap. Most CubiCasa sheets print no
dimensions, so their scale is the model's estimate (median error about 1%, worst 15%), and the plan asks you for
one known length. The old raster reader (`--reader v1`, kept as the baseline) scores walls 0.74 / 0.72, room IoU
0.14 and 570 invented windows on the same set.

**Judge** ([`calibration.json`](plan_your_dreams/calibration.json)): measured against 110 human labels (48 good, 62
bad images). It passes 8% of bad images outright (21% counting "fix with an edit") and 31% of good ones (65% with
edits); its score separates good from bad with an AUC of 0.76. It is strict: it costs extra repaints, but rarely
lets a bad image through. The labelled images are prototype renders of one home and are not in the repository; the
result file keeps the rates. A second home is needed before trusting it further.

**Known weak spots:** plan reading (above); automatic camera choice (on the sample drawing the balcony view faces
the building wall, and the bathroom view faces the door, so the shower and toilet are out of view); view titles in
the PDF repeat the room name.

## Development

```bash
uv run pytest -m "not blender and not paid"    # free tests
uv run ruff check . && uv run ruff format --check .
uv run python tools/gen_schemas.py             # after changing a contract
```

## License

MIT
