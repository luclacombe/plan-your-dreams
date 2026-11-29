# Plan Your Dreams

Floor plan in, photoreal room renders and a PDF out.

![Floor plan to 3D model to photoreal rooms](docs/img/demo.gif)

<sub>The banner shows the prototype this project grew out of. The images under <a href="#results">Results</a> come
from one automatic run of the current code.</sub>

Give it a floor plan (image or PDF). It reads the plan, builds the home in 3D with Blender, furnishes it, places
cameras, and paints each view into a photoreal image with an image model, checking every image against the 3D model
before it keeps it. You get at least one daytime image per room and a PDF.

Requirements: [Blender](https://www.blender.org/) 4.2+ and an [OpenRouter](https://openrouter.ai/) API key.

**Status: early, works end to end.** The sample plan runs from drawing to PDF for under $2. Clean drawings read
well, but real-world drawings with double-line walls do not yet (see [Results](#results)).

## Install

The `dreams` command line does the work; an agent host is an optional front end that drives it conversationally.

```bash
uv tool install .          # from a checkout of this repository: puts `dreams` on your PATH
dreams doctor              # checks Python, uv, Blender, your OpenRouter key and the model roles
```

The key is read from `OPENROUTER_API_KEY` or `~/.config/plan-your-dreams/.env`, and is never written to a run folder.

**Claude Code** (the repository is its own plugin marketplace):

```bash
claude plugin marketplace add /path/to/plan-your-dreams
claude plugin install plan-your-dreams@plan-your-dreams
```

Then ask: "render my floor plan". The skill checks `dreams doctor`, asks for the plan, and drives the run.

**Codex**:

```bash
codex plugin marketplace add /path/to/plan-your-dreams
codex plugin add plan-your-dreams@plan-your-dreams
```

Other agent hosts are not supported yet. The skill is one Agent Skills `SKILL.md`
([`skills/plan-your-dreams/`](skills/plan-your-dreams/SKILL.md)); the plugin manifests are `.claude-plugin/` and
`.codex-plugin/`.

## Headless quick start

```bash
dreams new runs/home --plan my-floor-plan.png --brief brief.md --budget 3   # --mode guided pauses to check
dreams run runs/home                  # every stage in order; stages that are up to date are skipped
dreams status runs/home               # stages, spend, waiting task cards
open runs/home/report/report.pdf      # and report/review.html to label images good or bad
```

Try the sample apartment: `dreams new runs/demo --from examples/sample-01 --budget 3`. `dreams report runs/home`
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

**Plan reading** (`dreams eval plan-reading`; see [`evals/plan/`](evals/plan/README.md)):

| Set | Sheets | Wall IoU | Openings P / R | Door swings | Scale within 2% | Rooms found |
| --- | --- | --- | --- | --- | --- | --- |
| Dev: generated drawings of hand-made plans | 24 | 0.92 | 0.94 / 0.95 | 0.99 | 0.96 | 0.91 |
| Held out: CubiCasa5K test plans | 10 | 0.10 | 0.06 / 0.17 | 0.07 | 0.00 | 0.05 |

The held-out set is a failure, and the reason is known: the wall detector looks for filled wall strokes, while
CubiCasa draws walls as two thin parallel lines. It finds almost no walls, and openings, scale and rooms fail with
them. The dev set is drawn by this repository's own generator, so it is the easier test.

**Judge** ([`calibration.json`](plan_your_dreams/calibration.json)): measured against 110 human labels (48 good, 62
bad images). It passes 8% of bad images outright (21% counting "fix with an edit") and 31% of good ones (65% with
edits); its score separates good from bad with an AUC of 0.76. It is strict: it costs extra repaints, but rarely
lets a bad image through. The labels are prototype images of one private home, so only the numbers are published.
A second home is needed before trusting it further.

**Known weak spots:** double-line walls (above); automatic camera choice (on the sample drawing the balcony view faces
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
