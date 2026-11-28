# Plan Your Dreams

Floor plan in, photoreal room renders and a PDF out.

Give it a floor plan (image or PDF). It reads the plan, builds the home in 3D with Blender, furnishes it, places
cameras, and paints each view into a photoreal image with an image model, checking every image against the 3D model
before it keeps it. You get at least one daytime image per room and a PDF.

Requirements: [Blender](https://www.blender.org/) 4.2+ and an [OpenRouter](https://openrouter.ai/) API key.

**Status: in development.** The contracts, shared core and command line are built; the stages are being built in
parallel. Not usable yet.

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

## Development

```bash
uv run pytest -m "not blender and not paid"    # free tests
uv run ruff check . && uv run ruff format --check .
uv run python tools/gen_schemas.py             # after changing a contract
```

## License

MIT
