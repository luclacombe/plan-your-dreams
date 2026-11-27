# Build plan: components built in parallel

Five components are built at the same time, each on its own branch, against the contracts in `docs/CONTRACTS.md`
and the fixtures in `examples/sample-01/`. An orchestrator merges them and runs the full pipeline.

| Component | Owns (only these paths) | Done when |
|---|---|---|
| Plan reading | `pyd/plan/`, `pyd/synth/`, `evals/plan/`, `tests/plan/`, `examples/*/plan.png` | `pyd read-plan` turns a plan image or PDF into a valid `plan.json`; `pyd synth` draws plan sheets from a PlanSpec in several drafting styles; a round-trip eval reports wall IoU, opening precision and recall, door swing accuracy, scale error and room area error |
| Builder | `pyd/build/`, `tests/build/` | `pyd build` turns the specs into `build/scene.blend` and the passes for every shot, split into objects as the contract asks, in under a minute per shot |
| Design | `pyd/design/`, `tests/design/` | `pyd design` writes valid `site.json`, `style.json` and `furnish.json` from a plan and a brief, passing its validators; `pyd cameras` writes `shots.json` with at least one good shot per room |
| Render | `pyd/render/`, `tests/render/` | `pyd render` turns passes into prompts, paints, judge verdicts and a `result.json` per shot, with automatic checks on the compiled prompts |
| Report and packaging | `pyd/report/`, `pyd/executors/`, `skills/`, `plugin.json`, `.claude-plugin/`, `.codex-plugin/`, `.agents/`, `.claude/`, `.opencode/`, `tests/report/`, `tests/executors/` | `pyd report` writes `report/report.pdf` and `report/review.html`; task cards run on the host or on OpenRouter; the skill installs and starts in Claude Code and Codex |

Shared files (`pyd/core/`, `pyd/spec/`, `pyproject.toml`, `docs/CONTRACTS.md`, `examples/sample-01/*.json`) belong to
the orchestrator. Need a change? Prefer an optional extra field (allowed by every schema) and say so in your
report. Need a new dependency? Add it on your branch with `uv add` and say so; the orchestrator resolves lockfile
conflicts at merge.

## Rules for every component

- Work only in the paths you own. Commit on your branch as you go; never push, never merge.
- Tests: `uv run pytest`. Mark tests that need Blender `@pytest.mark.blender` and tests that spend money
  `@pytest.mark.paid` (skipped unless `PYD_ALLOW_PAID=1`).
- Every paid call goes through `pyd.core.openrouter` with a ledger, so spend is counted.
- Nothing private in the repo: no real person's plan, address, names or belongings, no absolute paths to anyone's
  files. Test data you did not make yourself stays outside the repo. A pre-commit hook scans every commit.
- Write public-safe design notes in `docs/<component>.md`.
