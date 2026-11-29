# SPEC 05: Report and packaging

Status: built and tested. Owns `plan_your_dreams/report/`, `skills/plan-your-dreams/`, `.claude-plugin/`,
`.codex-plugin/`, `tests/report/`, and the README's final polish. The task runner, both executors, `dreams doctor`
and CI already live in core.

## Report

Stage `report` (`report/stage.py`, interface in `core/stages.py`): `render/<shot>/result.json` for every shot in,
`report/report.pdf` and `report/review.html` out. Alone: `dreams report <run>`. Build and test against
`tests/fixtures/render-minimal/` before the render stage exists.

- `report/report.pdf` (reportlab):
  - a cover with the style, the date, and the plan with numbered camera positions and view cones;
  - a page per room with its chosen images large. A `needs_look` shot shows its best attempt, labelled as not right
    yet, with the judge's main problems in plain words; a `failed` shot shows its clay render and why;
  - a note when the judge was uncalibrated (`judge.calibration` is null);
  - a last page with images, cost (`Run.spent()`, from `ledger.jsonl`) and time (stage timestamps in `run.json`).
- `report/review.html`: a static local page for a person, no server. Per shot: the chosen paint with a clay overlay
  toggle, all paints, the judge's verdicts, and a good or bad box per image. "Export labels" downloads
  `labels.jsonl` lines in the `dreams.label` format, keyed by each image's sha256 (taken from `result.json`, so the
  page never hashes files). These labels feed the judge calibration eval (spec 04); `dreams label` is the command
  line equivalent.

## Skill

One Agent Skills `SKILL.md` in `skills/plan-your-dreams/`, packaged for Claude Code (`.claude-plugin/`, the repo is
its own marketplace) and Codex (`.codex-plugin/`), following the public `latent-spaces/brag` layout. Other hosts are
out of scope for v1.

The skill is the conversation; the CLI does the work:
1. `dreams doctor --json`, and help fix what is missing: Blender, the OpenRouter key, uv. uv is installed only with
   the user's OK.
2. Ask for the plan file and, optionally, a brief, style and reference images; choose auto or guided mode.
3. `dreams new <run> --plan ... [--brief ...] [--mode guided] --executor host`, then `dreams run <run>` in a loop,
   acting on the exit code:

| Code | Meaning | The skill |
|---|---|---|
| 0 | done | opens the PDF |
| 3 | task cards wait for the host | `dreams task list`, `show`, answers, `done`, runs again |
| 8 | paused at a guided checkpoint | shows the overlay or the top-down image, asks the user, runs again |
| 4 | budget or credit exhausted | reports the spend, asks before raising the budget |
| 5 | a file breaks its contract | shows `dreams validate` output |
| 6 | missing tool or key | back to step 1 |
| 7 | a hand edit conflicts with a rerun | asks: keep the edit or `--force` |
| 1, 2 | unexpected or usage error | shows the message |

4. Progress comes from `dreams status --json`.

The host answers only `designer` cards (style and furnishing). Measured roles (plan reading, judge, painter) always
run on OpenRouter with their pinned models, which core enforces, so a run's numbers mean the same whichever host
drove it.

## Install

- The CLI installs with `uv tool install` from the repository and puts `dreams` on the path.
- `dreams run <run>` runs every stage in order, for headless use without any agent host.

## Repository basics

- README: what it does, an example output from the sample, install for Claude Code and Codex, a headless quick
  start, how it works (links to the specs), and the AI engineering choices (roles, call records, task cards, evals).
- CI already runs ruff, the free tests and the package build on Linux, macOS and Windows; report tests join it.
- MIT licence.

## Tests

- `dreams report` on a run built from `render-minimal`: a PDF with the expected pages, a review page that lists
  every attempt with its sha256.
- An exported labels file loads with `core.evals.load_labels`.

## Acceptance

- `dreams report` makes a PDF and a review page from `render-minimal`, and from the sample once it has been
  rendered.
- The skill installs from a local checkout in Claude Code, and in Codex if available, and takes the sample from
  `dreams new` to the PDF, stopping at both guided checkpoints.

## Out of scope

Other agent hosts and package registries, a hosted web app, and video.
