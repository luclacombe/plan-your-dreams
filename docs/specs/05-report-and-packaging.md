# SPEC 05: Report, executors and packaging

Status: draft for review. Owns `pyd/report/`, `pyd/executors/`, `skills/`, the plugin manifests, `tests/report/`,
`tests/executors/`.

## Report

`pyd report <run>` writes:
- `report/report.pdf` (reportlab):
  - a cover with the style, the date, and the plan with numbered camera positions and view cones;
  - a page per room with its chosen images large. A shot that did not pass shows its best attempt, labelled as not
    right yet, with the judge's main problems in plain words;
  - a last page with images, cost (from `ledger.jsonl`) and time.
- `report/review.html`: a self-contained local page for a person. Per shot: the chosen paint with a clay overlay
  toggle, all paints, the judge's verdicts, and a verdict box per image. Verdicts export as `labels.jsonl` for judge
  calibration (spec 04).

## Executors

Task cards (`docs/CONTRACTS.md`, Task cards):
- `openrouter`: one model call per card for its tier. Images are attached and text files inlined. A schema-constrained
  output is used where the model supports it, and previous validation errors are fed back on retry.
- `host`: `pyd task list <run>`, `pyd task show <run> <id>`, `pyd task done <run> <id>`. `done` validates the output
  file against the card's schema and marks the card. The skill tells the host agent to answer pending cards, with a
  sub-agent of the matching tier when the host has them, then rerun the stage.
- Card lifecycle: pending, running, done, failed. Three attempts, then the card fails and the stage reports it.

## Skill and install

Pattern: the public `latent-spaces/brag` repo.
- One Agent Skills `SKILL.md` (`skills/plan-your-dreams/`).
- A portable `plugin.json` plus `.claude-plugin/` and `.codex-plugin/` manifests; the repo is its own marketplace.
- Links at `.agents/skills/`, `.claude/skills/` and `.opencode/skills/`; `npx skills add` for other hosts.

The skill is the conversation:
1. Ask for the plan file and, optionally, a brief, style and references.
2. Choose auto or guided mode. Guided pauses after plan reading (overlay) and after design (top-down furniture and
   cameras).
3. Drive `pyd` stage by stage, answering pending task cards.
4. End with the PDF.

Install:
- The CLI is installed with uv from the repo.
- `pyd doctor` checks Blender (found, version), the OpenRouter key (present, credit left) and uv, and says how to fix
  each.
- `pyd run <run>` runs every stage in order, for headless use.

## Repository basics

- README: what it does, an example output, install per host, quick start, how it works, status.
- Continuous integration on Linux: lint, unit and contract tests. Blender tests run where Blender is available.
- MIT licence.

## Acceptance

- `pyd report` makes a PDF and a review page from generated placeholder results, and from the sample once it has
  been rendered.
- The `pyd task` commands are tested.
- The skill installs from a local checkout in Claude Code, and in Codex if available, and starts a run on the
  sample.
