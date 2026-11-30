# Plan-reading evals

Five evals measure stage `plan` (spec 01). All take a folder of `<name>.png` + `<name>.truth.json` pairs.

| eval | what it runs | cost |
|---|---|---|
| `plan-geometry` | the raster geometry with the drawn text taken from the truth file (a perfect reader) | free |
| `plan-reading` | reader v1: triage and text cards (`plan_triage`, `plan_text`), then geometry | about $0.01 a sheet |
| `plan-real` | reader v2 on real drawings, scored after every step against the gate (`plan_reader`) | $0 on the Claude subscription (one Opus read a sheet, cached) |
| `plan-real-verified` | the same plus the verify step (`plan_verifier`, re-reads by `plan_reader`) | about $0.02 a sheet |
| `plan-real-v1` | reader v1 with the real-drawing metrics, for comparison | about $0.01 a sheet |

The gap between the two is what the models get wrong; `plan-geometry` alone is what the code gets wrong.
`plan-reading` keeps card answers in `~/.cache/plan-your-dreams/eval-cards/<sheet>/` (or `$DREAMS_EVAL_CACHE`), so
rerunning after a code-only change costs nothing: a cached answer is used only while its input hash (prompt, image,
schema, model) still matches.

## Sets

Nothing here is committed except the hand-made specs; the sheets live in a cache outside the repo.

- **Dev set** (24 sheets, 12 specs x 2 styles): hand-made PlanSpecs in `specs/` (made by `make_specs.py`, which
  also copies the sample) drawn by `synth` in four drafting styles (solid, hatched, grey, bold) with one perturbation
  each (none, rotate, scan, lowres, clutter). `devset.json` pins each spec's two sheets, so adding a layout never
  redraws the others (a redrawn sheet changes the dataset hash and misses the card cache).

  ```bash
  uv run python evals/plan/make_specs.py
  uv run dreams synth devset evals/plan/specs -o ~/.cache/plan-your-dreams/devset   # styles from devset.json
  ```

- **Real-drawing splits** (`dev` 30 sheets, `heldout` 20 sheets; spec 01, Datasets), pinned in
  `plan_your_dreams/synth/heldout_manifest.json`:

  ```bash
  uv run dreams synth real --split dev -o ~/.cache/plan-your-dreams/real-dev
  uv run dreams synth real --split heldout -o ~/.cache/plan-your-dreams/real-heldout
  uv run dreams eval plan-real --dataset ~/.cache/plan-your-dreams/real-heldout
  ```

  A sheet may carry `<name>.text.json` (a PDF text layer) and `<name>.legend.png`. With
  `DREAMS_PLAN_REPLAY=<tag>`, sheets with `<name>.reading.<tag>.json` replay that saved reading (free).

- **Older held-out set** (10 sheets): the first 10 plans of CubiCasa5K's own test split in `high_quality_architectural`
  (CC BY-NC-SA 4.0, real Finnish drawings), fetched with HTTP range requests (only those plans, not the 5.5 GB archive)
  and converted from their SVG annotation to PlanSpec truth. Measure on it at milestones; never tune on it. It has no
  text truth, so only `plan-reading` applies.

  ```bash
  uv run dreams synth heldout -o ~/.cache/plan-your-dreams/heldout -n 10
  ```

## Run

```bash
uv run dreams eval plan-geometry --dataset ~/.cache/plan-your-dreams/devset
```

```bash
uv run dreams eval plan-reading --dataset ~/.cache/plan-your-dreams/devset --budget 0.4
```

Metrics (per sheet and summarised): wall IoU of the footprints at 2 cm after a translation-only alignment, opening
precision and recall (and recall by kind), opening kind accuracy, door swing accuracy (hinge and 90-degree leaf tip
within 0.25 m), scale error, room recall (polygon IoU > 0.5), room area error and kind accuracy; `plan-reading` adds
text recall (labels and dimensions read) and its cost.
