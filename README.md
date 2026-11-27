# Plan Your Dreams

Floor plan in, photoreal room renders and a PDF out.

Give it a floor plan (image or PDF). It reads the plan, builds the home in 3D with Blender, furnishes it, places
cameras, and paints each view into a photoreal image with an image model, checking every image against the 3D model
before it keeps it. You get at least one daytime image per room and a PDF.

Requirements: [Blender](https://www.blender.org/) 4.2+ and an [OpenRouter](https://openrouter.ai/) API key.

**Status: in development.** The contracts, shared core and command line are built; the stages are being built in
parallel. Not usable yet.

## How it works

```
floor plan -> plan.json -> site / style / furniture -> cameras -> Blender model + passes
           -> per-view prompt -> paint -> judge (repaint or fix) -> report.pdf
```

Each stage reads and writes plain JSON files in a run folder, so every step can be checked, rerun or edited by hand.
Geometry is code; reading the plan, designing and judging images are model calls, and each of those is recorded,
validated, retried with feedback, cached, budgeted and measured by an eval. See
[`docs/specs/00-system.md`](docs/specs/00-system.md) for the design and [`docs/CONTRACTS.md`](docs/CONTRACTS.md) for
the file formats.

```bash
uv sync
uv run dreams doctor                                  # Blender, key, models
uv run dreams new runs/demo --from examples/sample-01 --budget 3
uv run dreams run runs/demo
uv run dreams status runs/demo
```

## Development

```bash
uv run pytest -m "not blender and not paid"    # free tests
uv run ruff check . && uv run ruff format --check .
uv run python tools/gen_schemas.py             # after changing a contract
```

## License

MIT
