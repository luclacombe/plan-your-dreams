# Plan Your Dreams

Floor plan in, photoreal room renders and a PDF out.

Give it a floor plan (image or PDF). It reads the plan, builds the home in 3D with Blender, furnishes it, places
cameras, and paints each view into a photoreal image with an image model, checking every image against the 3D model
before it keeps it. You get at least one daytime image per room and a PDF.

Requirements: [Blender](https://www.blender.org/) and an [OpenRouter](https://openrouter.ai/) API key.

**Status: in development.** Not usable yet. See `docs/CONTRACTS.md` for how the stages fit together.

## How it works

```
floor plan -> plan.json -> site / style / furniture -> cameras -> Blender model + passes
           -> per-view prompt -> paint -> judge (repaint or fix) -> report.pdf
```

Each stage reads and writes plain JSON files in a run folder, so every step can be checked, rerun or edited by hand.

## License

MIT
