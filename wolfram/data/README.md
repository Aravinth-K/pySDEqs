# Wolfram Data

This directory is the default target for categorized Wolfram exports.

Generate all six categories from a benchmark.

```zsh
uv run python -m loop_equations.benchmarks <benchmark> \
  --spectral-curve \
  --wolfram-export-dir wolfram/data
```

For a curve-only export, start from a trusted JSON report. SymPy evaluates
expression strings while loading the report.

```zsh
uv run python -m loop_equations.benchmarks.wolfram_data curve-json <path.json> \
  --name <curve-name> \
  --output-dir wolfram/data
```

Live benchmark exports split equations and support into minimal resolvent,
reduced resolvent, and reduced correlator sections. Curve-only JSON exports fill
the same category files, but equation/support sections are empty unless supplied
by a richer caller. The generated `.wl` payloads under the category directories
are ignored by git; regenerate them locally from benchmark runs or saved JSON
artifacts.
