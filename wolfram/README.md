# Wolfram exports

Use [LoadLoopEquationData.wl](LoadLoopEquationData.wl) to inspect the
equations, correlator rules and spectral curves produced by the Python
benchmarks. Loading an export in Mathematica requires only this file and the
generated data.

## Data layout

Each benchmark writes six files under [`wolfram/data`](data/README.md).

- `metadata/`: benchmark name, levels, parameter mode, symbol map, and counts.
- `equations/`: selected post-symmetry support equations and final spectral input equations.
- `correlators/`: correlator reduction rules and final resultant-derived correlator rules.
- `spectral_curves/`: spectral polynomial and `spectralPolynomial == 0`.
- `support/`: selected/reduced support rows with provenance and variation lists.
- `diagnostics/`: protected variables, eliminate variables, final-elimination diagnostics, and linear-level summaries.

The files are plain `.wl` files with Wolfram associations and equation lists.
They are generated outputs, so benchmark-sized data files should normally stay
uncommitted unless they are intentionally promoted as reference data.

## Generate data

Run the following command from the repository root.

```zsh
uv run python -m loop_equations.benchmarks generic_cubic_two_matrix \
  --spectral-curve \
  --wolfram-export-dir wolfram/data
```

Three of the output files contain the equations, curve and correlator rules.

```text
wolfram/data/equations/generic_cubic_two_matrix.wl
wolfram/data/spectral_curves/generic_cubic_two_matrix.wl
wolfram/data/correlators/generic_cubic_two_matrix.wl
```

The export uses the following symbols for the equations and their sources.

- `minimalResolventLoopEquations`: the reduced resolvent equations selected for the final curve.
- `reducedResolventLoopEquations`: the full reduced resolvent sector after deduplication and symmetry/reductions.
- `reducedCorrelatorLoopEquations`: the reduced correlator sector used to derive correlator rules.
- `minimalResolventSupport`, `reducedResolventSupport`, `reducedCorrelatorSupport`: matching provenance rows.
- `minimalResolventVariations`, `reducedResolventVariations`, `reducedCorrelatorVariations`: corresponding SD variations.

Use `--wolfram-export-name NAME` to write the same benchmark under a different
file stem.

Use `--wolfram-export` for a single file.

```zsh
uv run python -m loop_equations.benchmarks three_state_potts_mixed_boundary \
  --spectral-curve \
  --wolfram-export artifacts/mixed_boundary_support.wl
```

## Export a saved curve

The tracked fixed-Potts fixture contains an earlier calculation in the native
`p` basis. To export its polynomial and metadata from a fresh checkout, run

```zsh
uv run --locked python -m loop_equations.benchmarks.wolfram_data curve-json \
  tests/golden/potts_fixed_numeric.json --name potts_fixed_archive \
  --output-dir wolfram/data
```

Load only trusted reports. SymPy evaluates expression strings during import.
The reader accepts the full JSON report printed by the benchmark CLI, as well
as flat curve artifacts with a `spectral_polynomial` or `polynomial` field.
Use the live benchmark export above for a data tree containing the source
equations, variations and correlator rules.

## Load in Mathematica

In a notebook saved in this directory, load the definitions and the benchmark.

```wolfram
Get[FileNameJoin[{NotebookDirectory[], "LoadLoopEquationData.wl"}]];
data = LoadLoopEquationData["generic_cubic_two_matrix"];

resEqs = loopEquationReducedResolventEquations[data];
corEqs = loopEquationReducedCorrelatorEquations[data];
finalEqs = loopEquationFinalEquations[data];
vars = loopEquationEliminateVariables[data];
curve = loopEquationSpectralPolynomial[data];
```

From another working directory, pass the data root explicitly.

```wolfram
Get["/path/to/spectraloop-py/wolfram/LoadLoopEquationData.wl"];
data = LoadLoopEquationData[
  "generic_cubic_two_matrix",
  "Root" -> "/path/to/spectraloop-py/wolfram/data"
];
```

Wolfram uses `$` to separate the indices in exported symbols. For example,
`omega__1_2` becomes `omega$1$2` and `p__0_1` becomes `p$0$1`.
