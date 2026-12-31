# loop_equations

Generate Schwinger–Dyson loop equations for matrix models and eliminate
auxiliary resolvents to obtain an exact polynomial relation `P(z, omega) = 0`.
SymPy represents the equations and FLINT performs the large exact polynomial
operations. Install and import the package as `loop_equations`.

For `tr = Tr/N`, the planar resolvent is
`omega(z) = lim_{N→∞} ⟨tr (z I − M0)⁻¹⟩`. Its large-`z` expansion begins
`1/z + ⟨tr M0⟩/z² + ⟨tr M0²⟩/z³ + …`. This convention fixes the leading
coefficient when choosing a branch of the curve.

## Reproduce the fixed-boundary Potts curve

From a checkout with Python 3.11 or later and uv, install the locked environment
and run the fixed-boundary three-state Potts benchmark.

```sh
uv sync --locked --extra dev
uv run --locked python -m loop_equations.benchmarks three_state_potts --spectral-curve > potts-run.json
```

This run uses the node-0 resolvent, `t2 = 2`, `t3 = 3/2`, and symbolic `z`.
At resolvent/correlator variation levels 3/2 it generates 129/39 equations.
Deduplication leaves 126/24. After symmetry and the change to the Potts
correlator basis, 64/7 enter the solver. Protected closure leaves 14 equations
for final elimination. The resulting polynomial has degree 5 in `omega` and
8 in `z`.

The same run from Python gives direct access to the exact SymPy expression.

```python
from loop_equations.benchmarks import run_benchmark

result = run_benchmark("three_state_potts", final_eliminate=True)
checkpoint = result["solver_checkpoint"]
curve = checkpoint["spectral_polynomial"]
print(checkpoint["spectral_polynomial_degree_omega"])  # 5
print(sorted(map(str, curve.free_symbols)))
# ['omega', 'q__0', 'q__0_1', 'q__0_1_0_1', 'q__0_1_2', 'z']
```

The four `q` symbols are orbit correlators of the Potts measure. Their physical
values require boundary conditions. The report records the variations used by
the elimination, so a reader can trace an equation back to its source. The
reported support size describes this run. Proving the smallest possible
support would require a separate minimality argument.

Elimination assumes nonzero pivot denominators. A resultant can contain
extra components, and special couplings can change the factorization.
The solver intersects factors of direct constraints and checks the leading
normalization when it distinguishes components. To identify a physical
solution, compare its moments with the trace identities and check the
effect of higher variations.

## Follow a solve

```text
model -> exact generation and deduplication -> symmetry and basis reduction
      -> potential-coefficient substitution (when enabled)
      -> correlator constraints -> levelwise linear elimination
      -> protected closure -> final elimination -> report/export
```

| Question | Start here |
|---|---|
| Which action, levels, and reductions does a benchmark use? | [`benchmarks/_registry.py`](loop_equations/benchmarks/_registry.py) |
| How is the problem prepared and dispatched? | [`benchmarks/_standard.py`](loop_equations/benchmarks/_standard.py) |
| What does preparation produce, and how is it reported? | [`benchmarks/_preparation.py`](loop_equations/benchmarks/_preparation.py), then [`benchmarks/_reporting.py`](loop_equations/benchmarks/_reporting.py) |
| How do the solver stages fit together? | [`solver/pipeline/orchestrator.py`](loop_equations/solver/pipeline/orchestrator.py) |
| What data passes between stages? | [`solver/stage_state.py`](loop_equations/solver/stage_state.py) |
| How are equations reduced one level at a time? | [`solver/levelwise.py`](loop_equations/solver/levelwise.py) |
| How are auxiliary resolvents eliminated? | [`solver/closure.py`](loop_equations/solver/closure.py), then [`solver/spectral/eliminate.py`](loop_equations/solver/spectral/eliminate.py) |
| How is exact polynomial arithmetic represented? | [`solver/poly_bridge.py`](loop_equations/solver/poly_bridge.py) |

The standard pipeline carries each equation's source indices through elimination.
For larger symbolic families the benchmark spec selects a substitution,
cascade, or interpolation method for the final step. Each uses the same
polynomial bridge. A `RuntimeWarning` identifies expensive FLINT-to-SymPy
fallbacks in the solver.

## Define your own model

The lower-level generation API accepts an action and its matrix variables. For
example, the fixed-boundary Potts calculation uses the following action.

```python
import sympy as sp
from loop_equations import (
    create_loop_model,
    generate_resolvent_loop_equations,
    matrix_symbols,
)

M = matrix_symbols("M", 3)
t2, t3, z = sp.symbols("t2 t3 z")
action = ((t2 - 1) / 2) * sum(x**2 for x in M)
action += (t3 / 3) * sum(x**3 for x in M)
action += -M[0] * M[1] - M[1] * M[2] - M[2] * M[0]

model = create_loop_model(
    action,
    M,
    5,
    matrix_indices=(0, 1, 2),
    resolvent_index=0,
    spectral_parameter=z,
)
equations = generate_resolvent_loop_equations(model, 3)
```

For mixed quartic interactions, pass noncommuting matrix symbols and
`noncommutative=True` to preserve the trace word. For instance,
`tr(ABAB)` and `tr(AABB)` are distinct operators. The commutative adapter
rejects ambiguous monomials. The generator uses the reversal-symmetric part
of each trace action, averaging a word and its reversal before taking the
cyclic derivative. For Hermitian matrices the two traces are complex
conjugates. [Ordered actions](loop_equations/noncommutative.py)

A one-matrix Gaussian model needs just the level-zero resolvent equation.
There are no auxiliary resolvents or correlator constraints in this solve.

```python
import sympy as sp
from loop_equations import (
    create_loop_model,
    generate_resolvent_loop_equations,
    matrix_symbols,
    solve_spectral_curve,
)

(A,) = matrix_symbols("A", 1)
z, omega = sp.symbols("z omega")
gaussian = create_loop_model(A**2 / 2, [A], 2, spectral_parameter=z)
rows = generate_resolvent_loop_equations(gaussian, 0)
solution = solve_spectral_curve(rows, [], [omega], omega)
print(solution.spectral_polynomial)  # omega**2 - omega*z + 1
```

Of the two roots, `(z - sqrt(z**2 - 4))/2` has the required expansion
`1/z + 1/z**3 + …` when the square root behaves as `z` at infinity.

For a symmetric model, call
`prepare_loop_problem(model, resolvent_rows, correlator_rows, unknowns, omega)`
before the basis change and numeric substitution. The legacy options
`SymmetryOptions` and `FinalEliminationOptions.strategy` are deprecated.
To add a benchmark, register a `LoopEquationBenchmarkSpec` with its model builder,
parameter sample and curve reporting hook. The runner computes the uniform
word horizon and raises it as needed for exact generation.

## Symbol encoding

The Python API encodes Wolfram subscripts as plain SymPy symbols.

- `omega` means bare `\[Omega]`
- `omega__1` means `Subscript[\[Omega], {1}]`
- `omega__1_2` means `Subscript[\[Omega], {1, 2}]`
- `p__0_1` means `Subscript[p, {0, 1}]`

Use `loop_symbol("omega", (1, 2))` instead of constructing encoded names by
hand.

## Validation

Run the fast suite and the slow symbolic anchors from the repository root.
Use one pytest session per tier to share expensive solves across tests.

```sh
uv run --locked --extra dev python -m pytest
uv run --locked --extra dev python -m pytest -m slow
```

Ruff checks the package and tests. The mypy configuration covers the public
data structures and generation code, with solver and benchmark internals
excluded.

```sh
uv run --locked --extra dev ruff check loop_equations tests
uv run --locked --extra dev mypy loop_equations
```

To check just the worked example, select its exact test node.

```sh
uv run --locked --extra dev python -m pytest 'tests/test_curve_oracles.py::test_spectral_curve_matches_exact_oracle[three_state_potts]'
```

The oracle suite covers 17 registered benchmarks. Sixteen have a reference
polynomial whose sorted monic rational coefficients are checked by SHA-256.
The signed quartics `two_matrix_quartic_ggm` and `two_matrix_quartic_mgg`
produce their pinned curves at levels 4/3. Their default levels 3/2 give no
candidate. For `two_matrix_quartic_general`, the test records an empty
post-closure system at the registered sample. These are reproducibility
checks. Physical consistency has separate tests. The fixed, mixed, weighted
and free Potts curves reproduce the first two trace moments of their
respective boundary insertions. The numeric quartic reproduces six moments.
The symbolic quartic is also checked against a fresh numeric specialization.
[Exact oracles](tests/test_curve_oracles.py) · [Potts trace moments](tests/test_potts_x_moduli.py)
· [Quartic moments](tests/test_generation.py) · [Symbolic specialization](tests/test_quartic_node_symbolic.py)

The lower-level tests compare generated equations with Wolfram reference
expressions, reconstruct dependent rows over the exact field, and check
FLINT operations against SymPy. [Generation](tests/test_generation.py)
· [Linear stages](tests/test_linear_stage.py) · [Polynomial bridge](tests/test_poly_bridge.py)
· [Elimination routes](tests/test_final_elimination_routes.py)

## Benchmarks

The [benchmark reference](docs/benchmarks.md) lists the boundary
insertions, symbolic parameters, degrees, free moduli and checks for each
family.

Run `python -m loop_equations.benchmarks --help` for the full catalogue.
Passing a benchmark name generates equations and reports counts. Add
`--spectral-curve` to obtain the eliminant.

| Registered benchmark | Degree in `omega` | Degree in `z` |
|---|---:|---:|
| `three_state_potts` | 5 | 8 |
| `three_state_potts_free_boundary` | 5 | 5 |
| `three_state_potts_mixed_boundary` | 10 | 13 |
| `three_state_potts_weighted_boundary` | 13 | 14 |
| `three_state_potts_quartic_node` | 15 | 28 |
| `generic_cubic_two_matrix` | 4 | 5 |

These degrees refer to `P(z, omega)` at each registered numeric sample. The
fixed-boundary change of coordinates gives a separate polynomial `F(x, y)`
of degrees 6 and 5. The multi-matrix benchmarks have additional level and
symmetry requirements. [Multi-matrix models](loop_equations/benchmarks/multimatrix_closure/README.md)

Use `--solver` to stop before final spectral elimination.

```zsh
uv run --locked python -m loop_equations.benchmarks three_state_potts --solver
```

`--progress` streams pipeline stage events to stderr while the solver runs,
and `--checkpoint PATH` persists stage checkpoints so interrupted or repeated
runs resume from the last completed stage. Use only trusted checkpoints and
saved curve reports. Python unpickles the checkpoint and SymPy evaluates
expression strings in curve reports. Both can execute code.

```zsh
uv run --locked python -m loop_equations.benchmarks three_state_potts_quartic_node \
  --spectral-curve --progress --checkpoint artifacts/quartic.ckpt
```

For a symbolic-coupling eliminant, select a spec that keeps those coefficients
symbolic through final elimination. For example, this command computes the
mixed-boundary curve with free `t2` and `t3`.

```sh
uv run --locked python -m loop_equations.benchmarks three_state_potts_mixed_boundary_symbolic --spectral-curve
```

The standard fixed, mixed, and weighted Potts specs use their rational sample
for final elimination even when `--symbolic` is requested. The report's
`parameter_mode` and `solver_checkpoint.parameter_substitution` record the
effective solve.

The weighted-boundary observable is `M0 = X0 + (X1 + X2)/2`.
Its companions `Mi = Xi + (Xj + Xk)/2` preserve the permutation symmetry
of the action. Exchanging nodes 1 and 2 fixes the insertion. Its four free
moduli are `q__0, q__0_1, q__0_1_2, q__0_1_0_2`.

## Export equations and support

Use `--output support` to print the compact post-symmetry support.

```zsh
uv run --locked python -m loop_equations.benchmarks three_state_potts --spectral-curve --output support
```

A single Wolfram file can contain the selected support and final spectral input equations.

```zsh
uv run --locked python -m loop_equations.benchmarks three_state_potts_mixed_boundary \
  --spectral-curve --wolfram-export artifacts/mixed_boundary_support.wl
```

To split the export by category, supply a directory.

```zsh
uv run --locked python -m loop_equations.benchmarks three_state_potts_mixed_boundary \
  --spectral-curve --wolfram-export-dir wolfram/data
```

The split export writes plain `.wl` files under `wolfram/data/metadata`,
`wolfram/data/equations`, `wolfram/data/correlators`,
`wolfram/data/spectral_curves`, `wolfram/data/support`, and
`wolfram/data/diagnostics`. Load them from Mathematica with
`wolfram/LoadLoopEquationData.wl`.

To export just the curve from the saved quickstart report, run

```sh
uv run --locked python -m loop_equations.benchmarks.wolfram_data curve-json potts-run.json \
  --name three_state_potts --output-dir wolfram/data
```

Use a separate output directory or name to keep an earlier full support export
alongside the curve-only export.

## Quartic-node Potts

Node 2 carries the quartic potential in the action

```text
(t2 - 1)/2*(M0**2 + M1**2 + M2**2) + t3/3*(M0**3 + M1**3) + t4/4*M2**4
  - M0*M1 - M1*M2 - M2*M0
```

The measure admits a symmetry exchanging its two cubic nodes. This reduces the
correlator sector. The resolvent singles out `M0`. At levels 5/4 the global
word horizon is 8, and closure defers the level-1 and level-2 auxiliary
resolvents to final elimination. At `(t2, t3, t4) = (2, 3/2, 1/2)` the
result is a curve of degrees 15 in `omega` and 28 in `z`, with 12 free
correlator moduli.

The normalized branch begins
`omega(z) = 1/z + p__0/z**2 + (2*p__2/3)/z**3 + ...`.
Here `p__i` denotes the normalized single trace of `Mi`. The first moment
follows from the resolvent expansion. The identity variation on node 0 gives
`t3*m2 = <tr M1> + <tr M2> - (t2-1)*<tr M0>`. Cubic-node exchange sets
`<tr M1> = <tr M0>`, giving `m2 = 2*p__2/3` at this sample. All six
leading moments after `1/z` depend on the moduli.

```zsh
uv run --locked python -m loop_equations.benchmarks three_state_potts_quartic_node \
  --spectral-curve --progress --checkpoint artifacts/quartic_node.ckpt
```

## Generic cubic two-matrix model

The Carroll-Ortiz-Taylor benchmark uses the action

```text
(alpha*Q**2 + beta*R**2 - 2*gamma*Q*R)/(2*(alpha*beta - gamma**2))
  - (a*Q**3 + 3*b*Q**2*R + 3*d*Q*R**2 + e*R**3)/3
```

This command computes `P(z, omega(z))` at the registered rational sample.

```zsh
uv run --locked python -m loop_equations.benchmarks generic_cubic_two_matrix --final-eliminate
```

For a previously computed `P(x, omega(x))`, use
`omega_polynomial_to_g_curve(...)` to change to the `G` convention.

## Distribution and citation

`uv build` produces a wheel and a source archive. The source archive
includes the package tests, fixtures, lock file, benchmark reference and
[Wolfram loader](wolfram/README.md). CI runs the fast suite in the checkout
and extracted archive, then compares the installed wheel with the checkout
on fixed Potts. Run the slow suite before tagging. Manual CI runs and tags
include that suite.

The Python code is released under the [MIT License](LICENSE).
See [CITATION.cff](CITATION.cff) for citation details. For a bug report,
open a repository issue with the command, package versions, benchmark
levels and a minimal example.
