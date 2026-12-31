# Benchmark reference

The [registry](../loop_equations/benchmarks/_registry.py) defines the actions,
samples and reductions. See the [quickstart](../README.md) for a complete run.
The tables give the degrees of the computed relation `P(z, omega) = 0` with
the free correlators treated as coefficients. Variation levels are listed
as resolvent/correlator. The word horizon also includes the longest action
derivative and is therefore larger than either variation level.

[Curve regression tests](../tests/test_curve_oracles.py) compare the degrees
and canonical polynomial coefficients up to overall scale. A match reproduces
an earlier computation. Selecting a physical branch also requires the trace
normalization, moment identities and appropriate boundary data. In particular,
a factor obtained after clearing denominators can be extraneous.

## Cubic three-state Potts

The three matrices have equal potentials `(t2-1) X_i^2/2 + t3 X_i^3/3` and
interaction `-X0 X1 - X1 X2 - X2 X0`. At the standard sample `(t2,t3)=(2,3/2)`,
these benchmarks differ by the matrix inserted in the resolvent. The two
interpolating benchmarks keep the weight `a` symbolic.

| Benchmark | Insertion | Levels | Degree in omega | Degree in z |
|---|---|---:|---:|---:|
| `three_state_potts` | `X0` | 3/2 | 5 | 8 |
| `three_state_potts_free_boundary` | `X0 + X1 + X2` | 4/3 | 5 | 5 |
| `three_state_potts_mixed_boundary` | `X0 + X1` | 4/3 | 10 | 13 |
| `three_state_potts_weighted_boundary` | `X0 + (X1 + X2)/2` | 4/3 | 13 | 14 |
| `three_state_potts_interpolating_boundary` | `X0 + a*(X1 + X2)` | 4/3 | 13 | 14 |
| `three_state_potts_mixed_interpolating_boundary` | `X0 + a*X1` | 4/3 | 16 | 25 |

The action is invariant under S3 permutations. The [basis change](../loop_equations/benchmarks/_models.py)
expands each trace of an M-word in S3 orbits of X-words by linearity.
Resolvent words remain in the M variables. The common free correlators at
these levels are `q__0`, `q__0_1` and `q__0_1_2`. The fourth orbit is
`q__0_1_0_1` at the fixed boundary and `q__0_1_0_2` in the other rows.
The level-3 correlator rules relate these choices. The [moment tests](../tests/test_potts_x_moduli.py)
compare the first two coefficients after `1/z` with traces of the insertion.

At the fixed boundary, the change of variables
`F(x,y) = P(x, t3*x**2 + t2*x - y)` gives degrees 6 in `x` and 5 in `y`.
At the free boundary, all three single-letter insertions agree by S3.
Their sum is `z*omega - 1`, so `omega__1 = omega__2 = (z*omega - 1)/3`.
This identity removes a common factor from the post-closure equations.
The curve then follows from a direct target constraint.

The `three_state_potts_mixed_boundary_symbolic` benchmark keeps `t2,t3`
symbolic through the standard resultant. Its 3,434 terms have degrees
`(omega,z,t2,t3) = (10,13,9,12)`. The specialization to the standard
sample is proportional to the numeric mixed polynomial, with a recorded
scale of `3/4096` under the original coefficient conventions.

### Boundary weights

Both [families](../loop_equations/benchmarks/_potts_boundary_family.py) use
`M1 = X1` and `M2 = X2`. The transformation and its inverse are polynomial
in `a` with determinant one. The weight affects the insertion alone, so
one can solve the X-correlator sector at a generic weight, apply its rules
to the symbolic equations, and pass only the resolvent sector to closure.
At levels 4/3 and the standard potential sample there are 16 such rules,
including `q__0_0 = 2*q__0/3`. The rules agree at `a=2` and `a=3` and
annihilate the symbolic correlator equations. Recompute the rules when
the couplings or levels change. Both families defer level-1 and level-2
auxiliary resolvents to final elimination.

| Property | [Fixed to free](../tests/test_interpolating_boundary.py) | [Fixed to mixed](../tests/test_mixed_interpolating_boundary.py) |
|---|---|---|
| Generic symmetry fixing the insertion | Exchange of nodes 1 and 2 | Identity |
| Reduced equations before basis change | 245 resolvent, 36 correlator | 486 resolvent, 69 correlator |
| Degree in `a` | 35 | 51 |
| Terms | 13,972 | 93,977 |
| Weights checked against numeric solves | 1/4, 1/3, 1/2, 3, 4, 9 | 1/4, 1/3, 1/2, 2, 3, 4 |

For the first family, `a=1/2` agrees with the weighted benchmark.
The degree in `omega` falls to 12 at `a=2` and to 5 at `a=0`. At `a=1`
the specialized polynomial still has degree 13 and contains the free
degree-5 factor. The additional S3 identity applies only at that endpoint.

For the second family, four linear substitutions leave one nonlinear
auxiliary. Factoring the remaining equations separates shared factors
introduced by denominator clearing. The [interpolation routine](../loop_equations/solver/carrier_interpolation.py)
computes a resultant of two distinct irreducible factors that contain
this auxiliary. It skips weights where degrees drop and checks the
interpolated coefficients above the predicted degree bound. The solver
takes the primitive part in `omega` and verifies proportionality to a
fresh solve at `a=3`. An earlier direct symbolic resultant chain exceeded
20 GB, while the interpolation run used about 1 GB.

Specialize this second polynomial to examine the endpoints. At `a=0`
the fixed polynomial occurs with a squared linear factor after aligning
the correlator basis. At `a=1` the mixed polynomial occurs up to a power
of `z` and overall scale. Direct numeric elimination at that special weight
has previously selected an incompatible degree-5 factor. The numeric
4/3 and 5/4 calculations agreed at the tested generic weight, and the
trace checks use `m_k = <tr (X0 + a*X1)^k>`.

To retain all three symbols `a,t2,t3` in the first family, use the Python API.
The registered final elimination fixes the potential coefficients.

```python
import sympy as sp
from loop_equations.benchmarks.interpolating_boundary import solve_interpolating_boundary_curve

result = solve_interpolating_boundary_curve(
    sp.Symbol("a"), parameter_substitution={}, final_eliminate=True
)
```

Two computations in June 2026 gave identical polynomial text with
110,997 terms and degrees `(omega,z,a,t2,t3) = (13,14,35,13,13)`. They
took 19.1 and 32.9 hours before the FLINT optimizations. This separate
calculation falls outside the routine test suite.

## Other potentials

| Benchmark | Levels | Degree in omega | Degree in z | Free moduli |
|---|---:|---:|---:|---:|
| `three_state_potts_quartic_node` | 5/4 | 15 | 28 | 12 |
| `three_state_potts_quartic_node_symbolic` | 5/5 | 15 | 28 | 11 |
| `three_state_potts_nonidentical_cubic` | 4/3 | 7 | 12 | 9 |
| `generic_cubic_two_matrix` | 3/2 | 4 | 5 | 3 |

### One quartic node

Node 2 has quartic term `t4*M2**4/4`. The resolvent uses cubic node 0.
Exchange of nodes 0 and 1 preserves the measure but changes the insertion.
Both runs use horizon 8 and defer auxiliary resolvents of lengths 1 and 2.
Per-node level caps previously reduced the degree in `omega` to 2.
Early substitution of `omega__1` introduced a common factor, causing
vanishing resultants and selection of a line. At resolvent level 6 and
horizon 9, levels 9 through 4 eliminated linearly before the nonlinear
stage at level 3.

At `(t2,t3,t4) = (2,3/2,1/2)`, the transformed curve has degrees
`(x,y) = (16,15)`. The first six moments after `1/z` depend on moduli.
The first two are `m1 = p__0` and `m2 = 2*p__2/3`. The identity variation
at node 0 gives `t3*m2 = <tr M1> + <tr M2> - (t2-1)*<tr M0>`, and
cubic-node symmetry equates the first moments of `M0` and `M1`.

The [symbolic reduction](../loop_equations/benchmarks/quartic_node_symbolic.py)
solves the level-5 correlator sector over `QQ(t2,t3,t4)`. The 233 rules
leave the 11 moduli listed in `EXPECTED_MODULI`. Relative to level 4,
`p__0_1_0_1_0_2` and `p__0_1_0_1_2_2` are now determined, while
`p__0_2_2_1_2_2` remains free. Compare specializations at matching levels.

Substitution and denominator clearing leave five protected auxiliaries.
For a pivot `A*u+B=0` and an equation `sum C_k*u^k=0` of degree `d`,
the [FLINT cascade](../loop_equations/solver/flint_cascade.py) forms
`sum C_k*(-B)^k*A^(d-k)` on the locus `A != 0`. It removes integer content
and monomial factors, periodically retains an independent set of rows,
then takes resultants of distinct irreducible factors. A reference solve
selects the factor by its leading coefficients and checks the entire
specialized polynomial up to scale.

The output has 111,314 terms of degrees `(t2,t3,t4) = (14,25,4)`.
The [symbolic tests](../tests/test_quartic_node_symbolic.py) use the
registered sample. Previous comparisons at levels 5/5 recorded scales
`3/2^23` at the registered sample and `1/12^4` at `(5/2,1,2/3)`.

### Three distinct cubic potentials

The sample `(t2,t3,s2,s3,r2,r3) = (2,3/2,3,1,5/2,2)` breaks all node
permutations. Use the native X-correlators with the resolvent on node 0.
For the six-coupling polynomial, run

```sh
uv run --locked python -m loop_equations.benchmarks three_state_potts_nonidentical_cubic \
  --spectral-curve --use-substitution-solver
```

At other levels, candidate selection has produced degrees 3, 4, 8 and 9.
The [substitution solver](../loop_equations/solver/flint_substitution.py)
compares the leading coefficients at the sample against a numeric resultant.
For `P = sum b_k(z)*omega**k`, the reference has constant `b_7` and
`b_6/b_7 = -(36*z**2 + 28*z + 41)/4`. The comparison stops at the first
coefficient involving a modulus because the two reductions can use
different bases. Agreement here leaves the moduli-dependent terms unchecked.

## Multi-matrix closure

The [model notes](../loop_equations/benchmarks/multimatrix_closure/README.md)
give the ordered actions, signed-sector reductions and symbolic results.
The search compares consecutive pairs of levels, starting at 3/2, 4/3
and 5/4. A stable pair has matching degrees, the normalized branch and a
shared prefix of at least four identical moments. The verdict describes
the tested levels. Further variations may impose additional relations.

At `g=1/16`, `two_matrix_quartic_ggg` and `two_matrix_quartic_gmg` share
the same monic polynomial of degrees (4,3). The `ggm` and `mgg` sign choices
yield no candidate at 3/2 and give degrees (6,7) at 4/3. The three-matrix
cubic gives (7,6). The standard resultant route also gives polynomials
of degree 1, 2 and 4 in `g`, respectively. The general quartic with
`(g,alpha,beta) = (1/16,1/13,1/11)` leaves no post-closure equations at
the registered levels. Its closure status remains inconclusive.

## Expanding sheets at infinity

Use `sheet_asymptotic_expansions(F, x, y)` for a plane curve or
`resolvent_sheet_expansions(P, z, omega)` for the resolvent. The
[Newton–Puiseux routine](../loop_equations/solver/spectral/sheets.py)
keeps rational powers with exponent greater than or equal to `order`.
The default is `-3/2`. Set `order=-9` to include the eighth moment
of a branch starting at `1/z`. Compare with `decaying_resolvent_moments`.

For each sheet the verification step examines the Newton polygon of
`F(x, series + eta)`. A single Newton correction can misidentify the
next exponent at a multiple root. Verification can dominate the cost
of deep expansions, and `verify=False` skips it. For algebraic roots
the diagnostic may use a bounded numerical zero test. Treat `verified`
as a consistency check in that case.

## Historical CPU measurements

The following comparison was recorded on the same machine on 21 October
2026, before and after moving polynomial operations to FLINT. The monic
polynomials agreed term by term. These timings describe that comparison
only and exclude the separate fully symbolic three-parameter run above.

| benchmark | before | after |
|---|---:|---:|
| `three_state_potts` | 2.8 s | 0.45 s |
| `three_state_potts_free_boundary` | 33 s | 2.7 s |
| `three_state_potts_mixed_boundary` | 69 s | 3.1 s |
| `three_state_potts_weighted_boundary` | 104 s | 4.0 s |
| `three_state_potts_nonidentical_cubic` | 98 s | 4.6 s |
| `three_state_potts_mixed_boundary_symbolic` | 284 s | 8.2 s |
| `three_state_potts_interpolating_boundary` (symbolic `a`) | 1687 s | 106 s |
| `three_state_potts_mixed_interpolating_boundary` (symbolic `a`) | 1355 s | 49 s |
| `three_state_potts_quartic_node` | 1188 s | 25 s |
| `three_state_potts_quartic_node_symbolic` | 2168 s | 127 s |
