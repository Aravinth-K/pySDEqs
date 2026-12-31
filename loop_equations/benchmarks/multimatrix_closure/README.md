# Multi-matrix loop equations at successive variation levels

These benchmarks use the actions in equations (4) and (8) of Khalkhali,
Pagliaroli, Parfeni and Smith,
[Bootstrapping the critical behavior of multi-matrix models](https://arxiv.org/abs/2409.07565).
They test whether finite sets of planar Schwinger–Dyson equations give
consistent algebraic relations for the resolvent as the variation levels
increase. The physical critical behaviour requires additional information
about the solution.

## Models and conventions

The weight is $\exp(-N\operatorname{Tr}S)$, with normalized trace
$\operatorname{tr}=\operatorname{Tr}/N$. The observable is
$\omega(z)=\langle\operatorname{tr}(z-A)^{-1}\rangle$. The equations also
make sense as formal identities when convergence of the integral is unknown.

The two-matrix action is

$$
S=\tfrac12(A^2+B^2)+\tfrac{u}{4}(A^4+B^4)
+\tfrac{\alpha}{2}ABAB+\beta A^2B^2.
$$

| Benchmark | $(u,\alpha,\beta)$ |
|---|---|
| `two_matrix_quartic_ggg` | $(g,g,g)$ |
| `two_matrix_quartic_gmg` | $(g,-g,g)$ |
| `two_matrix_quartic_ggm` | $(g,g,-g)$ |
| `two_matrix_quartic_mgg` | $(-g,g,g)$ |
| `two_matrix_quartic_general` | Independent coefficients, with $u$ called `g` in the code |

The three-matrix action for `three_matrix_cubic` is

$$
S=\tfrac12(A^2+B^2+C^2)+\tfrac{g}{3}(A^3+B^3+C^3)+g(ABC+ACB).
$$

[The model builders](_models.py) use noncommuting matrix symbols to
distinguish the traces of $ABAB$ and $A^2B^2$. The quartic actions admit
exchange of $A$ and $B$. The cubic action is permutation invariant, and
exchanging $B$ and $C$ preserves the insertion.

For the quartics, the [symmetry reduction](_specs.py) assumes a solution
invariant under each of $A\mapsto -A$ and $B\mapsto -B$. An ordinary trace
with an odd count of either letter then vanishes. A trace containing the
$A$-resolvent vanishes for an odd number of explicit $B$ insertions.
Applying these identities before elimination removes spurious alternatives
from product equations such as `omega*omega__1 = 0`.

## Running the search

From the project root with the dependencies installed, run

```sh
python -m loop_equations.benchmarks.multimatrix_closure two_matrix_quartic_gmg --progress
python -m loop_equations.benchmarks.multimatrix_closure two_matrix_quartic_ggg --symbolic
python -m loop_equations.benchmarks.multimatrix_closure --all
```

[The search](closure_search.py) tries pairs of (resolvent, correlator)
variation levels. The default sequence is `(3,2) → (4,3) → (5,4)`. A custom
sequence must use distinct pairs. Increasing only the correlator level
tests additional trace constraints at the same resolvent level.

A candidate polynomial $P(z,\omega)$ must have degree at least two in
$\omega$ and admit the formal expansion
$\omega=1/z+\sum_{k\ge1}m_k/z^{k+1}$. Its correlator moduli remain symbolic.

| Verdict | Evidence in this finite search |
|---|---|
| `CLOSES` | Two consecutive candidates agree in both degrees and in every computed moment of the common prefix, with at least four moments. |
| `DOES_NOT_CLOSE` | The last two or more consecutive levels completed without a qualifying candidate. A solver or analysis error interrupts this count. |
| `INCONCLUSIVE` | Neither criterion was met, or a known solver limitation prevents a negative verdict. |

The search computes six moments by default and stops at the first stable
pair. Higher variations may still impose further relations on the moduli.

## Polynomial comparisons

At $g=1/16$, the [regression tests](../../../tests/test_multimatrix_closure.py)
also compare the **entire polynomials** from the two listed levels. In
each row their difference expands to zero in the reported basis. The
three-matrix row uses a custom sequence.

| Benchmark | Compared levels | Degrees $(\omega,z)$ | Free correlators |
|---|---|---|---|
| `two_matrix_quartic_ggg` | (3,2) and (4,3) | (4,3) | `p__0_0` |
| `two_matrix_quartic_gmg` | (3,2) and (4,3) | (4,3) | `p__0_0` |
| `two_matrix_quartic_ggm` | (4,3) and (5,4) | (6,7) | `p__0_0`, `p__0_1_0_1` |
| `two_matrix_quartic_mgg` | (4,3) and (5,4) | (6,7) | `p__0_0`, `p__0_1_0_1` |
| `three_matrix_cubic` | (3,2) and (3,3) | (7,6) | `p__0`, `p__0_1` |

For example, the cubic comparison runs as follows.

```python
from loop_equations.benchmarks.multimatrix_closure import search_closure

result = search_closure("three_matrix_cubic", ladder=((3, 2), (3, 3)))
print(result.verdict, result.closing_level)
```

The `ggm` and `mgg` searches have no candidate at (3,2). To compute a
single relation at (4,3), run

```sh
python -m loop_equations.benchmarks two_matrix_quartic_ggm \
  --spectral-curve --resolvent-level 4 --correlator-level 3
```

### Symbolic coupling

[The symbolic solver](symbolic_curves.py) keeps $g$ symbolic in the
resultant calculation. It uses the numeric curve at $g=1/16$ to select a
factor of the symbolic eliminant. At the first level in each row above,
the degrees in $g$ are $1,1,2,2,4$, respectively. The numeric reference
enters the selection, so a match there alone cannot establish which
component contains the physical solution for all $g$.

```python
from loop_equations.benchmarks.multimatrix_closure import symbolic_resolvent_curve

curve = symbolic_resolvent_curve("two_matrix_quartic_ggg", 3, 2)
print(curve)
```

### Projected collision conditions

The projection starts with
$D(z)=\operatorname{Res}_{\omega}(P,\partial_{\omega}P)$.
A finite repeated root of $D$ must satisfy $D=D'=0$ at the same $z$.
Setting `branch_derivative_order=2` adds $D''=0$, and higher orders work
similarly. Projected equations in the remaining parameters give candidates.
A degree drop in $z$ can introduce a spurious value, and pairwise
resultants can vanish at different roots. Verify a common finite root
after specializing the parameters.

```python
import sympy as sp
from loop_equations.benchmarks.multimatrix_closure import symbolic_curve_critical_locus

g, p = sp.symbols("g p__0_0")
projection = symbolic_curve_critical_locus(
    "two_matrix_quartic_ggg", 3, 2, parameters=[g, p], target_parameter=g
)
print(projection.factors)
```

Here $p$ is free, so the projection describes a locus in $(g,p)$. It
does not determine a single critical coupling.

### Algebraic branch collisions

A root of multiplicity $d$ in $\omega$ at a fixed $z$ satisfies
$P=\partial_\omega P=\cdots=\partial_\omega^{d-1}P=0$ with
$\partial_\omega^dP\ne0$. For the quartic polynomial this gives the system

```python
import sympy as sp
from loop_equations.benchmarks.multimatrix_closure import symbolic_curve_derivative_critical_point

z, omega, g, p = sp.symbols("z omega g p__0_0")
points = symbolic_curve_derivative_critical_point(
    "two_matrix_quartic_ggg", 3, 2,
    point_variables=(z, omega, g, p),
    point_derivatives=((0, 0), (0, 1), (0, 2), (0, 3)),
)
print(points.point_solutions)
```

The table lists exact collisions, with matching signs in each pair.
Here $p=\langle\operatorname{tr}A^2\rangle$ and
$q=\langle\operatorname{tr}ABAB\rangle$.

| Model suffix | $g$ | $(z,\omega)$ | $p$ | $q$ | Multiplicity |
|---|---|---|---|---|---|
| `ggg`, `gmg` | $1/289$ | $(\pm 4i\sqrt{17},\pm i/\sqrt{17})$ | $-663/4$ | — | 4 |
| `ggm` | $3$ | $(0,0)$ | $5/12$ | $35/144$ | 6 |
| `ggm` | $-9$ | $(\pm 2/3,\pm 4/3)$ | $-1/324$ | $-361/11664$ | 6 |
| `mgg` | $9$ | $(\pm 2/3,\pm 4/3)$ | $-1/324$ | $361/11664$ | 6 |
| `mgg` | $-3$ | $(0,0)$ | $5/12$ | $-35/144$ | 6 |

For a positive measure on Hermitian matrices, $p\ge 0$. Every row with
negative $p$ therefore lies outside that regime. Positive $p$ alone also
leaves open whether a physical solution reaches the collision.

At the fourfold collisions $\partial_zP\ne0$, so the leading balance
gives $\omega-\omega_c\sim C(z-z_c)^{1/4}$. At the sixfold collisions
$\partial_zP=0$. With $z-z_c=t^3$ and $\omega-\omega_c=ut$, the leading
coefficient of $t^6$ is proportional to $u^3(64-3u^3)$ at the origin and
$u^3(512+9u^3)$ at the other points. The nonzero roots give branches of
exponent $1/3$. Further expansion is needed for the roots at $u=0$.

The three-matrix cubic has a degree-seven relation. Its maximal physically
accessible collision remains open.

## Independent quartic couplings

At $(g,\alpha,\beta)=(1/16,1/13,1/11)$ the standard pipeline for
`two_matrix_quartic_general` leaves zero post-closure equations at the
default levels. This [expected outcome](../../../tests/test_curve_oracles.py)
is recorded as `INCONCLUSIVE` in the closure search.

An exploratory calculation also tried lexicographic Gröbner elimination
on the constraints carried out of the linear stage, with the free moduli
sampled numerically. Through (8,7) it found no relation in $(z,\omega)$
alone. The last calculation had 314 constraints, 23 auxiliary resolvents
and four sampled moduli. A symbolic attempt at (5,4) stopped during
correlator reduction over $\mathbb{Q}(g,\alpha,\beta)$. These exploratory
calculations are outside the regression suite. The general curve remains
undetermined.
