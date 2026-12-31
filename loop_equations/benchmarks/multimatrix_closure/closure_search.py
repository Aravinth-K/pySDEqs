"""Test spectral-curve closure over a finite ladder of generation levels.

A rung produces a candidate when the eliminant has degree at least two in
``omega`` and admits a branch ``omega = 1/z + O(1/z**2)``. Two consecutive
candidates yield ``CLOSES`` when their degrees in ``omega`` and ``z`` agree
and their computed moments agree over the shared prefix of at least four terms.
The comparison includes symbolic correlator moduli.

``DOES_NOT_CLOSE`` records a finite search that ended with at least two
consecutive completed rungs without a qualifying candidate. A solver or
analysis failure interrupts that count. Other outcomes are ``INCONCLUSIVE``,
including documented model-specific exceptions to the non-closure verdict.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import Any

import sympy as sp

from ...solver.common.errors import _ResultantNoCandidate
from ...solver.spectral import analyze_resolvent_curve
from ...variables import loop_symbol
from .._standard import LoopEquationBenchmarkSpec, run_loop_equation_benchmark

# The default correlator level trails the resolvent level by one.
DEFAULT_LADDER: tuple[tuple[int, int], ...] = ((3, 2), (4, 3), (5, 4))

# The full shared prefix must agree, with at least this many moments.
MIN_STABLE_MOMENTS = 4


@dataclass
class LadderRung:
    """One (resolvent_level, correlator_level) evaluation."""

    resolvent_level: int
    correlator_level: int
    seconds: float
    spectral_polynomial: sp.Expr | None
    degree_omega: int | None
    degree_z: int | None
    moduli: list[str]
    has_decaying_branch: bool
    moduli_free_moments: list[str]
    moments: list[sp.Expr] | None = None
    error: str | None = None
    no_candidate_reason: str | None = None

    @property
    def closed_curve(self) -> bool:
        return (
            self.error is None
            and self.spectral_polynomial is not None
            and (self.degree_omega or 0) >= 2
            and self.has_decaying_branch
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "resolvent_level": self.resolvent_level,
            "correlator_level": self.correlator_level,
            "seconds": round(self.seconds, 2),
            "degree_omega": self.degree_omega,
            "degree_z": self.degree_z,
            "moduli_count": len(self.moduli),
            "moduli": self.moduli,
            "has_decaying_branch": self.has_decaying_branch,
            "resolvent_moments": [str(m) for m in (self.moments or [])],
            "moduli_free_moments": self.moduli_free_moments,
            "closed_curve": self.closed_curve,
            "error": self.error,
            **({"no_candidate_reason": self.no_candidate_reason} if self.no_candidate_reason is not None else {}),
        }


@dataclass
class ClosureVerdict:
    """The closure verdict for one model across the level ladder."""

    model_name: str
    symbolic: bool
    verdict: str  # "CLOSES" | "DOES_NOT_CLOSE" | "INCONCLUSIVE"
    closing_level: tuple[int, int] | None
    rungs: list[LadderRung] = field(default_factory=list)
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "symbolic": self.symbolic,
            "verdict": self.verdict,
            "closing_level": list(self.closing_level) if self.closing_level else None,
            "detail": self.detail,
            "rungs": [rung.as_dict() for rung in self.rungs],
        }


def _default_ladder(max_resolvent_level: int) -> tuple[tuple[int, int], ...]:
    """Default cubic-benchmark ladder extended to ``max_resolvent_level``."""
    start_level = DEFAULT_LADDER[0][0]
    if max_resolvent_level < start_level:
        return ()
    return tuple((level, level - 1) for level in range(start_level, max_resolvent_level + 1))


def _override_nonclosure_verdict(
    spec: LoopEquationBenchmarkSpec,
    verdict: str,
    detail: str,
) -> tuple[str, str]:
    """Report an inconclusive search for benchmarks with known solver limitations."""
    override = spec.extra_metadata.get("closure_search_verdict_override")
    if verdict != "DOES_NOT_CLOSE" or override != "INCONCLUSIVE":
        return verdict, detail

    reason = spec.extra_metadata.get(
        "closure_search_verdict_override_reason",
        "benchmark is marked as affected by a known closure-search solver artifact",
    )
    return "INCONCLUSIVE", f"{detail}. Inconclusive because {reason}"


def _evaluate_rung(
    spec: LoopEquationBenchmarkSpec,
    resolvent_level: int,
    correlator_level: int,
    *,
    symbolic: bool,
    keep_symbols: set[sp.Symbol],
    moment_order: int,
) -> LadderRung:
    z = sp.Symbol("z")
    omega = loop_symbol("omega")
    start = perf_counter()
    # Keep g symbolic through the resultant computation.
    run_spec = (
        replace(spec, force_numeric_final_parameters=False, default_symbolic_parameters=True)
        if symbolic
        else spec
    )
    try:
        result = run_loop_equation_benchmark(
            run_spec,
            resolvent_level=resolvent_level,
            correlator_level=correlator_level,
            final_eliminate=True,
            symbolic_parameters=symbolic,
            use_substitution_solver=False,
        )
        checkpoint = result.get("solver_checkpoint", {})
        curve = checkpoint.get("spectral_polynomial")
        analysis = analyze_resolvent_curve(
            curve,
            z,
            omega,
            keep_symbols=keep_symbols,
            moment_order=moment_order,
            degree_omega=checkpoint.get("spectral_polynomial_degree_omega"),
            degree_z=checkpoint.get("spectral_polynomial_degree_z"),
            compute_missing_degrees=False,
        )
    except Exception as exc:  # noqa: BLE001 -- retain rung failures in the verdict
        no_candidate = isinstance(exc, _ResultantNoCandidate)
        return LadderRung(
            resolvent_level=resolvent_level,
            correlator_level=correlator_level,
            seconds=perf_counter() - start,
            spectral_polynomial=None,
            degree_omega=None,
            degree_z=None,
            moduli=[],
            has_decaying_branch=False,
            moduli_free_moments=[],
            error=None if no_candidate else f"{type(exc).__name__}: {exc}",
            no_candidate_reason=str(exc) if no_candidate else None,
        )
    return LadderRung(
        resolvent_level=resolvent_level,
        correlator_level=correlator_level,
        seconds=perf_counter() - start,
        spectral_polynomial=curve,
        degree_omega=analysis.degree_omega,
        degree_z=analysis.degree_z,
        moduli=analysis.moduli,
        has_decaying_branch=analysis.has_decaying_branch,
        moduli_free_moments=[str(m) for m in analysis.moduli_free_moments],
        moments=analysis.moments,
    )


def _moments_agree(previous: list[sp.Expr] | None, current: list[sp.Expr] | None) -> bool:
    """Compare consecutive moment series in the shared correlator basis."""
    if not previous or not current:
        return False
    shared = min(len(previous), len(current))
    if shared < MIN_STABLE_MOMENTS:
        return False
    return all(sp.expand(previous[k] - current[k]) == 0 for k in range(shared))


def _stable_pair(previous: LadderRung, current: LadderRung) -> bool:
    """Check agreement in degrees and computed moments at consecutive levels."""
    if not (previous.closed_curve and current.closed_curve):
        return False
    if previous.degree_omega != current.degree_omega or previous.degree_z != current.degree_z:
        return False
    return _moments_agree(previous.moments, current.moments)


def search_closure(
    model: str | LoopEquationBenchmarkSpec,
    *,
    max_resolvent_level: int = 5,
    ladder: tuple[tuple[int, int], ...] | None = None,
    symbolic: bool = False,
    moment_order: int = 6,
    progress: Any = None,
) -> ClosureVerdict:
    """Climb the level ladder for ``model`` and return a closure verdict.

    ``model`` is a registered benchmark name or a spec. The level pairs
    remaining after filtering to ``resolvent_level <= max_resolvent_level``
    must be distinct. Changing just the correlator level is allowed.
    With ``symbolic=True`` the coupling ``g`` is kept symbolic.
    """
    if isinstance(model, str):
        from .._registry import BENCHMARKS  # lazy: avoids a registry<->subdir import cycle

        spec = BENCHMARKS[model]
    else:
        spec = model
    selected_ladder = _default_ladder(max_resolvent_level) if ladder is None else ladder
    rungs_to_run = [(rl, cl) for rl, cl in selected_ladder if rl <= max_resolvent_level]
    if len(set(rungs_to_run)) != len(rungs_to_run):
        raise ValueError("closure ladder requires distinct (resolvent_level, correlator_level) pairs")

    # Exclude the spectral variables and the symbolic coupling from the moduli.
    keep_symbols: set[sp.Symbol] = {sp.Symbol("z"), loop_symbol("omega"), sp.Symbol("g")}

    rungs: list[LadderRung] = []
    consecutive_non_closing = 0
    for resolvent_level, correlator_level in rungs_to_run:
        if progress is not None:
            progress("rung_start", {"resolvent_level": resolvent_level, "correlator_level": correlator_level})
        rung = _evaluate_rung(
            spec,
            resolvent_level,
            correlator_level,
            symbolic=symbolic,
            keep_symbols=keep_symbols,
            moment_order=moment_order,
        )
        rungs.append(rung)
        if progress is not None:
            progress("rung_done", rung.as_dict())

        if len(rungs) >= 2 and _stable_pair(rungs[-2], rung):
            previous_level = (rungs[-2].resolvent_level, rungs[-2].correlator_level)
            closing_level = (resolvent_level, correlator_level)
            moment_preview = [str(m) for m in (rung.moments or [])[:MIN_STABLE_MOMENTS]]
            return ClosureVerdict(
                model_name=spec.model_name,
                symbolic=symbolic,
                verdict="CLOSES",
                closing_level=closing_level,
                rungs=rungs,
                detail=(
                    f"stable deg_omega={rung.degree_omega}, deg_z={rung.degree_z} curve at "
                    f"levels {previous_level} and {closing_level} (moduli count {len(rung.moduli)}). "
                    f"Agreeing leading resolvent moments m1..m{MIN_STABLE_MOMENTS} = {moment_preview}"
                ),
            )

        if rung.error is None and not rung.closed_curve:
            consecutive_non_closing += 1
        else:
            consecutive_non_closing = 0

    if consecutive_non_closing >= 2:
        verdict = "DOES_NOT_CLOSE"
        detail = (
            f"no stable closing curve through level {rungs_to_run[-1]} after "
            f"{consecutive_non_closing} consecutive non-closing rungs"
        )
    else:
        verdict = "INCONCLUSIVE"
        detail = "ladder ended without a stable pair or two final consecutive completed non-closing rungs"
    verdict, detail = _override_nonclosure_verdict(spec, verdict, detail)
    return ClosureVerdict(
        model_name=spec.model_name,
        symbolic=symbolic,
        verdict=verdict,
        closing_level=None,
        rungs=rungs,
        detail=detail,
    )


__all__ = [
    "ClosureVerdict",
    "DEFAULT_LADDER",
    "LadderRung",
    "search_closure",
]
