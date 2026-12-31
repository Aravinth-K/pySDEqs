"""Internal stage results; historical dictionary formats live at the boundaries.

Entries are the authoritative equations and their provenance. Equation lists are
derived only for public results and checkpoints, never carried as parallel state.
These records are not pickled: the explicit adapters retain the existing disk
format so checkpoints written before this refactor still resume.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import sympy as sp

from .common.tracked import TrackedEquation, _tracked_expressions


@dataclass(frozen=True)
class LinearStageState:
    levels: list[int]
    data_by_level: dict[int, dict[str, Any]]
    closure_start_level: int
    entries: list[TrackedEquation]
    correlator_rule_fingerprint: str = ""

    @property
    def equations(self) -> list[sp.Expr]:
        return _tracked_expressions(self.entries)

    def to_checkpoint_result(self) -> dict[str, Any]:
        """The existing completed-levelwise checkpoint's ``Result`` field."""
        return {
            "LinearLevels": self.levels,
            "LinearStageDataByLevel": self.data_by_level,
            "ClosureStartLevel": self.closure_start_level,
            "ClosureBaseEntries": self.entries,
            "ClosureBaseEquations": self.equations,
        }

    @classmethod
    def from_checkpoint_result(
        cls, payload: dict[str, Any], *, correlator_rule_fingerprint: str = ""
    ) -> LinearStageState:
        return cls(
            levels=payload["LinearLevels"],
            data_by_level=payload["LinearStageDataByLevel"],
            closure_start_level=payload["ClosureStartLevel"],
            entries=payload["ClosureBaseEntries"],
            correlator_rule_fingerprint=correlator_rule_fingerprint,
        )


@dataclass(frozen=True)
class ClosureStageState:
    entries: list[TrackedEquation]
    solved_variables: list[sp.Symbol]
    protected_variables: list[sp.Symbol]
    representation: str

    @property
    def equations(self) -> list[sp.Expr]:
        return _tracked_expressions(self.entries)

    @classmethod
    def from_closure_data(cls, data: dict[str, Any], entries: list[TrackedEquation]) -> ClosureStageState:
        """Adapt the arithmetic kernel's existing return value at the stage boundary."""
        return cls(entries, data["SolvedVariables"], data["ProtectedVariables"], data["Representation"])

    def to_closure_data(self) -> dict[str, Any]:
        """The unchanged metadata shape exposed in public results and checkpoints."""
        return {
            "SolvedVariables": self.solved_variables,
            "ProtectedVariables": self.protected_variables,
            "Representation": self.representation,
        }

    def to_checkpoint_payload(self, config: dict[str, Any]) -> dict[str, Any]:
        return {
            "Config": config,
            "ResolventLinearClosureData": self.to_closure_data(),
            "PostEntries": self.entries,
        }

    @classmethod
    def from_checkpoint_payload(cls, payload: dict[str, Any]) -> ClosureStageState:
        return cls.from_closure_data(payload["ResolventLinearClosureData"], payload["PostEntries"])
