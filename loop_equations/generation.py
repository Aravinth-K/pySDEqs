"""Schwinger-Dyson loop-equation generation.

Each ``(variation, node)`` equation is accumulated as a map
``{(z_power, loop-symbol product): coefficient}`` and emitted ONCE as a canonical
expanded SymPy ``Add`` -- exactly the expression ``sp.expand`` makes of the
Wolfram-style construction (action term minus Jacobian term), without building
and re-expanding the nested intermediate products. Downstream deduplication,
symmetry reduction and pivot choice key on these canonical expressions, so the
emitted form is load-bearing.
"""

from __future__ import annotations

import warnings
from typing import Any, Literal, overload

import sympy as sp

from .model import LoopModel
from .results import LoopEquationGenerationResult, LoopEquationSource, UniqueLoopEquation
from .variables import Word, is_expanded_polynomial, loop_symbol
from .words import canonical_dihedral_word, canonical_reversal_word, variation_list_up_to_level

#: One term of the resolvent insertion ``delta(word)``:
#: ``(z_power, loop symbol or None for the unit correlator, sign, word length)``.
_DeltaTerm = tuple[int, sp.Symbol | None, int, int]
_MonomialKey = tuple[int, tuple[sp.Symbol, ...]]


class LoopEquationTruncationError(ValueError):
    """A generated loop equation referenced words beyond ``model.max_level``.

    Zeroing such words silently changes the equations (and therefore the
    spectral curve). For a potential of degree ``d``, level-``l`` resolvent
    variations insert words up to length ``l + d - 1``; build the model with
    ``max_level`` at least that large.
    """


def _emits_monomial_wise(coeff: sp.Expr) -> bool:
    """Whether ``Mul(term, z**k, *loop_symbols)`` is already ``sp.expand``'s form for every term.

    True for rational polynomials, and for terms carrying one expanded polynomial
    denominator (``2*alpha/(2*alpha*beta - 2*gamma**2)``): multiplying such a term
    by fresh symbols leaves expand's numerator/denominator split unchanged.
    """
    for term in sp.Add.make_args(coeff):
        denominators = 0
        for factor in sp.Mul.make_args(term):
            if factor.is_Pow and factor.exp == -1 and factor.base.is_Add and is_expanded_polynomial(factor.base):
                denominators += 1
            elif not (factor.is_Rational or factor.is_Symbol or _is_positive_symbol_power(factor)):
                return False
        if denominators > 1:
            return False
    return True


def _is_positive_symbol_power(factor: sp.Expr) -> bool:
    return factor.is_Pow and factor.base.is_Symbol and factor.exp.is_Integer and factor.exp > 0


def _split_variation_on_letter(variation: tuple[Word, Word], matrix_index: Any) -> list[tuple[Word, Word]]:
    """Every way the Jacobian of ``tr(left . right)`` splits on ``matrix_index``."""
    left, right = variation
    splits = [(left[:pos], right + left[pos + 1 :]) for pos, index in enumerate(left) if index == matrix_index]
    splits.extend((right[pos + 1 :], right[:pos] + left) for pos, index in enumerate(right) if index == matrix_index)
    return splits


class _LoopEquationBuilder:
    """Builds the resolvent and correlator loop equations of one model.

    Word canonicalisation, the resolvent insertion ``delta(word)`` and the loop
    symbols are cached per builder (``LoopModel`` is unhashable, so the caches
    live here rather than on the model). Every loop word is length-checked as it
    is generated, so an equation can never silently drop a word beyond
    ``model.max_level``.
    """

    def __init__(self, model: LoopModel):
        self.model = model
        self._r = model.resolvent_index
        self._z = model.spectral_parameter
        self._max_level = model.max_level
        self._schema = model.loop_schema
        self._symbol_level: dict[sp.Symbol, tuple[bool, int]] = {}
        self._resolvent_symbols: dict[Word, sp.Symbol] = {}
        self._correlator_symbols: dict[Word, sp.Symbol | None] = {}
        self._splits: dict[Word, tuple[int, Word]] = {}
        self._deltas: dict[Word, tuple[_DeltaTerm, ...]] = {}
        # Monomial-wise emission reproduces ``sp.expand`` exactly for rational
        # polynomial couplings, optionally over one polynomial denominator (every
        # registered benchmark); anything else (radicals, floats, Laurent terms) is
        # re-expanded once per equation -- exact, but without the speed-up.
        self._monomial_wise = all(
            _emits_monomial_wise(coeff) for coeffs in model.action_coefficient_vectors.values() for coeff in coeffs
        )
        if not self._monomial_wise:
            warnings.warn(
                "action coefficients are neither rational polynomials nor single-denominator rational "
                "functions; each generated loop equation is re-expanded with sp.expand (slower)",
                stacklevel=2,
            )
        self.max_resolvent_level = 0
        self.max_correlator_level = 0

    def _resolvent_symbol(self, word: Word) -> sp.Symbol:
        symbol = self._resolvent_symbols.get(word)
        if symbol is None:
            symbol = self._resolvent_symbols[word] = loop_symbol(self.model.resolvent_symbol, word)
            self._symbol_level[symbol] = (True, len(word))
        return symbol

    def _correlator_symbol(self, word: Word) -> sp.Symbol | None:
        """Dihedral-canonical correlator symbol; ``None`` for the unit (empty) trace."""
        if word in self._correlator_symbols:
            return self._correlator_symbols[word]
        symbol = None
        if word:
            symbol = loop_symbol(self.model.correlator_symbol, canonical_dihedral_word(word))
            self._symbol_level[symbol] = (False, len(word))
        self._correlator_symbols[word] = symbol
        return symbol

    def _split(self, word: Word) -> tuple[int, Word]:
        """``(resolvent letters stripped from both ends, reversal-canonical core)``."""
        split = self._splits.get(word)
        if split is None:
            positions = [i for i, index in enumerate(word) if index != self._r]
            if not positions:
                split = (len(word), ())
            else:
                first, last = positions[0], positions[-1]
                split = (first + len(word) - last - 1, canonical_reversal_word(word[first : last + 1]))
            self._splits[word] = split
        return split

    def _delta(self, word: Word) -> tuple[_DeltaTerm, ...]:
        """``z**h omega_core - sum_{m=1..h} z**(h-m) p_{core . r**(m-1)}`` as terms."""
        delta = self._deltas.get(word)
        if delta is None:
            head, core = self._split(word)
            terms: list[_DeltaTerm] = [(head, self._resolvent_symbol(core), 1, len(core))]
            for m in range(1, head + 1):
                correlator_word = core + (self._r,) * (m - 1)
                terms.append((head - m, self._correlator_symbol(correlator_word), -1, len(correlator_word)))
            delta = self._deltas[word] = tuple(terms)
        return delta

    def resolvent_equation(self, variation: tuple[Word, Word], matrix_index: Any) -> sp.Expr:
        left, right = variation
        terms: dict[_MonomialKey, sp.Expr] = {}
        longest = 0
        for schema_word, coeff in zip(self._schema, self.model.action_coefficient_vectors[matrix_index], strict=True):
            if coeff == 0:
                continue
            for z_power, symbol, sign, length in self._delta(right + schema_word + left):
                longest = max(longest, length)
                _accumulate(terms, z_power, (symbol,), coeff if sign > 0 else -coeff)
        if matrix_index == self._r:
            for z_left, symbol_left, sign_left, length_left in self._delta(left):
                for z_right, symbol_right, sign_right, length_right in self._delta(right):
                    longest = max(longest, length_left, length_right)
                    sign = sp.Integer(-sign_left * sign_right)
                    _accumulate(terms, z_left + z_right, (symbol_left, symbol_right), sign)
        for split_left, reduced in _split_variation_on_letter(variation, matrix_index):
            correlator = self._correlator_symbol(split_left)
            longest = max(longest, len(split_left))
            for z_power, symbol, sign, length in self._delta(reduced):
                longest = max(longest, length)
                _accumulate(terms, z_power, (correlator, symbol), sp.Integer(-sign))
        return self._emit(terms, longest)

    def correlator_equation(self, variation: tuple[Word, Word], matrix_index: Any) -> sp.Expr:
        left, right = variation
        terms: dict[_MonomialKey, sp.Expr] = {}
        longest = 0
        for schema_word, coeff in zip(self._schema, self.model.action_coefficient_vectors[matrix_index], strict=True):
            if coeff == 0:
                continue
            word = right + schema_word + left
            longest = max(longest, len(word))
            _accumulate(terms, 0, (self._correlator_symbol(word),), coeff)
        for left_word, right_word in _split_variation_on_letter(variation, matrix_index):
            head, core = self._split(right_word)
            longest = max(longest, len(left_word), len(right_word))
            _accumulate(
                terms,
                0,
                (self._correlator_symbol(left_word), self._correlator_symbol(core + (self._r,) * head)),
                sp.Integer(-1),
            )
        return self._emit(terms, longest)

    def _emit(self, terms: dict[_MonomialKey, sp.Expr], longest: int) -> sp.Expr:
        if longest > self._max_level:
            raise LoopEquationTruncationError(
                f"loop equation references words of length {longest}, beyond model.max_level = "
                f"{self._max_level}; rebuild the model with max_level >= {longest} for exact equations"
            )
        z = self._z
        if not self._monomial_wise:
            equation = sp.expand(
                sp.Add(*(coeff * z**z_power * sp.Mul(*symbols) for (z_power, symbols), coeff in terms.items()))
            )
            self._record_levels(equation.free_symbols)
            return equation
        args: list[sp.Expr] = []
        present: set[sp.Symbol] = set()
        for (z_power, symbols), coeff in terms.items():
            if coeff == 0:
                continue
            present.update(symbols)
            monomial = (z**z_power, *symbols) if z_power else symbols
            args.extend(sp.Mul(term, *monomial) for term in sp.Add.make_args(coeff))
        self._record_levels(present)
        return sp.Add(*args)

    def _record_levels(self, symbols) -> None:
        for symbol in symbols:
            level = self._symbol_level.get(symbol)
            if level is None:
                continue
            is_resolvent, length = level
            if is_resolvent:
                self.max_resolvent_level = max(self.max_resolvent_level, length)
            else:
                self.max_correlator_level = max(self.max_correlator_level, length)


def _accumulate(terms: dict[_MonomialKey, sp.Expr], z_power: int, symbols: tuple, coeff: sp.Expr) -> None:
    key = (z_power, tuple(sorted((symbol for symbol in symbols if symbol is not None), key=str)))
    previous = terms.get(key)
    terms[key] = coeff if previous is None else previous + coeff


def create_resolvent_loop_equation(model: LoopModel, word_list: tuple[Word, Word], matrix_index: Any) -> sp.Expr:
    """Build one resolvent loop equation for a variation and matrix index."""
    left, right = word_list
    return _LoopEquationBuilder(model).resolvent_equation((tuple(left), tuple(right)), matrix_index)


def create_correlator_loop_equation(model: LoopModel, word_list: tuple[Word, Word], matrix_index: Any) -> sp.Expr:
    """Build one correlator loop equation for a variation and matrix index."""
    left, right = word_list
    return _LoopEquationBuilder(model).correlator_equation((tuple(left), tuple(right)), matrix_index)


def _generate(
    model: LoopModel,
    level: int,
    sector: Literal["resolvent", "correlator"],
    deduplicate: bool,
    return_provenance: bool,
) -> list[sp.Expr] | LoopEquationGenerationResult:
    """Every ``(variation, node)`` equation up to ``level`` (uniform over nodes), in
    variation-major order; deduplicated by expression keeping first occurrences."""
    if level < 0:
        raise ValueError(f"generation level must be nonnegative, got {level}")
    if level > model.max_level:
        raise ValueError(f"level {level} exceeds model.max_level {model.max_level}")
    builder = _LoopEquationBuilder(model)
    build = builder.resolvent_equation if sector == "resolvent" else builder.correlator_equation
    if not return_provenance:
        equations = (
            build(variation, matrix_index)
            for variation in variation_list_up_to_level(model, level)
            for matrix_index in model.matrix_indices
        )
        return list(dict.fromkeys(equations)) if deduplicate else list(equations)
    grouped: dict[sp.Expr, list[LoopEquationSource]] = {}
    raw_index = 0
    for variation_index, variation in enumerate(variation_list_up_to_level(model, level), start=1):
        for matrix_index in model.matrix_indices:
            raw_index += 1
            source = LoopEquationSource(raw_index, variation_index, variation, matrix_index)
            grouped.setdefault(build(variation, matrix_index), []).append(source)
    return LoopEquationGenerationResult(
        raw_equation_count=raw_index,
        unique_entries=[UniqueLoopEquation(equation, sources) for equation, sources in grouped.items()],
        unique_equations=list(grouped),
        max_resolvent_loop_function_level=builder.max_resolvent_level,
        max_correlator_loop_function_level=builder.max_correlator_level,
    )


@overload
def generate_resolvent_loop_equations(
    model: LoopModel, level: int, *, deduplicate: bool = ..., return_provenance: Literal[False] = ...
) -> list[sp.Expr]: ...
@overload
def generate_resolvent_loop_equations(
    model: LoopModel, level: int, *, deduplicate: bool = ..., return_provenance: Literal[True]
) -> LoopEquationGenerationResult: ...
def generate_resolvent_loop_equations(
    model: LoopModel, level: int, *, deduplicate: bool = False, return_provenance: bool = False
) -> list[sp.Expr] | LoopEquationGenerationResult:
    """Generate resolvent loop equations up to ``level`` (applied uniformly to every node).

    Set ``deduplicate`` for unique equations only, or ``return_provenance`` for
    the full typed generation result. Raises :class:`LoopEquationTruncationError`
    if any equation would reference a word beyond ``model.max_level`` (never
    silently truncates).
    """
    return _generate(model, level, "resolvent", deduplicate, return_provenance)


@overload
def generate_correlator_loop_equations(
    model: LoopModel, level: int, *, deduplicate: bool = ..., return_provenance: Literal[False] = ...
) -> list[sp.Expr]: ...
@overload
def generate_correlator_loop_equations(
    model: LoopModel, level: int, *, deduplicate: bool = ..., return_provenance: Literal[True]
) -> LoopEquationGenerationResult: ...
def generate_correlator_loop_equations(
    model: LoopModel, level: int, *, deduplicate: bool = False, return_provenance: bool = False
) -> list[sp.Expr] | LoopEquationGenerationResult:
    """Generate correlator loop equations up to ``level``; see :func:`generate_resolvent_loop_equations`."""
    return _generate(model, level, "correlator", deduplicate, return_provenance)


def get_resolvent_variables(model: LoopModel, level: int) -> list[sp.Symbol]:
    """Return resolvent variables generated at exactly ``level``."""
    return [loop_symbol(model.resolvent_symbol, word) for word in model.resolvent_words_by_level.get(level, ())]


def get_correlator_variables(model: LoopModel, level: int) -> list[sp.Expr]:
    """Return correlator variables generated at exactly ``level``."""
    return [loop_symbol(model.correlator_symbol, word) for word in model.correlator_words_by_level.get(level, ())]


def get_all_resolvent_variables(model: LoopModel, max_level: int) -> list[sp.Symbol]:
    """Return resolvent variables from level 1 through ``max_level``."""
    upper = min(max_level, model.max_level)
    return [var for level in range(1, upper + 1) for var in get_resolvent_variables(model, level)]


def get_all_correlator_variables(model: LoopModel, max_level: int) -> list[sp.Expr]:
    """Return correlator variables from level 1 through ``max_level``."""
    upper = min(max_level, model.max_level)
    return [var for level in range(1, upper + 1) for var in get_correlator_variables(model, level)]


def max_schema_length(model: LoopModel) -> int:
    """Length of the longest action-derivative (schema) word, i.e. ``d_max - 1``.

    A degree-``d`` node potential differentiates to a ``(d - 1)``-letter word,
    so this equals ``d_max - 1`` where ``d_max`` is the highest node-potential
    degree (the schema is the union over all nodes, so one high-degree node
    raises it for the whole model). It is the amount by which a
    generation-level-``L`` variation can lengthen a loop word: the longest word
    any level-``L`` equation references is ``L + max_schema_length(model)``.
    """
    return max((len(word) for word in model.loop_schema), default=0)


def required_exact_max_level(model: LoopModel, resolvent_level: int, correlator_level: int = 0) -> int:
    """Minimal variable horizon (``max_level``) for exact, untruncated generation.

    A generation-level-``L`` equation references loop words up to length
    ``L + max_schema_length(model)`` (see :class:`LoopEquationTruncationError`).
    Carrying every such word as an unknown -- so nothing is ever silently zeroed
    -- requires::

        model.max_level >= max(resolvent_level, correlator_level) + max_schema_length(model)

    For a cubic action (``max_schema_length == 2``) at the default levels
    ``(resolvent_level, correlator_level) == (3, 2)`` this is ``5``; for a
    quartic node (``max_schema_length == 3``) at resolvent level ``L`` it is
    ``L + 3``. Generation is uniform: every node is treated as if it had the
    maximal degree, so no loop word is ever dropped.
    """
    return max(resolvent_level, correlator_level) + max_schema_length(model)
