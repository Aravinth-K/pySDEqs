from __future__ import annotations


class _ResultantNoCandidate(Exception):
    pass


class NoSpectralEquationsError(ValueError):
    """Raised when equation filtering leaves nothing for spectral elimination."""
