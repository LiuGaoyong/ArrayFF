"""Pluggable parallel backend implementations for :mod:`arrayff.parallel`.

Backends are intentionally not imported eagerly here so optional dependencies
(``ray``, ``dask``, ``distributed``, ``dask_mpi``, ``mpi4py``) remain lazy.
"""

from __future__ import annotations
