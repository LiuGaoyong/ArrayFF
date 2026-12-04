"""Declared but unimplemented models must fail loudly, not silently."""

from __future__ import annotations

import pytest

from arrayff import available_potentials, get_potential


def test_registry_marks_placeholders():
    status = available_potentials()
    assert status["meam"] is True
    assert status["uf3"] is True
    assert status["uf2"] is True
    assert status["pqeq"] is True
    assert status["eem"] is True
    assert status["lj"] is True


def test_get_potential_rejects_unknown():
    with pytest.raises(KeyError):
        get_potential("not-a-potential")


