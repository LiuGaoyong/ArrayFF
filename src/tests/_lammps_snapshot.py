"""Shared helpers for co-located offline LAMMPS snapshots and live LAMMPS runs.

Every potential unit test file ``src/tests/test_<name>.py`` with a LAMMPS
counterpart keeps an offline snapshot ``src/tests/test_<name>.npz`` in the
same directory (loaded via :func:`load_snapshot`).  Live LAMMPS tests call
:func:`require_lammps`, which automatically enables them whenever a LAMMPS
binary is installed and skips them cleanly when it is absent (or lacks an
optional LAMMPS package).
"""

from __future__ import annotations

import functools
import os
import pathlib
import shlex
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.lammps import Prism
from ase.io import write

_LMP_CANDIDATES = ("lmp_serial", "lmp", "lmp_mpi", "lmp_stable", "lammps")


def find_lammps() -> str | None:
    """Locate an installed LAMMPS executable, or return ``None``.

    Honours ``LAMMPS_COMMAND`` (an explicitly empty value disables LAMMPS)
    and ``ASE_LAMMPSRUN_COMMAND`` before searching ``PATH`` for common
    LAMMPS binary names.
    """
    if "LAMMPS_COMMAND" in os.environ:
        raw = os.environ["LAMMPS_COMMAND"].strip()
        if not raw:
            return None
        token = shlex.split(raw)[0]
        resolved = shutil.which(token)
        if resolved is not None:
            return resolved
        return token if pathlib.Path(token).is_file() else None

    ase_cmd = os.environ.get("ASE_LAMMPSRUN_COMMAND", "").strip()
    if ase_cmd:
        token = shlex.split(ase_cmd)[0]
        resolved = shutil.which(token)
        if resolved is not None:
            return resolved

    for name in _LMP_CANDIDATES:
        resolved = shutil.which(name)
        if resolved is not None:
            return resolved
    return None


@functools.lru_cache(maxsize=4)
def _lammps_styles(cmd: str) -> dict[str, frozenset[str]]:
    """Parse available pair / fix / kspace styles from ``<cmd> -h``."""
    try:
        proc = subprocess.run(
            [cmd, "-h"],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
    except OSError:
        return {}
    text = proc.stdout + "\n" + proc.stderr
    sections = {
        "pair": "* Pair styles:",
        "fix": "* Fix styles",
        "kspace": "* KSpace style:",
    }
    found: dict[str, set[str]] = {k: set() for k in sections}
    current: str | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("* "):
            current = None
            for key, prefix in sections.items():
                if stripped.startswith(prefix):
                    current = key
                    break
            continue
        if current is None:
            continue
        if not stripped:
            continue
        for tok in stripped.split():
            if not tok.startswith("*"):
                found[current].add(tok)
    return {k: frozenset(v) for k, v in found.items()}


def lammps_has_style(cmd: str, kind: str, style: str) -> bool:
    """Return True if ``cmd`` advertises ``style`` under ``kind``."""
    styles = _lammps_styles(cmd).get(kind, frozenset())
    return not styles or style in styles


def require_lammps(
    *,
    pair_styles: Sequence[str] = (),
    fix_styles: Sequence[str] = (),
    kspace_styles: Sequence[str] = (),
) -> str:
    """Return the LAMMPS executable path or ``pytest.skip`` if unavailable."""
    cmd = find_lammps()
    if cmd is None:
        pytest.skip("LAMMPS executable is not installed")
    for style in pair_styles:
        if not lammps_has_style(cmd, "pair", style):
            pytest.skip(f"LAMMPS ({cmd}) missing pair_style {style!r}")
    for style in fix_styles:
        if not lammps_has_style(cmd, "fix", style):
            pytest.skip(f"LAMMPS ({cmd}) missing fix {style!r}")
    for style in kspace_styles:
        if not lammps_has_style(cmd, "kspace", style):
            pytest.skip(f"LAMMPS ({cmd}) missing kspace_style {style!r}")
    return cmd


def snapshot_path(test_file: str | pathlib.Path) -> pathlib.Path:
    """Return the co-located ``.npz`` path for ``test_file``."""
    return pathlib.Path(test_file).with_suffix(".npz")


def load_snapshot(test_file: str | pathlib.Path) -> dict[str, np.ndarray]:
    """Load the co-located ``.npz`` snapshot next to ``test_file``."""
    path = snapshot_path(test_file)
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def unpack_frames(
    snap: Mapping[str, np.ndarray], case: str
) -> list[dict[str, Any]]:
    """Unpack multi-frame structures and LAMMPS references for ``case``."""
    numbers = np.asarray(snap[f"{case}_numbers"], dtype=int)
    positions = np.asarray(snap[f"{case}_positions"], dtype=float)
    cells = np.asarray(snap[f"{case}_cell"], dtype=float)
    pbc = np.asarray(snap[f"{case}_pbc"], dtype=bool)
    energies = np.asarray(snap[f"{case}_energy"], dtype=float)
    forces = np.asarray(snap[f"{case}_forces"], dtype=float)
    charges = (
        np.asarray(snap[f"{case}_charges"], dtype=float)
        if f"{case}_charges" in snap
        else None
    )
    layers = (
        np.asarray(snap[f"{case}_layers"], dtype=int)
        if f"{case}_layers" in snap
        else None
    )
    n_frames = int(energies.shape[0])
    frames: list[dict[str, Any]] = []
    for idx in range(n_frames):
        atoms = Atoms(
            numbers=numbers.copy(),
            positions=positions[idx].copy(),
            cell=cells[idx].copy(),
            pbc=pbc.copy(),
        )
        if charges is not None:
            atoms.set_initial_charges(charges[idx].copy())
        if layers is not None:
            atoms.arrays["mol-id"] = layers.copy()
        frames.append(
            {
                "atoms": atoms,
                "energy": float(energies[idx]),
                "forces": forces[idx].copy(),
                "charges": None if charges is None else charges[idx].copy(),
                "layers": None if layers is None else layers.copy(),
            }
        )
    return frames


def assert_frames_match(
    pot: Any,
    frames: Sequence[Mapping[str, Any]],
    *,
    energy_atol: float = 1e-8,
    energy_rtol: float = 1e-8,
    force_atol: float = 1e-7,
    check_forces: bool = True,
) -> tuple[float, float]:
    """Check ``pot`` against archived frames and return ``(E_MAE, F_RMSE)``."""
    e_errs: list[float] = []
    f_sq: list[np.ndarray] = []
    for frame in frames:
        atoms = frame["atoms"]
        e_ref = float(frame["energy"])
        f_ref = np.asarray(frame["forces"], dtype=float)
        e_val, f_val = pot.energy_and_forces(atoms)
        e_val_f = float(e_val)
        assert np.isclose(
            e_val_f, e_ref, atol=energy_atol, rtol=energy_rtol
        ), f"energy mismatch: got {e_val_f:.12g}, ref {e_ref:.12g}"
        e_errs.append(abs(e_val_f - e_ref) / len(atoms))
        if check_forces:
            np.testing.assert_allclose(
                f_val, f_ref, atol=force_atol, rtol=1e-7
            )
            f_sq.append((np.asarray(f_val, dtype=float) - f_ref).ravel() ** 2)
    e_mae = float(np.mean(e_errs))
    f_rmse = (
        float(np.sqrt(np.mean(np.concatenate(f_sq)))) if f_sq else float("nan")
    )
    return e_mae, f_rmse


def run_lammps_single_point(
    cmd: str,
    atoms: Atoms,
    script_body: str,
    *,
    specorder: Sequence[str],
    atom_style: str = "atomic",
    units: str = "metal",
    pbc: bool | None = None,
    charges: Sequence[float] | np.ndarray | None = None,
    extra_files: Mapping[str, str] | None = None,
    data_writer: Any = None,
    pre_read: str = "",
) -> tuple[float, np.ndarray, np.ndarray | None]:
    """Run a single-point (``run 0``) LAMMPS evaluation and parse results."""
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        if extra_files:
            for fname, content in extra_files.items():
                (root / fname).write_text(content, encoding="utf-8")
        data_path = root / "data.lmp"
        if data_writer is not None:
            data_writer(data_path, atoms)
        else:
            work = atoms.copy()
            if charges is not None:
                work.set_initial_charges(np.asarray(charges, dtype=float))
            write(
                data_path,
                work,
                format="lammps-data",
                atom_style=atom_style,
                specorder=list(specorder),
                masses=True,
                units=units,
            )
        use_pbc = bool(np.all(atoms.pbc)) if pbc is None else bool(pbc)
        bnd = "p p p" if use_pbc else "f f f"
        dump_cols = "id q fx fy fz" if atom_style == "charge" else "id fx fy fz"
        pre_block = f"{pre_read.strip()}\n" if pre_read.strip() else ""
        script = (
            f"units {units}\n"
            f"atom_style {atom_style}\n"
            f"boundary {bnd}\n"
            f"{pre_block}"
            f"read_data data.lmp\n"
            f"{script_body.strip()}\n"
            "thermo_style custom step pe\n"
            "thermo_modify format float %.15g\n"
            f"dump d all custom 1 dump.txt {dump_cols}\n"
            "dump_modify d format float %.15g sort id\n"
            "run 0\n"
        )
        in_path = root / "in.lmp"
        in_path.write_text(script, encoding="utf-8")
        proc = subprocess.run(
            [cmd, "-in", str(in_path)],
            cwd=tmp,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"LAMMPS failed:\nSTDOUT:\n{proc.stdout}\n"
                f"STDERR:\n{proc.stderr}"
            )
        lines = proc.stdout.splitlines()
        pe: float | None = None
        for idx, line in enumerate(lines):
            if "Step" in line and "PotEng" in line:
                pe = float(lines[idx + 1].split()[1])
                break
        if pe is None:
            raise RuntimeError(f"Could not parse PotEng:\n{proc.stdout}")
        dump_text = (root / "dump.txt").read_text(encoding="utf-8")
        dump_lines = dump_text.splitlines()
        hdr = next(
            i for i, ln in enumerate(dump_lines) if ln.startswith("ITEM: ATOMS")
        )
        rows = np.array(
            [
                [float(tok) for tok in dump_lines[hdr + 1 + i].split()]
                for i in range(len(atoms))
            ],
            dtype=float,
        )
        if atom_style == "charge":
            fl, ql = rows[:, 2:5], rows[:, 1]
        else:
            fl, ql = rows[:, 1:4], None
        if data_writer is None and atoms.cell.rank == 3:
            fl = np.asarray(Prism(atoms.cell).vector_to_ase(fl), dtype=float)
        return pe, fl, ql
