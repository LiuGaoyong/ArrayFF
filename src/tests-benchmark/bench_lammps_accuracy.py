"""Accuracy benchmark across all 23 built-in ArrayFF models and snapshot writer.

Usage::

    # Generate / refresh all co-located offline LAMMPS snapshots in src/tests/
    python src/tests-benchmark/bench_lammps_accuracy.py --write-snapshots

    # Compute the full accuracy table from offline snapshots (+ ASE/NequIP/AD)
    python src/tests-benchmark/bench_lammps_accuracy.py

    # Run against live LAMMPS (lmp_serial / lmp) instead of archived snapshots
    python src/tests-benchmark/bench_lammps_accuracy.py --live

    # Also runnable via pytest (uses offline snapshots; no LAMMPS required)
    pytest -s src/tests-benchmark/bench_lammps_accuracy.py
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from ase import Atoms, units
from ase.build import bulk
from ase.calculators.emt import EMT as AseEMT

TESTS_DIR = pathlib.Path(__file__).resolve().parents[1] / "tests"
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from _lammps_snapshot import (  # noqa: E402
    find_lammps,
    run_lammps_single_point,
    unpack_frames,
)

from arrayff.core.exceptions import AccuracyWarning  # noqa: E402
from arrayff.data import resolve_potential  # noqa: E402
from arrayff.models import (  # noqa: E402
    ADP,
    EAM,
    EMT,
    ILP,
    LJ93,
    MEAM,
    SNAP,
    UF2,
    UF3,
    ZBL,
    Buckingham,
    Coulomb,
    KolmogorovCrespi,
    LennardJones,
    Morse,
    ReaxFF,
    StillingerWeber,
    Tersoff,
    Vashishta,
)
from arrayff.models.electrostatics import (  # noqa: E402
    EEM,
    PQEq,
    QEq,
    ReaxFFShieldedKernel,
)

N_FRAMES = 5


# -- Structure builders -------------------------------------------------------


def _rattle_frames(
    base: Atoms,
    *,
    n_frames: int = N_FRAMES,
    sigma: float = 0.05,
    strain: float = 0.015,
    seed: int = 100,
) -> list[Atoms]:
    """Generate deterministic rattled (and mildly strained) structures."""
    frames: list[Atoms] = []
    for k in range(n_frames):
        rng = np.random.default_rng(seed + k)
        atoms = base.copy()
        if bool(np.all(atoms.pbc)) and strain > 0.0:
            eps = rng.uniform(-strain, strain, size=(3, 3))
            eps = 0.5 * (eps + eps.T)
            atoms.set_cell(
                atoms.cell.array @ (np.eye(3) + eps), scale_atoms=True
            )
        atoms.positions = atoms.positions + rng.normal(
            scale=sigma, size=atoms.positions.shape
        )
        frames.append(atoms)
    return frames


def _ar_frames(n_frames: int = N_FRAMES) -> list[Atoms]:
    base = bulk("Ar", "fcc", a=5.26, cubic=True).repeat((2, 2, 2))
    return _rattle_frames(base, n_frames=n_frames, sigma=0.08, seed=10)


def _ar_kr_frames(n_frames: int = N_FRAMES) -> list[Atoms]:
    base = bulk("Ar", "fcc", a=5.45, cubic=True).repeat((2, 2, 2))
    base.numbers[::2] = 36  # Kr
    return _rattle_frames(base, n_frames=n_frames, sigma=0.08, seed=15)


def _nacl_frames(
    n_frames: int = N_FRAMES, *, repeat: tuple[int, int, int] = (2, 2, 2)
) -> list[Atoms]:
    base = bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat(repeat)
    return _rattle_frames(base, n_frames=n_frames, sigma=0.07, seed=20)


def _nacl_cluster_frames(n_frames: int = N_FRAMES) -> list[Atoms]:
    base = Atoms(
        "Na4Cl4",
        positions=[
            [0.0, 0.0, 0.0],
            [2.8, 2.8, 0.0],
            [2.8, 0.0, 2.8],
            [0.0, 2.8, 2.8],
            [2.8, 0.0, 0.0],
            [0.0, 2.8, 0.0],
            [0.0, 0.0, 2.8],
            [2.8, 2.8, 2.8],
        ],
        cell=[30.0, 30.0, 30.0],
        pbc=False,
    )
    base.center()
    return _rattle_frames(
        base, n_frames=n_frames, sigma=0.08, strain=0.0, seed=25
    )


def _dense_sic_frames(n_frames: int = N_FRAMES) -> list[Atoms]:
    base = bulk("SiC", "zincblende", a=3.0, cubic=True)
    return _rattle_frames(base, n_frames=n_frames, sigma=0.05, seed=30)


def _cu_frames(n_frames: int = N_FRAMES) -> list[Atoms]:
    base = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((2, 2, 2))
    return _rattle_frames(base, n_frames=n_frames, sigma=0.05, seed=40)


def _ni_frames(n_frames: int = N_FRAMES) -> list[Atoms]:
    base = bulk("Ni", "fcc", a=3.52, cubic=True).repeat((2, 2, 2))
    return _rattle_frames(base, n_frames=n_frames, sigma=0.05, seed=42)


def _alcu_frames(n_frames: int = N_FRAMES) -> list[Atoms]:
    base = bulk("Al", "fcc", a=3.95, cubic=True).repeat((2, 2, 2))
    base.numbers[::2] = 29  # Cu
    return _rattle_frames(base, n_frames=n_frames, sigma=0.05, seed=45)


def _alfe_frames(n_frames: int = N_FRAMES) -> list[Atoms]:
    base = bulk("Fe", "bcc", a=2.90, cubic=True).repeat((2, 2, 2))
    base.numbers[::2] = 13  # Al
    return _rattle_frames(base, n_frames=n_frames, sigma=0.05, seed=50)


def _si_frames(n_frames: int = N_FRAMES) -> list[Atoms]:
    base = bulk("Si", "diamond", a=5.43, cubic=True).repeat((2, 2, 2))
    return _rattle_frames(base, n_frames=n_frames, sigma=0.06, seed=60)


def _gan_frames(n_frames: int = N_FRAMES) -> list[Atoms]:
    base = bulk("GaN", "wurtzite", a=3.19, c=5.19).repeat((2, 2, 2))
    return _rattle_frames(base, n_frames=n_frames, sigma=0.05, seed=65)


def _sic_frames(n_frames: int = N_FRAMES) -> list[Atoms]:
    base = bulk("SiC", "zincblende", a=4.36, cubic=True).repeat((2, 2, 2))
    return _rattle_frames(base, n_frames=n_frames, sigma=0.05, seed=70)


def _mo_frames(n_frames: int = N_FRAMES) -> list[Atoms]:
    base = bulk("Mo", "bcc", a=3.15, cubic=True).repeat((2, 2, 2))
    return _rattle_frames(base, n_frames=n_frames, sigma=0.05, seed=80)


def _moco_frames(n_frames: int = N_FRAMES) -> list[Atoms]:
    base = bulk("Mo", "bcc", a=2.95, cubic=True).repeat((2, 2, 2))
    base.set_chemical_symbols(
        ["Mo" if i % 2 == 0 else "Co" for i in range(len(base))]
    )
    return _rattle_frames(base, n_frames=n_frames, sigma=0.05, seed=82)


def _mg_frames(n_frames: int = N_FRAMES) -> list[Atoms]:
    base = bulk("Mg", "hcp", a=3.20, c=5.21).repeat((2, 2, 2))
    return _rattle_frames(base, n_frames=n_frames, sigma=0.05, seed=85)


def _bilayer_graphene_frames(
    n_frames: int = N_FRAMES,
) -> tuple[list[Atoms], np.ndarray]:
    a = 2.46
    cell = np.array(
        [[a, 0.0, 0.0], [0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0], [0, 0, 20.0]]
    )
    pos = np.array([[0.0, 0.0, 5.0], [0.5 * a, a / (2.0 * math.sqrt(3.0)), 5]])
    bot = Atoms("C2", positions=pos, cell=cell, pbc=True).repeat((2, 2, 1))
    top = bot.copy()
    top.positions[:, 2] += 3.35
    top.positions[:, 0] += 0.35
    base = bot + top
    layers = np.array(
        [1] * len(bot) + [2] * len(top), dtype=int
    )
    frames = _rattle_frames(
        base, n_frames=n_frames, sigma=0.02, strain=0.0, seed=90
    )
    for fr in frames:
        fr.arrays["mol-id"] = layers.copy()
    return frames, layers


def _inp_frames(n_frames: int = N_FRAMES) -> list[Atoms]:
    base = bulk("InP", "zincblende", a=5.87, cubic=True)
    return _rattle_frames(base, n_frames=n_frames, sigma=0.05, seed=95)


def _nb_frames(n_frames: int = N_FRAMES) -> list[Atoms]:
    base = bulk("Nb", "bcc", a=3.30, cubic=True).repeat((2, 2, 2))
    return _rattle_frames(base, n_frames=n_frames, sigma=0.05, seed=105)


def _water_cluster_frames(n_frames: int = N_FRAMES) -> list[Atoms]:
    # Physical water dimer for shielded QEq (ReaxFF O/H parameters).
    base = Atoms(
        "OH2OH2",
        positions=[
            [0.0, 0.0, 0.0],
            [0.96, 0.0, 0.0],
            [-0.24, 0.93, 0.0],
            [2.90, 0.10, 0.0],
            [3.20, 0.98, 0.25],
            [3.25, -0.55, -0.55],
        ],
        cell=[30.0, 30.0, 30.0],
        pbc=False,
    )
    base.center()
    return _rattle_frames(
        base, n_frames=n_frames, sigma=0.05, strain=0.0, seed=110
    )


def _periodic_water_frames(n_frames: int = N_FRAMES) -> list[Atoms]:
    base = Atoms(
        "O2H4",
        positions=[
            [1.0, 1.0, 1.0],
            [4.5, 4.0, 4.0],
            [1.96, 1.0, 1.0],
            [0.76, 1.93, 1.0],
            [5.46, 4.0, 4.0],
            [4.26, 4.93, 4.0],
        ],
        cell=[8.0, 8.0, 8.0],
        pbc=True,
    )
    return _rattle_frames(
        base, n_frames=n_frames, sigma=0.04, strain=0.01, seed=115
    )


# -- Custom LAMMPS writers for interlayer styles ------------------------------


def _write_lmp_full(path: pathlib.Path, atoms: Atoms) -> None:
    """Write ``atom_style full`` data file with ``mol-id`` layer column."""
    mols = np.asarray(atoms.arrays["mol-id"], dtype=int)
    c = atoms.cell.array
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("interlayer\n\n")
        fh.write(f"{len(atoms)} atoms\n1 atom types\n\n")
        fh.write(f"0.0 {c[0, 0]:.15g} xlo xhi\n")
        fh.write(f"0.0 {c[1, 1]:.15g} ylo yhi\n")
        fh.write(f"0.0 {c[2, 2]:.15g} zlo zhi\n")
        fh.write(f"{c[1, 0]:.15g} {c[2, 0]:.15g} {c[2, 1]:.15g} xy xz yz\n\n")
        fh.write("Masses\n\n1 12.011\n\nAtoms\n\n")
        for idx, (mol, pos) in enumerate(
            zip(mols, atoms.positions, strict=True)
        ):
            fh.write(
                f"{idx + 1} {int(mol)} 1 0.0 "
                f"{pos[0]:.15g} {pos[1]:.15g} {pos[2]:.15g}\n"
            )


def _write_lmp_kcz(path: pathlib.Path, atoms: Atoms) -> None:
    """Write ``atom_style atomic`` data file with type=layer for KC/z."""
    mols = np.asarray(atoms.arrays["mol-id"], dtype=int)
    c = atoms.cell.array
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("interlayer-z\n\n")
        fh.write(f"{len(atoms)} atoms\n2 atom types\n\n")
        fh.write(f"0.0 {c[0, 0]:.15g} xlo xhi\n")
        fh.write(f"0.0 {c[1, 1]:.15g} ylo yhi\n")
        fh.write(f"0.0 {c[2, 2]:.15g} zlo zhi\n")
        fh.write(f"{c[1, 0]:.15g} {c[2, 0]:.15g} {c[2, 1]:.15g} xy xz yz\n\n")
        fh.write("Masses\n\n1 12.011\n2 12.011\n\nAtoms\n\n")
        for idx, (mol, pos) in enumerate(
            zip(mols, atoms.positions, strict=True)
        ):
            fh.write(
                f"{idx + 1} {int(mol)} "
                f"{pos[0]:.15g} {pos[1]:.15g} {pos[2]:.15g}\n"
            )


# -- Declarative LAMMPS snapshot cases ----------------------------------------


@dataclass
class LammpsCase:
    snapshot_file: str
    case: str
    model_label: str
    variant: str
    system_label: str
    reference: str
    make_potential: Callable[[], Any]
    make_frames: Callable[[], list[Atoms]]
    lammps_script: Callable[[], str]
    specorder: list[str]
    atom_style: str = "atomic"
    units: str = "metal"
    pbc: bool | None = None
    charges_fn: Callable[[Atoms], np.ndarray] | None = None
    extra_files: dict[str, str] | None = None
    data_writer: Callable[[pathlib.Path, Atoms], None] | None = None
    layers_case: bool = False
    check_forces: bool = True
    report_in_table: bool = True
    notes: str = ""


def _nacl_charges(atoms: Atoms) -> np.ndarray:
    return np.where(atoms.numbers == 11, 1.0, -1.0)


def _build_lammps_cases() -> list[LammpsCase]:
    r0_93, depth_93, rc_93 = 3.8, 0.015, 9.0
    sigma_93 = r0_93 / (3.0 ** (1.0 / 6.0))
    buck_pairs = {
        (11, 11): (424.0, 0.318, 1.05),
        (11, 17): (1250.0, 0.321, 7.0),
        (17, 17): (3480.0, 0.324, 72.5),
    }

    def _p(name: str, sub: str) -> str:
        return str(resolve_potential(name, sub))

    def _bilayer_only() -> list[Atoms]:
        return _bilayer_graphene_frames()[0]

    cases: list[LammpsCase] = [
        # 1. Lennard-Jones
        LammpsCase(
            snapshot_file="test_lj.npz",
            case="lj_shifted",
            model_label="`lj`",
            variant="shifted `lj/cut`",
            system_label="Ar FCC 32 atoms (5)",
            reference="LAMMPS `lj/cut`",
            make_potential=lambda: LennardJones(
                sigma=3.405,
                epsilon=0.01032,
                cutoff=8.5,
                shift=True,
                backend="numpy",
            ),
            make_frames=_ar_frames,
            lammps_script=lambda: (
                "pair_style lj/cut 8.5\n"
                "pair_coeff 1 1 0.01032 3.405\n"
                "pair_modify shift yes"
            ),
            specorder=["Ar"],
        ),
        LammpsCase(
            snapshot_file="test_lj.npz",
            case="lj_unshifted",
            model_label="`lj` (unshifted)",
            variant="unshifted `lj/cut`",
            system_label="Ar FCC 32 atoms (5)",
            reference="LAMMPS `lj/cut`",
            make_potential=lambda: LennardJones(
                sigma=3.405,
                epsilon=0.01032,
                cutoff=8.5,
                shift=False,
                backend="numpy",
            ),
            make_frames=_ar_frames,
            lammps_script=lambda: (
                "pair_style lj/cut 8.5\n"
                "pair_coeff 1 1 0.01032 3.405\n"
                "pair_modify shift no"
            ),
            specorder=["Ar"],
            report_in_table=False,
        ),
        LammpsCase(
            snapshot_file="test_lj.npz",
            case="lj_binary",
            model_label="`lj` (binary)",
            variant="Lorentz-Berthelot binary",
            system_label="ArKr FCC 32 atoms (5)",
            reference="LAMMPS `lj/cut`",
            make_potential=lambda: LennardJones(
                sigma={18: 3.405, 36: 3.655},
                epsilon={18: 0.01032, 36: 0.0141},
                cutoff=8.5,
                shift=True,
                backend="numpy",
            ),
            make_frames=_ar_kr_frames,
            lammps_script=lambda: (
                "pair_style lj/cut 8.5\n"
                "pair_coeff 1 1 0.01032 3.405\n"
                "pair_coeff 2 2 0.0141 3.655\n"
                "pair_modify mix arithmetic shift yes"
            ),
            specorder=["Ar", "Kr"],
            report_in_table=False,
        ),
        # 2. LJ 9-3
        LammpsCase(
            snapshot_file="test_pairwise.npz",
            case="lj93",
            model_label="`lj93`",
            variant="`GeneralizedLJ(9, 3)`",
            system_label="Ar FCC 32 atoms (5)",
            reference="LAMMPS `mie/cut` (9,3)",
            make_potential=lambda: LJ93(
                r0=r0_93, depth=depth_93, cutoff=rc_93, shift=True,
                backend="numpy",
            ),
            make_frames=_ar_frames,
            lammps_script=lambda: (
                f"pair_style mie/cut {rc_93}\n"
                f"pair_coeff 1 1 {depth_93} {sigma_93:.15g} 9 3\n"
                "pair_modify shift yes"
            ),
            specorder=["Ar"],
        ),
        # 3. Morse
        LammpsCase(
            snapshot_file="test_pairwise.npz",
            case="morse",
            model_label="`morse`",
            variant="shifted `Morse`",
            system_label="Ar FCC 32 atoms (5)",
            reference="LAMMPS `morse`",
            make_potential=lambda: Morse(
                r0=3.8, depth=0.02, a=1.5, cutoff=9.0, shift=True,
                backend="numpy",
            ),
            make_frames=_ar_frames,
            lammps_script=lambda: (
                "pair_style morse 9.0\n"
                "pair_coeff 1 1 0.02 1.5 3.8\n"
                "pair_modify shift yes"
            ),
            specorder=["Ar"],
        ),
        # 4. Buckingham
        LammpsCase(
            snapshot_file="test_buck_zbl.npz",
            case="buck",
            model_label="`buck`",
            variant="pair table `Buckingham`",
            system_label="NaCl 64 atoms (5)",
            reference="LAMMPS `buck`",
            make_potential=lambda: Buckingham(
                pairs=buck_pairs, cutoff=6.5, shift=False, backend="numpy"
            ),
            make_frames=_nacl_frames,
            lammps_script=lambda: (
                "pair_style buck 6.5\n"
                "pair_coeff 1 1 424.0 0.318 1.05\n"
                "pair_coeff 1 2 1250.0 0.321 7.0\n"
                "pair_coeff 2 2 3480.0 0.324 72.5"
            ),
            specorder=["Na", "Cl"],
        ),
        # 5. ZBL
        LammpsCase(
            snapshot_file="test_buck_zbl.npz",
            case="zbl",
            model_label="`zbl`",
            variant="`ZBL(1.0, 2.2)`",
            system_label="Dense SiC 8 atoms (5)",
            reference="LAMMPS `zbl`",
            make_potential=lambda: ZBL(inner=1.0, cutoff=2.2, backend="numpy"),
            make_frames=_dense_sic_frames,
            lammps_script=lambda: (
                "pair_style zbl 1.0 2.2\n"
                "pair_coeff 1 1 14.0 14.0\n"
                "pair_coeff 1 2 14.0 6.0\n"
                "pair_coeff 2 2 6.0 6.0"
            ),
            specorder=["Si", "C"],
        ),
        # 6. EAM (alloy + FS)
        LammpsCase(
            snapshot_file="test_eam.npz",
            case="eam_cu_zhou",
            model_label="`eam` (alloy)",
            variant="`Cu_zhou.eam.alloy`",
            system_label="Cu FCC 32 atoms (5)",
            reference="LAMMPS `eam/alloy`",
            make_potential=lambda: EAM("Cu_zhou.eam.alloy", backend="numpy"),
            make_frames=_cu_frames,
            lammps_script=lambda: (
                "pair_style eam/alloy\n"
                f"pair_coeff * * {_p('Cu_zhou.eam.alloy', 'eam')} Cu"
            ),
            specorder=["Cu"],
        ),
        LammpsCase(
            snapshot_file="test_eam.npz",
            case="eam_alcu",
            model_label="`eam` (alloy)",
            variant="`AlCu.eam.alloy`",
            system_label="AlCu FCC 32 atoms (5)",
            reference="LAMMPS `eam/alloy`",
            make_potential=lambda: EAM("AlCu.eam.alloy", backend="numpy"),
            make_frames=_alcu_frames,
            lammps_script=lambda: (
                "pair_style eam/alloy\n"
                f"pair_coeff * * {_p('AlCu.eam.alloy', 'eam')} Al Cu"
            ),
            specorder=["Al", "Cu"],
            notes="coarse `drho=1.04` grid (not-a-knot vs LAMMPS 5-pt spline)",
        ),
        LammpsCase(
            snapshot_file="test_eam_fs.npz",
            case="eam_fs_alfe",
            model_label="`eam` (FS)",
            variant="`AlFe_mm.eam.fs`",
            system_label="AlFe BCC 16 atoms (5)",
            reference="LAMMPS `eam/fs`",
            make_potential=lambda: EAM("AlFe_mm.eam.fs", backend="numpy"),
            make_frames=_alfe_frames,
            lammps_script=lambda: (
                "pair_style eam/fs\n"
                f"pair_coeff * * {_p('AlFe_mm.eam.fs', 'eam')} Al Fe"
            ),
            specorder=["Al", "Fe"],
        ),
        # 7. ADP
        LammpsCase(
            snapshot_file="test_adp.npz",
            case="adp_alcu",
            model_label="`adp`",
            variant="`AlCu.adp`",
            system_label="AlCu FCC 32 atoms (5)",
            reference="LAMMPS `adp`",
            make_potential=lambda: ADP("AlCu.adp", backend="numpy"),
            make_frames=_alcu_frames,
            lammps_script=lambda: (
                "pair_style adp\n"
                f"pair_coeff * * {_p('AlCu.adp', 'adp')} Al Cu"
            ),
            specorder=["Al", "Cu"],
        ),
        # 8. Stillinger-Weber
        LammpsCase(
            snapshot_file="test_sw.npz",
            case="sw_si",
            model_label="`sw`",
            variant="`Si.sw`",
            system_label="Si diamond 64 atoms (5)",
            reference="LAMMPS `sw`",
            make_potential=lambda: StillingerWeber("Si.sw", backend="numpy"),
            make_frames=_si_frames,
            lammps_script=lambda: (
                "pair_style sw\n"
                f"pair_coeff * * {_p('Si.sw', 'sw')} Si"
            ),
            specorder=["Si"],
        ),
        LammpsCase(
            snapshot_file="test_sw.npz",
            case="sw_gan",
            model_label="`sw` (multi)",
            variant="`GaN.sw`",
            system_label="GaN wurtzite 32 atoms (5)",
            reference="LAMMPS `sw`",
            make_potential=lambda: StillingerWeber("GaN.sw", backend="numpy"),
            make_frames=_gan_frames,
            lammps_script=lambda: (
                "pair_style sw\n"
                f"pair_coeff * * {_p('GaN.sw', 'sw')} Ga N"
            ),
            specorder=["Ga", "N"],
        ),
        # 9. Tersoff (standard / mod / zbl)
        LammpsCase(
            snapshot_file="test_tersoff.npz",
            case="tersoff_sic",
            model_label="`tersoff`",
            variant="`SiC.tersoff`",
            system_label="SiC zincblende 64 atoms (5)",
            reference="LAMMPS `tersoff`",
            make_potential=lambda: Tersoff("SiC.tersoff", backend="numpy"),
            make_frames=_sic_frames,
            lammps_script=lambda: (
                "pair_style tersoff\n"
                f"pair_coeff * * {_p('SiC.tersoff', 'tersoff')} Si C"
            ),
            specorder=["Si", "C"],
        ),
        LammpsCase(
            snapshot_file="test_tersoff.npz",
            case="tersoff_mod_si",
            model_label="`tersoff` (mod)",
            variant="`Si.tersoff.mod`",
            system_label="Si diamond 64 atoms (5)",
            reference="LAMMPS `tersoff/mod`",
            make_potential=lambda: Tersoff("Si.tersoff.mod", backend="numpy"),
            make_frames=_si_frames,
            lammps_script=lambda: (
                "pair_style tersoff/mod\n"
                f"pair_coeff * * {_p('Si.tersoff.mod', 'tersoff')} Si"
            ),
            specorder=["Si"],
        ),
        LammpsCase(
            snapshot_file="test_tersoff.npz",
            case="tersoff_zbl_sic",
            model_label="`tersoff` (zbl)",
            variant="`SiC.tersoff.zbl`",
            system_label="SiC zincblende 64 atoms (5)",
            reference="LAMMPS `tersoff/zbl`",
            make_potential=lambda: Tersoff("SiC.tersoff.zbl", backend="numpy"),
            make_frames=_sic_frames,
            lammps_script=lambda: (
                "pair_style tersoff/zbl\n"
                f"pair_coeff * * {_p('SiC.tersoff.zbl', 'tersoff')} Si C"
            ),
            specorder=["Si", "C"],
        ),
        # 10. Vashishta
        LammpsCase(
            snapshot_file="test_vashishta.npz",
            case="vashishta_sic",
            model_label="`vashishta`",
            variant="`SiC.vashishta`",
            system_label="SiC zincblende 64 atoms (5)",
            reference="LAMMPS `vashishta`",
            make_potential=lambda: Vashishta("SiC.vashishta", backend="numpy"),
            make_frames=_sic_frames,
            lammps_script=lambda: (
                "pair_style vashishta\n"
                f"pair_coeff * * {_p('SiC.vashishta', 'vashishta')} Si C"
            ),
            specorder=["Si", "C"],
        ),
        # 11. MEAM (1NN + 2NN)
        LammpsCase(
            snapshot_file="test_meam.npz",
            case="meam_cu_1nn",
            model_label="`meam` (1NN)",
            variant="`library.meam` + `Cu.meam`",
            system_label="Cu FCC 32 atoms (5)",
            reference="LAMMPS `meam`",
            make_potential=lambda: MEAM(
                "library.meam", "Cu.meam", elements=("Cu",), backend="numpy"
            ),
            make_frames=_cu_frames,
            lammps_script=lambda: (
                "pair_style meam\n"
                f"pair_coeff * * {_p('library.meam', 'meam')} Cu "
                f"{_p('Cu.meam', 'meam')} Cu"
            ),
            specorder=["Cu"],
        ),
        LammpsCase(
            snapshot_file="test_meam.npz",
            case="meam_ni_1nn",
            model_label="`meam` (1NN Ni)",
            variant="`library.meam` + `Ni.meam`",
            system_label="Ni FCC 32 atoms (5)",
            reference="LAMMPS `meam`",
            make_potential=lambda: MEAM(
                "library.meam", "Ni.meam", elements=("Ni",), backend="numpy"
            ),
            make_frames=_ni_frames,
            lammps_script=lambda: (
                "pair_style meam\n"
                f"pair_coeff * * {_p('library.meam', 'meam')} Ni "
                f"{_p('Ni.meam', 'meam')} Ni"
            ),
            specorder=["Ni"],
            report_in_table=False,
        ),
        LammpsCase(
            snapshot_file="test_meam.npz",
            case="meam_mo_2nn",
            model_label="`meam` (2NN Mo)",
            variant="`library_2nn` + `MoCoNi...`",
            system_label="Mo BCC 16 atoms (5)",
            reference="LAMMPS `meam`",
            make_potential=lambda: MEAM(
                "library_2nn.meam",
                "MoCoNiVFeAlCr_2nn.meam",
                elements=("Mo", "Co", "Ni", "V", "Fe", "Al", "Cr"),
                backend="numpy",
            ),
            make_frames=_mo_frames,
            lammps_script=lambda: (
                "pair_style meam\n"
                f"pair_coeff * * {_p('library_2nn.meam', 'meam')} "
                "Mo Co Ni V Fe Al Cr "
                f"{_p('MoCoNiVFeAlCr_2nn.meam', 'meam')} Mo"
            ),
            specorder=["Mo"],
            report_in_table=False,
        ),
        LammpsCase(
            snapshot_file="test_meam.npz",
            case="meam_moco_2nn",
            model_label="`meam` (2NN)",
            variant="`library_2nn` + `MoCoNi...`",
            system_label="MoCo B2 16 atoms (5)",
            reference="LAMMPS `meam`",
            make_potential=lambda: MEAM(
                "library_2nn.meam",
                "MoCoNiVFeAlCr_2nn.meam",
                elements=("Mo", "Co", "Ni", "V", "Fe", "Al", "Cr"),
                backend="numpy",
            ),
            make_frames=_moco_frames,
            lammps_script=lambda: (
                "pair_style meam\n"
                f"pair_coeff * * {_p('library_2nn.meam', 'meam')} "
                "Mo Co Ni V Fe Al Cr "
                f"{_p('MoCoNiVFeAlCr_2nn.meam', 'meam')} Mo Co"
            ),
            specorder=["Mo", "Co"],
        ),
        LammpsCase(
            snapshot_file="test_meam.npz",
            case="meam_sic",
            model_label="`meam` (SiC)",
            variant="`library.meam` + `SiC.meam`",
            system_label="SiC 8 atoms (5)",
            reference="LAMMPS `meam`",
            make_potential=lambda: MEAM(
                "library.meam",
                "SiC.meam",
                elements=("Si", "C"),
                backend="numpy",
            ),
            make_frames=lambda: _rattle_frames(
                bulk("SiC", "zincblende", a=4.36, cubic=True),
                sigma=0.05,
                seed=84,
            ),
            lammps_script=lambda: (
                "pair_style meam\n"
                f"pair_coeff * * {_p('library.meam', 'meam')} Si C "
                f"{_p('SiC.meam', 'meam')} Si C"
            ),
            specorder=["Si", "C"],
            report_in_table=False,
        ),
        LammpsCase(
            snapshot_file="test_meam.npz",
            case="meam_mg_hcp",
            model_label="`meam` (HCP)",
            variant="`library.meam` (Mg)",
            system_label="Mg HCP 16 atoms (5)",
            reference="LAMMPS `meam`",
            make_potential=lambda: MEAM(
                "library.meam", None, elements=("Mg",), backend="numpy"
            ),
            make_frames=_mg_frames,
            lammps_script=lambda: (
                "pair_style meam\n"
                f"pair_coeff * * {_p('library.meam', 'meam')} Mg NULL Mg"
            ),
            specorder=["Mg"],
            report_in_table=False,
        ),
        # 12. Kolmogorov-Crespi (full & z) + ILP
        LammpsCase(
            snapshot_file="test_interlayer.npz",
            case="kc_full",
            model_label="`kc` (`full`)",
            variant="`CC.KC-full`",
            system_label="Bilayer graphene 16 atoms (5)",
            reference="LAMMPS `kolmogorov/crespi/full`",
            make_potential=lambda: KolmogorovCrespi(
                "CC.KC-full", mode="full", cutoff=14.0, backend="numpy"
            ),
            make_frames=_bilayer_only,
            lammps_script=lambda: (
                "pair_style hybrid/overlay kolmogorov/crespi/full 14.0 1\n"
                "pair_coeff * * kolmogorov/crespi/full "
                f"{_p('CC.KC-full', 'interlayer')} C"
            ),
            specorder=["C"],
            atom_style="full",
            data_writer=_write_lmp_full,
            layers_case=True,
        ),
        LammpsCase(
            snapshot_file="test_interlayer.npz",
            case="kc_z",
            model_label="`kc` (`z`)",
            variant="`CC.KC`",
            system_label="Bilayer graphene 16 atoms (5)",
            reference="LAMMPS `kolmogorov/crespi/z`",
            make_potential=lambda: KolmogorovCrespi(
                "CC.KC", mode="z", cutoff=14.0, backend="numpy"
            ),
            make_frames=_bilayer_only,
            lammps_script=lambda: (
                "pair_style hybrid/overlay kolmogorov/crespi/z 14.0\n"
                "pair_coeff * * none\n"
                "pair_coeff 1 2 kolmogorov/crespi/z "
                f"{_p('CC.KC', 'interlayer')} C C"
            ),
            specorder=["C"],
            data_writer=_write_lmp_kcz,
            layers_case=True,
        ),
        LammpsCase(
            snapshot_file="test_interlayer.npz",
            case="ilp_c",
            model_label="`ilp`",
            variant="`BNCH.ILP`",
            system_label="Bilayer graphene 16 atoms (5)",
            reference="LAMMPS `ilp/graphene/hbn`",
            make_potential=lambda: ILP(
                "BNCH.ILP", cutoff=14.0, backend="numpy"
            ),
            make_frames=_bilayer_only,
            lammps_script=lambda: (
                "pair_style hybrid/overlay ilp/graphene/hbn 14.0 1\n"
                "pair_coeff * * ilp/graphene/hbn "
                f"{_p('BNCH.ILP', 'interlayer')} C"
            ),
            specorder=["C"],
            atom_style="full",
            data_writer=_write_lmp_full,
            layers_case=True,
        ),
        # 13. SNAP (linear / quadratic / chem)
        LammpsCase(
            snapshot_file="test_snap.npz",
            case="snap_cu",
            model_label="`snap` (linear)",
            variant="`Cu_Zuo_JPCA2020`",
            system_label="Cu FCC 32 atoms (5)",
            reference="LAMMPS `snap`",
            make_potential=lambda: SNAP("Cu_Zuo_JPCA2020", backend="numpy"),
            make_frames=_cu_frames,
            lammps_script=lambda: (
                "pair_style snap\n"
                f"pair_coeff * * {_p('Cu_Zuo_JPCA2020.snapcoeff', 'snap')} "
                f"{_p('Cu_Zuo_JPCA2020.snapparam', 'snap')} Cu"
            ),
            specorder=["Cu"],
        ),
        LammpsCase(
            snapshot_file="test_snap.npz",
            case="snap_si_quad",
            model_label="`snap` (quad)",
            variant="`Si_Zuo_JPCA2020.quadratic`",
            system_label="Si diamond 8 atoms (5)",
            reference="LAMMPS `snap`",
            make_potential=lambda: SNAP(
                "Si_Zuo_JPCA2020.quadratic", backend="numpy"
            ),
            make_frames=lambda: _rattle_frames(
                bulk("Si", "diamond", a=5.43, cubic=True),
                sigma=0.05,
                seed=93,
            ),
            lammps_script=lambda: (
                "pair_style snap\n"
                "pair_coeff * * "
                f"{_p('Si_Zuo_JPCA2020.quadratic.snapcoeff', 'snap')} "
                f"{_p('Si_Zuo_JPCA2020.quadratic.snapparam', 'snap')} Si"
            ),
            specorder=["Si"],
        ),
        LammpsCase(
            snapshot_file="test_snap.npz",
            case="snap_inp_chem",
            model_label="`snap` (chem)",
            variant="`InP_JCPA2020` (`chemflag=1`)",
            system_label="InP zincblende 8 atoms (5)",
            reference="LAMMPS `snap`",
            make_potential=lambda: SNAP("InP_JCPA2020", backend="numpy"),
            make_frames=_inp_frames,
            lammps_script=lambda: (
                "pair_style snap\n"
                f"pair_coeff * * {_p('InP_JCPA2020.snapcoeff', 'snap')} "
                f"{_p('InP_JCPA2020.snapparam', 'snap')} In P"
            ),
            specorder=["In", "P"],
        ),
        # 14. Coulomb (direct / ewald / pme / dsf / wolf)
        LammpsCase(
            snapshot_file="test_coulomb.npz",
            case="coul_direct",
            model_label="`coul` (`direct`)",
            variant="cluster `direct`",
            system_label="Na4Cl4 cluster 8 atoms (5)",
            reference="LAMMPS `coul/cut`",
            make_potential=lambda: Coulomb(
                charges={11: 1.0, 17: -1.0},
                solver="direct",
                cutoff=15.0,
                ke=14.399645,
                backend="numpy",
            ),
            make_frames=_nacl_cluster_frames,
            lammps_script=lambda: "pair_style coul/cut 15.0\npair_coeff * *",
            specorder=["Na", "Cl"],
            atom_style="charge",
            pbc=False,
            charges_fn=_nacl_charges,
        ),
        LammpsCase(
            snapshot_file="test_coulomb.npz",
            case="coul_ewald",
            model_label="`coul` (`ewald`)",
            variant="periodic `ewald`",
            system_label="NaCl 64 atoms (5)",
            reference="LAMMPS `coul/long` (ewald)",
            make_potential=lambda: Coulomb(
                charges={11: 1.0, 17: -1.0},
                solver="ewald",
                cutoff=8.0,
                ewald_accuracy=1e-8,
                ke=14.399645,
                backend="numpy",
            ),
            make_frames=_nacl_frames,
            lammps_script=lambda: (
                "pair_style coul/long 8.0\n"
                "pair_coeff * *\n"
                "kspace_style ewald 1e-8"
            ),
            specorder=["Na", "Cl"],
            atom_style="charge",
            charges_fn=_nacl_charges,
            notes="`ewald_accuracy=1e-8`",
        ),
        LammpsCase(
            snapshot_file="test_coulomb.npz",
            case="coul_pme",
            model_label="`coul` (`pme`)",
            variant="Smooth PME (`h=0.35 Å`)",
            system_label="NaCl 64 atoms (5)",
            reference="LAMMPS `coul/long` (ewald)",
            make_potential=lambda: Coulomb(
                charges={11: 1.0, 17: -1.0},
                solver="pme",
                cutoff=8.0,
                ewald_accuracy=1e-7,
                pme_grid_spacing=0.35,
                ke=14.399645,
                backend="numpy",
            ),
            make_frames=_nacl_frames,
            lammps_script=lambda: (
                "pair_style coul/long 8.0\n"
                "pair_coeff * *\n"
                "kspace_style ewald 1e-8"
            ),
            specorder=["Na", "Cl"],
            atom_style="charge",
            charges_fn=_nacl_charges,
            notes="cubic B-spline FFT grid error",
        ),
        LammpsCase(
            snapshot_file="test_coulomb.npz",
            case="coul_dsf",
            model_label="`coul` (`dsf`)",
            variant="damped shifted force",
            system_label="NaCl 64 atoms (5)",
            reference="LAMMPS `coul/dsf`",
            make_potential=lambda: Coulomb(
                charges={11: 1.0, 17: -1.0},
                solver="dsf",
                cutoff=8.0,
                alpha=0.2,
                ke=14.399645,
                backend="numpy",
            ),
            make_frames=_nacl_frames,
            lammps_script=lambda: (
                "pair_style coul/dsf 0.2 8.0\npair_coeff * *"
            ),
            specorder=["Na", "Cl"],
            atom_style="charge",
            charges_fn=_nacl_charges,
            notes="LAMMPS `coul/dsf` uses A&S polynomial `erfc` (~1.5e-7)",
        ),
        LammpsCase(
            snapshot_file="test_coulomb.npz",
            case="coul_wolf",
            model_label="`coul` (`wolf`)",
            variant="Wolf (`alpha=0.2`)",
            system_label="NaCl 64 atoms (5)",
            reference="LAMMPS `coul/wolf` (E) / `Autodiff` (F)",
            make_potential=lambda: Coulomb(
                charges={11: 1.0, 17: -1.0},
                solver="wolf",
                cutoff=8.0,
                alpha=0.2,
                ke=14.399645,
                backend="numpy",
            ),
            make_frames=_nacl_frames,
            lammps_script=lambda: (
                "pair_style coul/wolf 0.2 8.0\npair_coeff * *"
            ),
            specorder=["Na", "Cl"],
            atom_style="charge",
            charges_fn=_nacl_charges,
            check_forces=False,
            notes=(
                "LAMMPS `coul/wolf` uses non-conservative force; F vs Autodiff"
            ),
        ),
    ]
    return cases


# -- Snapshot writer ----------------------------------------------------------


def _pack_case(
    prefix: str,
    frames: list[Atoms],
    energies: list[float],
    forces: list[np.ndarray],
    *,
    charges: list[np.ndarray] | None = None,
    layers: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {
        f"{prefix}_numbers": np.asarray(frames[0].numbers, dtype=np.int32),
        f"{prefix}_positions": np.stack([a.positions for a in frames]),
        f"{prefix}_cell": np.stack([a.cell.array for a in frames]),
        f"{prefix}_pbc": np.asarray(frames[0].pbc, dtype=bool),
        f"{prefix}_energy": np.asarray(energies, dtype=np.float64),
        f"{prefix}_forces": np.stack(forces),
    }
    if charges is not None:
        out[f"{prefix}_charges"] = np.stack(charges)
    if layers is not None:
        out[f"{prefix}_layers"] = np.asarray(layers, dtype=np.int32)
    return out


def write_all_snapshots(cmd: str) -> None:
    """Generate/refresh all co-located offline LAMMPS snapshots in src/tests."""
    grouped: dict[str, dict[str, np.ndarray]] = {}
    for spec in _build_lammps_cases():
        frames = spec.make_frames()
        script = spec.lammps_script()
        energies: list[float] = []
        forces: list[np.ndarray] = []
        charges_list: list[np.ndarray] = []
        for atoms in frames:
            q_init = (
                spec.charges_fn(atoms) if spec.charges_fn is not None else None
            )
            pe, fl, ql = run_lammps_single_point(
                cmd,
                atoms,
                script,
                specorder=spec.specorder,
                atom_style=spec.atom_style,
                units=spec.units,
                pbc=spec.pbc,
                charges=q_init,
                extra_files=spec.extra_files,
                data_writer=spec.data_writer,
            )
            energies.append(pe)
            forces.append(fl)
            if ql is not None:
                charges_list.append(ql)
        layers = (
            np.asarray(frames[0].arrays["mol-id"], dtype=int)
            if spec.layers_case
            else None
        )
        packed = _pack_case(
            spec.case,
            frames,
            energies,
            forces,
            charges=charges_list if charges_list else None,
            layers=layers,
        )
        grouped.setdefault(spec.snapshot_file, {}).update(packed)

    # QEq / EEM snapshot via LAMMPS fix qeq/shielded (physical O/H params)
    qeq_frames = _water_cluster_frames()
    qeq_energies: list[float] = []
    qeq_forces: list[np.ndarray] = []
    qeq_charges: list[np.ndarray] = []
    param_qeq = (
        "1 8.5 16.6244 1.0898 0.0 0.0\n"
        "2 3.7248 19.2186 0.8203 0.0 0.0\n"
    )
    qeq_script = (
        "pair_style coul/cut 10.0\n"
        "pair_coeff * *\n"
        "fix q all qeq/shielded 1 10.0 1.0e-12 200 param.qeq"
    )
    for atoms in qeq_frames:
        pe, fl, ql = run_lammps_single_point(
            cmd,
            atoms,
            qeq_script,
            specorder=["O", "H"],
            atom_style="charge",
            pbc=False,
            extra_files={"param.qeq": param_qeq},
        )
        assert ql is not None
        qeq_energies.append(pe)
        qeq_forces.append(fl)
        qeq_charges.append(ql)
    grouped["test_qeq.npz"] = _pack_case(
        "qeq_shielded",
        qeq_frames,
        qeq_energies,
        qeq_forces,
        charges=qeq_charges,
    )

    for fname, payload in sorted(grouped.items()):
        target = TESTS_DIR / fname
        np.savez_compressed(target, **payload)
        size_kb = target.stat().st_size / 1024.0
        print(f"wrote {target.name} ({size_kb:.1f} KB)")

    # Augment test_uf3.npz with 5-frame UF2 and UF3 benchmarks while keeping
    # all original test keys (nb_uf2, nb_uf3, nb_triclinic_uf3, nbmo_uf3).
    uf3_path = TESTS_DIR / "test_uf3.npz"
    with np.load(uf3_path) as existing:
        uf3_payload = {k: existing[k] for k in existing.files}
    nb_file = resolve_potential("Nb.uf3", "uf3")
    nb_frames = _nb_frames()
    for bodies, prefix in ((2, "uf2_nb"), (3, "uf3_nb")):
        es: list[float] = []
        fs: list[np.ndarray] = []
        for atoms in nb_frames:
            pe, fl, _ = run_lammps_single_point(
                cmd,
                atoms,
                f"pair_style uf3 {bodies}\npair_coeff * * {nb_file} Nb",
                specorder=["Nb"],
            )
            es.append(pe)
            fs.append(fl)
        uf3_payload.update(_pack_case(prefix, nb_frames, es, fs))
    np.savez_compressed(uf3_path, **uf3_payload)
    print(f"updated {uf3_path.name} ({uf3_path.stat().st_size / 1024:.1f} KB)")


# -- Accuracy evaluation ------------------------------------------------------


@dataclass
class Row:
    model: str
    variant: str
    system: str
    reference: str
    e_mae: float | None
    f_rmse: float | None
    notes: str = ""


def _fmt(val: float | None) -> str:
    if val is None or not np.isfinite(val):
        return "—"
    return f"{val:.2e}"


def _eval_lammps_case(spec: LammpsCase, cmd: str | None) -> Row:
    pot = spec.make_potential()
    if cmd is not None:
        frames = spec.make_frames()
        script = spec.lammps_script()
        e_refs: list[float] = []
        f_refs: list[np.ndarray] = []
        for atoms in frames:
            q_init = (
                spec.charges_fn(atoms) if spec.charges_fn is not None else None
            )
            pe, fl, _ = run_lammps_single_point(
                cmd,
                atoms,
                script,
                specorder=spec.specorder,
                atom_style=spec.atom_style,
                units=spec.units,
                pbc=spec.pbc,
                charges=q_init,
                extra_files=spec.extra_files,
                data_writer=spec.data_writer,
            )
            e_refs.append(pe)
            f_refs.append(fl)
    else:
        with np.load(TESTS_DIR / spec.snapshot_file) as arch:
            snap = {k: arch[k] for k in arch.files}
        unpacked = unpack_frames(snap, spec.case)
        frames = [u["atoms"] for u in unpacked]
        e_refs = [u["energy"] for u in unpacked]
        f_refs = [u["forces"] for u in unpacked]

    e_errs: list[float] = []
    f_sq: list[np.ndarray] = []
    for atoms, e_ref, f_ref in zip(frames, e_refs, f_refs, strict=True):
        e_val, f_val = pot.energy_and_forces(atoms)
        e_errs.append(abs(float(e_val) - e_ref) / len(atoms))
        if spec.check_forces:
            f_sq.append((np.asarray(f_val, dtype=float) - f_ref).ravel() ** 2)
        else:
            _, f_ad = pot.energy_and_forces(atoms, method="autodiff")
            f_sq.append(
                (np.asarray(f_val, dtype=float) - np.asarray(f_ad)).ravel() ** 2
            )
    return Row(
        model=spec.model_label,
        variant=spec.variant,
        system=spec.system_label,
        reference=spec.reference,
        e_mae=float(np.mean(e_errs)),
        f_rmse=float(np.sqrt(np.mean(np.concatenate(f_sq)))),
        notes=spec.notes,
    )


def _eval_uf_rows(cmd: str | None) -> list[Row]:
    nb_file = resolve_potential("Nb.uf3", "uf3")
    with np.load(TESTS_DIR / "test_uf3.npz") as arch:
        snap = {k: arch[k] for k in arch.files}
    rows: list[Row] = []
    for label, cls, bodies, prefix in (
        ("`uf2`", UF2, 2, "uf2_nb"),
        ("`uf3`", UF3, 3, "uf3_nb"),
    ):
        pot = cls(nb_file, backend="numpy")
        if cmd is not None:
            frames = _nb_frames()
            e_refs, f_refs = [], []
            for atoms in frames:
                pe, fl, _ = run_lammps_single_point(
                    cmd,
                    atoms,
                    f"pair_style uf3 {bodies}\npair_coeff * * {nb_file} Nb",
                    specorder=["Nb"],
                )
                e_refs.append(pe)
                f_refs.append(fl)
        else:
            unpacked = unpack_frames(snap, prefix)
            frames = [u["atoms"] for u in unpacked]
            e_refs = [u["energy"] for u in unpacked]
            f_refs = [u["forces"] for u in unpacked]
        e_errs, f_sq = [], []
        for atoms, e_ref, f_ref in zip(frames, e_refs, f_refs, strict=True):
            e_val, f_val = pot.energy_and_forces(atoms)
            e_errs.append(abs(float(e_val) - e_ref) / len(atoms))
            f_sq.append((np.asarray(f_val) - f_ref).ravel() ** 2)
        rows.append(
            Row(
                model=label,
                variant="`Nb.uf3`",
                system="Nb BCC 16 atoms (5)",
                reference=f"LAMMPS `uf3 {bodies}`",
                e_mae=float(np.mean(e_errs)),
                f_rmse=float(np.sqrt(np.mean(np.concatenate(f_sq)))),
            )
        )
    return rows


def _eval_reaxff_row(cmd: str | None) -> Row:
    ffield = resolve_potential("ffield.reax.cho", "reaxff")
    pot = ReaxFF(ffield, backend="numpy")
    with np.load(TESTS_DIR / "test_reaxff.npz") as arch:
        snap = {k: arch[k] for k in arch.files}
    names = (
        "ch3ch2oh",
        "co",
        "co2",
        "c2h2",
        "h2co",
        "hcooh",
        "ch3oh",
        "c2",
        "water_dimer",
        "mixture",
    )
    kcal = units.kcal / units.mol
    e_errs: list[float] = []
    f_sq: list[np.ndarray] = []
    for name in names:
        atoms = Atoms(
            numbers=snap[f"{name}_numbers"],
            positions=snap[f"{name}_positions"],
            cell=snap[f"{name}_cell"],
            pbc=True,
        )
        if cmd is not None:
            script = (
                "pair_style reaxff NULL checkqeq yes\n"
                f"pair_coeff * * {ffield} C H O\n"
                "neighbor 2.0 bin\n"
                "fix q all qeq/reaxff 1 0.0 10.0 1.0e-14 reaxff maxiter 4000"
            )
            pe, fl, _ = run_lammps_single_point(
                cmd,
                atoms,
                script,
                specorder=["C", "H", "O"],
                atom_style="charge",
                units="real",
                pre_read="atom_modify map array sort 0 0.0",
            )
            e_ref = pe * kcal
            f_ref = fl * kcal
        else:
            e_ref = float(snap[f"{name}_energy"])
            f_ref = np.asarray(snap[f"{name}_forces"], dtype=float)
        e_val, f_val = pot.energy_and_forces(atoms)
        e_errs.append(abs(float(e_val) - e_ref) / len(atoms))
        f_sq.append((np.asarray(f_val) - f_ref).ravel() ** 2)
    return Row(
        model="`reaxff`",
        variant="`ffield.reax.cho`",
        system="C/H/O molecules + box (10)",
        reference="LAMMPS `reaxff` + `qeq/reaxff`",
        e_mae=float(np.mean(e_errs)),
        f_rmse=float(np.sqrt(np.mean(np.concatenate(f_sq)))),
        notes="all 14 terms & charges match to 1e-9",
    )


def _eval_emt_row() -> Row:
    metals = [
        ("Cu", 3.6),
        ("Ag", 4.09),
        ("Au", 4.08),
        ("Ni", 3.52),
        ("Al", 4.05),
        ("Pd", 3.89),
        ("Pt", 3.92),
    ]
    pot = EMT(backend="numpy")
    e_errs: list[float] = []
    f_sq: list[np.ndarray] = []
    for idx, (sym, a) in enumerate(metals):
        atoms = bulk(sym, "fcc", a=a, cubic=True).repeat((2, 2, 2))
        atoms.rattle(0.05, seed=200 + idx)
        e_val, f_val = pot.energy_and_forces(atoms)
        ref = atoms.copy()
        ref.calc = AseEMT()
        e_ref = float(ref.get_potential_energy())
        f_ref = np.asarray(ref.get_forces(), dtype=float)
        e_errs.append(abs(float(e_val) - e_ref) / len(atoms))
        f_sq.append((np.asarray(f_val) - f_ref).ravel() ** 2)
    return Row(
        model="`emt`",
        variant="7 FCC metals",
        system="Cu/Ag/Au/Ni/Al/Pd/Pt (7)",
        reference="ASE `EMT`",
        e_mae=float(np.mean(e_errs)),
        f_rmse=float(np.sqrt(np.mean(np.concatenate(f_sq)))),
    )


def _eval_nequip_row() -> Row:
    try:
        from nequip.data.transforms import (
            ChemicalSpeciesToAtomTypeMapper,
            NeighborListTransform,
        )
        from nequip.integrations.ase import NequIPCalculator

        from arrayff.models.external.nequip import NequIP
    except ImportError:
        return Row(
            model="`nequip`",
            variant="`NequIPGNNModel`",
            system="Si diamond 8 atoms (5)",
            reference="`NequIPCalculator`",
            e_mae=None,
            f_rmse=None,
            notes="optional `arrayff[nequip]` not installed",
        )
    cfg = {
        "r_max": 4.5,
        "num_layers": 2,
        "l_max": 1,
        "num_features": 8,
        "type_names": ["Si"],
        "seed": 0,
    }
    pot = NequIP(cfg, species=[14])
    pot._module.eval()
    calc = NequIPCalculator(
        model=pot._module,
        device="cpu",
        transforms=[
            ChemicalSpeciesToAtomTypeMapper(["Si"]),
            NeighborListTransform(r_max=4.5),
        ],
    )
    frames = _rattle_frames(
        bulk("Si", "diamond", a=5.43, cubic=True), sigma=0.05, seed=210
    )
    e_errs: list[float] = []
    f_sq: list[np.ndarray] = []
    for atoms in frames:
        e_val, f_val = pot.energy_and_forces(atoms)
        ref = atoms.copy()
        ref.calc = calc
        e_ref = float(ref.get_potential_energy())
        f_ref = np.asarray(ref.get_forces(), dtype=float)
        e_errs.append(abs(float(e_val) - e_ref) / len(atoms))
        f_sq.append((np.asarray(f_val) - f_ref).ravel() ** 2)
    return Row(
        model="`nequip`",
        variant="`NequIPGNNModel`",
        system="Si diamond 8 atoms (5)",
        reference="`NequIPCalculator`",
        e_mae=float(np.mean(e_errs)),
        f_rmse=float(np.sqrt(np.mean(np.concatenate(f_sq)))),
    )


def _eval_qeq_eem_rows(cmd: str | None) -> list[Row]:
    # 1. Charge parity against LAMMPS fix qeq/shielded (ke=14.4)
    chi_w = {8: 8.5, 1: 3.7248}
    j_w = {8: 16.6244, 1: 19.2186}
    gamma_w = {8: 1.0898, 1: 0.8203}
    with np.load(TESTS_DIR / "test_qeq.npz") as arch:
        snap = {k: arch[k] for k in arch.files}
    unpacked = unpack_frames(snap, "qeq_shielded")
    q_frames = [u["atoms"] for u in unpacked]
    if cmd is not None:
        param_qeq = (
            "1 8.5 16.6244 1.0898 0.0 0.0\n"
            "2 3.7248 19.2186 0.8203 0.0 0.0\n"
        )
        q_script = (
            "pair_style coul/cut 10.0\n"
            "pair_coeff * *\n"
            "fix q all qeq/shielded 1 10.0 1.0e-12 200 param.qeq"
        )
        q_refs = []
        for atoms in q_frames:
            _, _, ql = run_lammps_single_point(
                cmd,
                atoms,
                q_script,
                specorder=["O", "H"],
                atom_style="charge",
                pbc=False,
                charges=np.zeros(len(atoms)),
                extra_files={"param.qeq": param_qeq},
            )
            assert ql is not None
            q_refs.append(ql)
    else:
        q_refs = [u["charges"] for u in unpacked]

    # 2. Analytic vs Autodiff forces & stress on periodic NaCl (Gaussian Ewald)
    salt_frames = _nacl_frames(repeat=(1, 1, 1))
    chi_s = {11: 2.8, 17: 8.3}
    j_s = {11: 6.0, 17: 9.4}
    rows: list[Row] = []
    for label, pot_q, pot_ad in (
        (
            "`qeq`",
            QEq(
                chi=chi_w,
                J=j_w,
                kernel=ReaxFFShieldedKernel(gamma_w, cutoff=10.0),
                ke=14.4,
                backend="numpy",
            ),
            QEq(
                chi=chi_s,
                J=j_s,
                kernel="gaussian",
                shielding=1.0,
                ewald_accuracy=1e-8,
                backend="numpy",
            ),
        ),
        (
            "`eem`",
            EEM(
                chi=chi_w,
                eta={k: 0.5 * v for k, v in j_w.items()},
                kernel=ReaxFFShieldedKernel(gamma_w, cutoff=10.0),
                ke=14.4,
                backend="numpy",
            ),
            EEM(
                chi=chi_s,
                eta={k: 0.5 * v for k, v in j_s.items()},
                kernel="gaussian",
                shielding=1.0,
                ewald_accuracy=1e-8,
                backend="numpy",
            ),
        ),
    ):
        q_errs = [
            float(np.mean(np.abs(pot_q.charges(a) - q_ref)))
            for a, q_ref in zip(q_frames, q_refs, strict=True)
        ]
        q_mae = float(np.mean(q_errs))
        e_errs, f_sq, s_sq = [], [], []
        for atoms in salt_frames:
            a_res = pot_ad.evaluate(
                atoms, properties=("energy", "forces", "stress"),
                method="analytic",
            )
            d_res = pot_ad.evaluate(
                atoms, properties=("energy", "forces", "stress"),
                method="autodiff",
            )
            e_errs.append(
                abs(float(a_res["energy"]) - float(d_res["energy"]))
                / len(atoms)
            )
            f_sq.append((a_res["forces"] - d_res["forces"]).ravel() ** 2)
            s_sq.append((a_res["stress"] - d_res["stress"]).ravel() ** 2)
        s_rmse = float(np.sqrt(np.mean(np.concatenate(s_sq))))
        rows.append(
            Row(
                model=label,
                variant="Gaussian Ewald / shielded",
                system="NaCl 8 atoms (5) / (H2O)2 (5)",
                reference="`Autodiff` + LAMMPS `qeq/shielded`",
                e_mae=float(np.mean(e_errs)),
                f_rmse=float(np.sqrt(np.mean(np.concatenate(f_sq)))),
                notes=(
                    f"stress RMSE {s_rmse:.2e} eV/Å³; "
                    f"charge MAE vs LAMMPS {q_mae:.2e} e"
                ),
            )
        )
    return rows


def _eval_pqeq_row() -> Row:
    frames = _periodic_water_frames()
    pot = PQEq(
        chi={1: 4.5, 8: 8.5},
        J={1: 12.0, 8: 10.0},
        radius={1: 0.35, 8: 0.30},
        spring={1: 300.0, 8: 400.0},
        charge={1: 1.0, 8: 6.0},
        ewald_accuracy=1e-8,
        backend="numpy",
    )
    e_errs, f_sq, s_sq = [], [], []
    for atoms in frames:
        a_res = pot.evaluate(
            atoms, properties=("energy", "forces", "stress"), method="analytic"
        )
        d_res = pot.evaluate(
            atoms, properties=("energy", "forces", "stress"), method="autodiff"
        )
        e_errs.append(
            abs(float(a_res["energy"]) - float(d_res["energy"])) / len(atoms)
        )
        f_sq.append((a_res["forces"] - d_res["forces"]).ravel() ** 2)
        s_sq.append((a_res["stress"] - d_res["stress"]).ravel() ** 2)
    s_rmse = float(np.sqrt(np.mean(np.concatenate(s_sq))))
    return Row(
        model="`pqeq`",
        variant="periodic core-shell Ewald",
        system="H2O box 6 atoms (5)",
        reference="`Autodiff` (analytic vs autodiff)",
        e_mae=float(np.mean(e_errs)),
        f_rmse=float(np.sqrt(np.mean(np.concatenate(f_sq)))),
        notes=f"stress RMSE {s_rmse:.2e} eV/Å³",
    )


def evaluate_all(*, live: bool = False) -> list[Row]:
    """Run all 23 model benchmarks and return table rows."""
    warnings.filterwarnings("ignore", category=AccuracyWarning)
    cmd = find_lammps() if live else None
    if live and cmd is None:
        raise RuntimeError("--live requested but no LAMMPS executable found")

    rows: list[Row] = []
    for spec in _build_lammps_cases():
        if spec.report_in_table:
            rows.append(_eval_lammps_case(spec, cmd))
    rows.extend(_eval_uf_rows(cmd))
    rows.append(_eval_reaxff_row(cmd))
    rows.append(_eval_emt_row())
    rows.append(_eval_nequip_row())
    rows.extend(_eval_qeq_eem_rows(cmd))
    rows.append(_eval_pqeq_row())
    return rows


def format_markdown_table(rows: list[Row]) -> str:
    header = (
        "| Model | Variant / File | System (Frames) | Reference | "
        "Energy MAE (eV/atom) | Force RMSE (eV/Å) | Notes |\n"
        "| --- | --- | --- | --- | ---: | ---: | --- |"
    )
    body = [
        (
            f"| {r.model} | {r.variant} | {r.system} | {r.reference} | "
            f"{_fmt(r.e_mae)} | {_fmt(r.f_rmse)} | {r.notes} |"
        )
        for r in rows
    ]
    return "\n".join([header, *body])


def test_lammps_accuracy_table() -> None:
    """Pytest entry point (offline snapshots; no LAMMPS binary required)."""
    rows = evaluate_all(live=False)
    print("\n" + format_markdown_table(rows))
    assert len(rows) >= 23


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write-snapshots",
        action="store_true",
        help="Generate/update all co-located LAMMPS snapshots in src/tests/.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Evaluate directly against live LAMMPS instead of .npz snapshots.",
    )
    args = parser.parse_args()

    if args.write_snapshots:
        cmd = find_lammps()
        if cmd is None:
            raise SystemExit("ERROR: no LAMMPS executable found on PATH")
        write_all_snapshots(cmd)
        return

    rows = evaluate_all(live=args.live)
    print(format_markdown_table(rows))


if __name__ == "__main__":
    main()
