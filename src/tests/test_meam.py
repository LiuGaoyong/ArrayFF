"""MEAM energies and forces against LAMMPS pair_style meam."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
from _lammps_snapshot import (
    assert_frames_match,
    load_snapshot,
    require_lammps,
    run_lammps_single_point,
    unpack_frames,
)
from ase.build import bulk
from ase.io import write

from arrayff.data import resolve_potential
from arrayff.models.meam.meam import MEAM

LIBRARY = resolve_potential("library.meam", "meam")
CU = resolve_potential("Cu.meam", "meam")
NI = resolve_potential("Ni.meam", "meam")


def _lammps(atoms, library: str, meam: str, element: str):
    """Return LAMMPS ``(energy, forces, per-atom energies)``."""
    lammps = require_lammps(pair_styles=("meam",))
    if not Path(library).exists():
        pytest.skip("MEAM library file is not installed")
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        write(root / "data.lmp", atoms, format="lammps-data", masses=True)
        script = root / "in.meam"
        script.write_text(
            "\n".join(
                [
                    "units metal",
                    "atom_style atomic",
                    "boundary p p p",
                    f"read_data {root / 'data.lmp'}",
                    "pair_style meam",
                    f"pair_coeff * * {library} {element} {meam} {element}",
                    "compute pe all pe/atom",
                    f"dump 1 all custom 1 {root / 'dump'} id fx fy fz c_pe",
                    "dump_modify 1 sort id format float %20.12f",
                    "thermo_style custom pe",
                    "thermo_modify format float %20.12f",
                    "run 0",
                ]
            )
            + "\n"
        )
        completed = subprocess.run(
            [lammps, "-in", str(script)],
            cwd=folder,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            raise AssertionError(completed.stderr[-400:])
        rows = np.loadtxt(root / "dump", skiprows=9, ndmin=2)
    lines = completed.stdout.splitlines()
    header = next(k for k, line in enumerate(lines) if "PotEng" in line)
    return float(lines[header + 1]), rows[:, 1:4], rows[:, 4]


def _assert_matches_lammps(atoms, model, library, meam, element):
    energy, forces, energies = _lammps(atoms, library, meam, element)
    result = model.evaluate(atoms, properties=("energy", "forces", "energies"))
    assert result["energy"] == pytest.approx(energy, abs=1e-7)
    np.testing.assert_allclose(result["forces"], forces, atol=1e-6)
    np.testing.assert_allclose(result["energies"], energies, atol=1e-7)
    return result


def test_copper_reference_crystal_matches_lammps():
    atoms = bulk("Cu", "fcc", a=3.62, cubic=True)
    result = _assert_matches_lammps(
        atoms, MEAM(LIBRARY, CU, ("Cu",)), LIBRARY, CU, "Cu"
    )
    assert result["energies"].sum() == pytest.approx(result["energy"])


def test_copper_displacement_matches_lammps():
    atoms = bulk("Cu", "fcc", a=3.62, cubic=True)
    atoms.positions[0, 0] += 0.05
    _assert_matches_lammps(atoms, MEAM(LIBRARY, CU, ("Cu",)), LIBRARY, CU, "Cu")


def test_rattled_copper_matches_lammps_and_finite_differences():
    """A random rattle makes the screening factors fractional."""
    atoms = bulk("Cu", "fcc", a=3.62, cubic=True)
    atoms.rattle(0.15, seed=4)
    model = MEAM(LIBRARY, CU, ("Cu",))
    forces = _assert_matches_lammps(atoms, model, LIBRARY, CU, "Cu")["forces"]
    step = 1e-5
    numeric = np.zeros(3)
    for axis in range(3):
        plus = atoms.copy()
        minus = atoms.copy()
        plus.positions[0, axis] += step
        minus.positions[0, axis] -= step
        numeric[axis] = -(model.energy(plus) - model.energy(minus))
        numeric[axis] /= 2.0 * step
    np.testing.assert_allclose(forces[0], numeric, atol=1e-6)


def test_rattled_copper_supercell_matches_lammps():
    atoms = bulk("Cu", "fcc", a=3.62, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.1, seed=4)
    _assert_matches_lammps(atoms, MEAM(LIBRARY, CU, ("Cu",)), LIBRARY, CU, "Cu")


def test_nickel_reference_crystal_matches_lammps():
    atoms = bulk("Ni", "fcc", a=3.52, cubic=True)
    _assert_matches_lammps(atoms, MEAM(LIBRARY, NI, ("Ni",)), LIBRARY, NI, "Ni")


def test_large_rattled_cell_matches_lammps():
    atoms = bulk("Cu", "fcc", a=3.62, cubic=True).repeat((4, 4, 4))
    atoms.rattle(0.05, seed=3)
    _assert_matches_lammps(atoms, MEAM(LIBRARY, CU, ("Cu",)), LIBRARY, CU, "Cu")


def test_stress_matches_finite_differences():
    if not Path(LIBRARY).exists():
        pytest.skip("MEAM library is not installed")
    atoms = bulk("Cu", "fcc", a=3.62, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.08, seed=5)
    model = MEAM(LIBRARY, CU, ("Cu",))
    stress = model.stress(atoms)
    numeric = model.stress(atoms, method="finite-difference")
    np.testing.assert_allclose(stress, numeric, atol=1e-6)


def test_torch_backend_matches_numpy():
    pytest.importorskip("torch")
    if not Path(LIBRARY).exists():
        pytest.skip("MEAM library is not installed")
    atoms = bulk("Cu", "fcc", a=3.62, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.08, seed=6)
    props = ("energy", "forces", "energies")
    reference = MEAM(LIBRARY, CU, ("Cu",)).evaluate(atoms, properties=props)
    other = MEAM(LIBRARY, CU, ("Cu",), backend="torch").evaluate(
        atoms, properties=props
    )
    assert other["energy"] == pytest.approx(reference["energy"], rel=1e-10)
    np.testing.assert_allclose(other["forces"], reference["forces"], atol=1e-8)
    np.testing.assert_allclose(
        other["energies"], reference["energies"], atol=1e-9
    )


def _torch_module(**kwargs):
    pytest.importorskip("torch")
    if not Path(LIBRARY).exists():
        pytest.skip("MEAM library is not installed")
    from arrayff.models.meam._torch import MEAMTorch

    return MEAMTorch(LIBRARY, CU, ("Cu",), **kwargs)


def _rattled(seed: int = 7):
    atoms = bulk("Cu", "fcc", a=3.62, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.08, seed=seed)
    return atoms


def test_meam_torch_untrained_matches_meam():
    module = _torch_module()
    atoms = _rattled()
    props = ("energy", "forces", "energies")
    reference = MEAM(LIBRARY, CU, ("Cu",)).evaluate(atoms, properties=props)
    other = module.evaluate(atoms, properties=props)
    assert other["energy"] == pytest.approx(
        reference["energy"], rel=1e-12, abs=1e-12
    )
    for name in props[1:]:
        np.testing.assert_allclose(other[name], reference[name], atol=1e-12)


def test_meam_torch_parameter_gradients_match_finite_differences():
    try:
        import torch
    except ImportError:
        pytest.skip("torch is not installed")

    module = _torch_module()
    atoms = _rattled()

    def objective() -> torch.Tensor:
        forces = module.forces_tensor(atoms)
        return module(atoms) + 0.1 * (forces**2).sum()

    loss = objective()
    names = list(module.raw.keys())
    grads = torch.autograd.grad(loss, [module.raw[n] for n in names])
    step = 1e-6

    def shifted(flat: torch.Tensor, index: int, value: float) -> float:
        # Only the assignment is gradient-free: forces_tensor needs grad.
        with torch.no_grad():
            flat[index] = value
        return float(objective().detach())

    checked = 0
    for name, gradient in zip(names, grads, strict=True):
        flat = module.raw[name].view(-1)
        for index in range(min(flat.numel(), 4)):
            original = float(flat[index].detach())
            high = shifted(flat, index, original + step)
            low = shifted(flat, index, original - step)
            shifted(flat, index, original)
            numeric = (high - low) / (2.0 * step)
            assert float(gradient.view(-1)[index]) == pytest.approx(
                numeric, rel=1e-5, abs=1e-6
            ), name
            checked += abs(numeric) > 1e-6
    # Guard against a vacuous pass where every gradient is zero.
    assert checked >= 10


def test_meam_torch_training_lowers_loss():
    try:
        import torch
    except ImportError:
        pytest.skip("torch is not installed")

    target_model = MEAM(LIBRARY, CU, ("Cu",))
    structures = [_rattled(seed) for seed in (11, 12, 13)]
    targets = [
        target_model.evaluate(a, properties=("energy", "forces"))
        for a in structures
    ]
    module = _torch_module(trainable=("alpha", "esub", "re"))
    with torch.no_grad():
        module.raw["alpha"].add_(0.05)
        module.raw["esub"].add_(-0.05)

    def loss_value() -> torch.Tensor:
        total = torch.zeros((), dtype=torch.float64)
        for atoms, target in zip(structures, targets, strict=True):
            energy = module(atoms)
            forces = module.forces_tensor(atoms)
            total = total + (energy - target["energy"]) ** 2 / len(atoms)
            total = (
                total
                + ((forces - torch.as_tensor(target["forces"])) ** 2).mean()
            )
        return total

    optimizer = torch.optim.Adam(
        [p for p in module.parameters() if p.requires_grad], lr=5e-3
    )
    module.train()
    first = float(loss_value().detach())
    for _ in range(15):
        optimizer.zero_grad()
        loss = loss_value()
        loss.backward()
        optimizer.step()
    module.eval()
    assert float(loss_value().detach()) < 0.5 * first


def _sheared_copper():
    """Rattled Cu in a slightly sheared, non-cubic periodic cell."""
    atoms = bulk("Cu", "fcc", a=3.62, cubic=True).repeat((2, 2, 2))
    cell = atoms.cell.array.copy()
    cell[0, 1] += 0.08
    cell[2, 2] *= 1.02
    atoms.set_cell(cell, scale_atoms=True)
    atoms.rattle(0.12, seed=8)
    return atoms


def _copper_nickel():
    """Rattled Cu-Ni alloy: every element pair and triple is screened."""
    atoms = bulk("Cu", "fcc", a=3.57, cubic=True).repeat((2, 2, 2))
    symbols = np.array(atoms.get_chemical_symbols())
    symbols[np.random.default_rng(9).permutation(len(atoms))[:13]] = "Ni"
    atoms.set_chemical_symbols(symbols.tolist())
    cell = atoms.cell.array.copy()
    cell[1, 2] -= 0.06
    atoms.set_cell(cell, scale_atoms=True)
    atoms.rattle(0.12, seed=10)
    return atoms


_ANALYTIC_CASES = {
    "cu": (_sheared_copper, CU, ("Cu",)),
    "cuni": (_copper_nickel, None, ("Cu", "Ni")),
}


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("case", sorted(_ANALYTIC_CASES))
def test_analytic_forces_and_stress_match_autodiff(case, backend):
    pytest.importorskip("torch" if backend == "torch" else "autograd")
    if not Path(LIBRARY).exists():
        pytest.skip("MEAM library is not installed")
    build, meam, elements = _ANALYTIC_CASES[case]
    atoms = build()
    model = MEAM(LIBRARY, meam, elements, backend=backend)
    assert model.capabilities.analytic_forces
    assert model.capabilities.analytic_stress
    system, nbrs, params = model._context(atoms)
    # The screening derivative is only exercised by fractional S_ij.
    from arrayff.models.meam.meam import _screening
    from arrayff.neighbors.pairs import pair_view

    screen = np.asarray(
        _screening(pair_view(system, nbrs.pairs), nbrs, system.species, params)
    )
    assert np.sum((screen > 1e-6) & (screen < 1.0 - 1e-6)) >= 20
    props = ("energy", "forces", "stress", "energies")
    analytic = model.evaluate(atoms, properties=props, method="analytic")
    autodiff = model.evaluate(atoms, properties=props, method="autodiff")
    assert analytic["energy"] == pytest.approx(autodiff["energy"], abs=1e-9)
    for name in props[1:]:
        np.testing.assert_allclose(
            analytic[name], autodiff[name], rtol=0.0, atol=1e-9
        )
    assert np.max(np.abs(analytic["forces"])) > 0.1
    assert np.max(np.abs(analytic["stress"])) > 1e-3


@pytest.mark.parametrize("ibar", [3, -5])
def test_analytic_g_forms_match_autodiff(tmp_path, ibar):
    """``G(Gamma)`` of ``ibar=3`` / ``-5`` (no library element uses them)."""
    import dataclasses as dc

    pytest.importorskip("autograd")
    if not Path(LIBRARY).exists():
        pytest.skip("MEAM library is not installed")
    from arrayff.io.meam_library import read_library, write_library

    library = read_library(LIBRARY)
    library["Cu"] = dc.replace(library["Cu"], ibar=ibar)
    path = tmp_path / "library.meam"
    write_library({"Cu": library["Cu"]}, path)
    model = MEAM(str(path), CU, ("Cu",))
    assert model._choices == (ibar,)
    atoms = _sheared_copper()
    props = ("energy", "forces", "stress", "energies")
    analytic = model.evaluate(atoms, properties=props, method="analytic")
    autodiff = model.evaluate(atoms, properties=props, method="autodiff")
    # Cu has ibar=0, i.e. sqrt(1 + Gamma); ibar=-5 equals it for Gamma > -1.
    reference = MEAM(LIBRARY, CU, ("Cu",)).energy(atoms)
    if ibar == 3:
        assert abs(analytic["energy"] - reference) > 0.1
    else:
        assert analytic["energy"] == pytest.approx(reference, abs=1e-9)
    assert analytic["energy"] == pytest.approx(autodiff["energy"], abs=1e-9)
    for name in props[1:]:
        np.testing.assert_allclose(
            analytic[name], autodiff[name], rtol=0.0, atol=1e-9
        )


@pytest.mark.parametrize("ibar", [0, 1, 3, -5])
def test_g_slope_matches_autodiff_over_gamma(ibar):
    """``dG/dGamma`` of every form, including ``Gamma < -1`` for -5."""
    autograd = pytest.importorskip("autograd")
    from arrayff.models.meam.meam import _g, _g_terms

    low = -0.95 if ibar in (0, 4) else -3.0
    gamma = np.linspace(low, 2.0, 41)
    ibars = np.full(gamma.shape, ibar)
    value, slope = _g_terms(gamma, ibars, (ibar,))
    np.testing.assert_allclose(value, _g(gamma, ibars, (ibar,)), atol=1e-14)
    expected = autograd.elementwise_grad(lambda x: _g(x, ibars, (ibar,)))(gamma)
    np.testing.assert_allclose(slope, expected, rtol=1e-12, atol=1e-12)


def test_analytic_forces_parameter_gradients_match_autodiff():
    """Gradients of the closed-form forces in the parameters are exact."""
    torch = pytest.importorskip("torch")

    module = _torch_module()
    atoms = _sheared_copper()
    weights = torch.as_tensor(
        np.random.default_rng(12).normal(size=(len(atoms), 3))
    )
    names = ("alpha", "re", "t", "cmin")
    leaves = [module.raw[name] for name in names]
    module.train()
    try:
        grads = {}
        for method in ("analytic", "autodiff"):
            forces = module.forces_tensor(atoms, method=method)
            loss = (forces * weights).sum()
            grads[method] = torch.autograd.grad(loss, leaves)
    finally:
        module.eval()
    for name, mine, reference in zip(
        names, grads["analytic"], grads["autodiff"], strict=True
    ):
        assert float(reference.abs().max()) > 1e-6, name
        np.testing.assert_allclose(
            mine.detach().numpy(),
            reference.detach().numpy(),
            rtol=1e-9,
            atol=1e-9,
            err_msg=name,
        )


def test_pruned_triplets_stay_exact_while_the_table_is_reused():
    """Triplets dropped at build time stay irrelevant within the skin."""
    import dataclasses as dc

    import arrayff.models.meam.meam as meam

    atoms = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.3, seed=7)
    pruned = MEAM(LIBRARY, CU, ("Cu",))
    full = MEAM(LIBRARY, CU, ("Cu",))
    full._extend_neighbors = lambda system, nbrs: dc.replace(
        nbrs,
        triplets=meam.build_triplets(
            nbrs.pairs,
            np.asarray(meam.pair_view(system, nbrs.pairs).r),
            full.cutoff + full.skin,
        ),
    )
    props = ("energy", "forces", "stress", "energies")
    pruned.evaluate(atoms, properties=props)
    kept = len(pruned._table(atoms).triplets)
    assert kept < len(full._table(atoms).triplets)
    version = pruned._neighbors.version
    start = atoms.positions.copy()
    rng = np.random.default_rng(11)
    for _ in range(3):
        step = rng.normal(size=start.shape)
        step *= 0.49 * pruned.skin / np.linalg.norm(step, axis=1)[:, None]
        atoms.positions = start + step
        mine = pruned.evaluate(atoms, properties=props)
        reference = full.evaluate(atoms, properties=props)
        for name in props:
            np.testing.assert_allclose(
                mine[name], reference[name], rtol=0.0, atol=1e-12
            )
    assert pruned._neighbors.version == version


def test_meam_writers_round_trip(tmp_path):
    if not Path(LIBRARY).exists():
        pytest.skip("MEAM library is not installed")
    from arrayff.io.meam_library import (
        read_library,
        read_meam_file,
        write_library,
        write_meam_file,
    )

    library = read_library(LIBRARY)
    file = read_meam_file(CU)
    file.cmin[(0, 0, 0)] = 1.9
    file.cmax[(0, 0, 0)] = 2.7
    write_library(library, tmp_path / "library.meam")
    write_meam_file(file, tmp_path / "Cu.meam")
    assert read_library(tmp_path / "library.meam") == library
    assert read_meam_file(tmp_path / "Cu.meam") == file


def test_trained_meam_export_matches_lammps(tmp_path):
    """LAMMPS reads the exported files and reproduces the trained module."""
    try:
        import torch
    except ImportError:
        pytest.skip("torch is not installed")
    from arrayff.io.meam_library import write_library, write_meam_file

    module = _torch_module()
    with torch.no_grad():
        module.raw["alpha"].add_(0.02)
        module.raw["re"].add_(0.004)
        module.raw["beta"].add_(0.1)
        module.raw["t"].add_(0.2)
        module.raw["cmin"].add_(-0.1)
    library, file = module.as_parameters()
    write_library(library, tmp_path / "library.meam")
    write_meam_file(file, tmp_path / "Cu.meam")
    atoms = _rattled(seed=21)
    energy, forces, _ = _lammps(
        atoms, str(tmp_path / "library.meam"), str(tmp_path / "Cu.meam"), "Cu"
    )
    expected = module.evaluate(atoms, properties=("energy", "forces"))
    assert expected["energy"] == pytest.approx(energy, abs=1e-7)
    np.testing.assert_allclose(expected["forces"], forces, atol=1e-6)


def test_meam_torch_as_parameters_round_trip():
    """A numpy MEAM built from ``as_parameters`` reproduces the module."""
    torch = pytest.importorskip("torch")

    module = _torch_module()
    with torch.no_grad():
        module.raw["alpha"].add_(0.01)
        module.raw["re"].add_(0.005)
        module.raw["t"].add_(0.1)
        module.raw["cmin"].add_(0.05)
    library, file = module.as_parameters()
    copy = MEAM(LIBRARY, CU, ("Cu",))
    copy.library = {**copy.library, **library}
    copy.file = file
    copy.clear_cache()
    copy._param_cache.clear()
    atoms = _rattled()
    energy = float(module(atoms).detach())
    assert copy.energy(atoms) == pytest.approx(energy, rel=1e-12)


def test_prune_without_ellipse_keeps_the_rc_triplets():
    """``bound=inf`` short-circuit keeps what the general test keeps."""
    import arrayff.models.meam.meam as meam
    from arrayff.core.system import System

    atoms = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.3, seed=3)
    model = MEAM(LIBRARY, CU, ("Cu",))
    pairs = model._build_table(atoms, model.cutoff + model.skin)
    view = meam.pair_view(System.from_atoms(atoms), pairs)
    triplets = meam.build_triplets(
        pairs, np.asarray(view.r), model.cutoff + model.skin
    )
    vectors = np.asarray(view.vectors)
    for margin in (0.0, model.skin):
        fast = meam._prune_triplets(triplets, vectors, model.rc, np.inf, margin)
        general = meam._prune_triplets(
            triplets, vectors, model.rc, 1e300, margin
        )
        np.testing.assert_array_equal(fast.center, general.center)
        np.testing.assert_array_equal(fast.edge_first, general.edge_first)
        np.testing.assert_array_equal(fast.edge_second, general.edge_second)


def test_triplets_are_built_lazily_on_the_pair_table():
    """Pairs-only access skips triplets; ``_table`` adds them once."""
    atoms = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.05, seed=5)
    model = MEAM(LIBRARY, CU, ("Cu",))
    pairs = model._verlet_pairs(atoms)
    assert pairs.triplets is None
    full = model._table(atoms)
    assert full.pairs is pairs.pairs and full.triplets is not None
    atoms.positions[0] += 0.01
    assert model._table(atoms) is full
    reference = MEAM(LIBRARY, CU, ("Cu",))
    assert model.energy(atoms) == pytest.approx(
        reference.energy(atoms), rel=0.0, abs=1e-12
    )
    model.clear_cache()
    assert model._table(atoms) is not full


@pytest.mark.parametrize(
    ("lib", "meam_f", "elems", "kind"),
    [
        (
            "library_2nn.meam",
            "MoCoNiVFeAlCr_2nn.meam",
            ("Mo", "Co", "Ni", "V", "Fe", "Al", "Cr"),
            "mo_bcc",
        ),
        (
            "library_2nn.meam",
            "MoCoNiVFeAlCr_2nn.meam",
            ("Mo", "Co", "Ni", "V", "Fe", "Al", "Cr"),
            "moco_b2",
        ),
        ("library.meam", "SiC.meam", ("Si", "C"), "sic_dia"),
        ("library.meam", None, ("Si",), "si_dia"),
        ("library.meam", None, ("Mg",), "mg_hcp"),
    ],
)
def test_meam_2nn_and_lattices_analytic_vs_autodiff(
    lib: str, meam_f: str | None, elems: tuple[str, ...], kind: str
) -> None:
    pytest.importorskip("autograd")
    if kind == "mo_bcc":
        atoms = bulk("Mo", "bcc", a=3.15, cubic=True).repeat((2, 2, 2))
    elif kind == "moco_b2":
        atoms = bulk("Mo", "bcc", a=2.95, cubic=True).repeat((2, 2, 2))
        atoms.set_chemical_symbols(
            ["Mo" if i % 2 == 0 else "Co" for i in range(len(atoms))]
        )
    elif kind == "sic_dia":
        atoms = bulk("SiC", "zincblende", a=4.36, cubic=True)
    elif kind == "si_dia":
        atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    else:
        atoms = bulk("Mg", "hcp", a=3.20, c=5.21).repeat((2, 2, 2))
    atoms.positions += np.random.default_rng(7).normal(
        scale=0.05, size=atoms.positions.shape
    )
    pot = MEAM(lib, meam_f, elements=elems, backend="numpy")
    res_a = pot.evaluate(
        atoms,
        properties=("energy", "energies", "forces", "stress"),
        method="analytic",
    )
    res_ad = pot.evaluate(
        atoms, properties=("energy", "forces", "stress"), method="autodiff"
    )
    assert np.isclose(
        float(res_a["energy"]), float(np.sum(res_a["energies"])), atol=1e-12
    )
    assert np.isclose(
        float(res_a["energy"]), float(res_ad["energy"]), atol=1e-12
    )
    assert np.allclose(res_a["forces"], res_ad["forces"], atol=1e-12)
    assert np.allclose(res_a["stress"], res_ad["stress"], atol=1e-11)


@pytest.mark.parametrize(
    ("case", "lib", "meam_f", "elems"),
    [
        ("meam_cu_1nn", "library.meam", "Cu.meam", ("Cu",)),
        ("meam_ni_1nn", "library.meam", "Ni.meam", ("Ni",)),
        (
            "meam_mo_2nn",
            "library_2nn.meam",
            "MoCoNiVFeAlCr_2nn.meam",
            ("Mo", "Co", "Ni", "V", "Fe", "Al", "Cr"),
        ),
        (
            "meam_moco_2nn",
            "library_2nn.meam",
            "MoCoNiVFeAlCr_2nn.meam",
            ("Mo", "Co", "Ni", "V", "Fe", "Al", "Cr"),
        ),
        ("meam_sic", "library.meam", "SiC.meam", ("Si", "C")),
        ("meam_mg_hcp", "library.meam", None, ("Mg",)),
    ],
)
def test_meam_matches_lammps_snapshot(
    case: str, lib: str, meam_f: str | None, elems: tuple[str, ...]
) -> None:
    frames = unpack_frames(load_snapshot(__file__), case)
    pot = MEAM(lib, meam_f, elements=elems, backend="numpy")
    assert_frames_match(pot, frames, energy_atol=1e-7, force_atol=1e-6)


@pytest.mark.parametrize(
    ("lib", "meam_f", "elems", "specs", "kind"),
    [
        (
            "library_2nn.meam",
            "MoCoNiVFeAlCr_2nn.meam",
            ("Mo", "Co", "Ni", "V", "Fe", "Al", "Cr"),
            ["Mo"],
            "mo_bcc",
        ),
        (
            "library_2nn.meam",
            "MoCoNiVFeAlCr_2nn.meam",
            ("Mo", "Co", "Ni", "V", "Fe", "Al", "Cr"),
            ["Mo", "Co"],
            "moco_b2",
        ),
        ("library.meam", "SiC.meam", ("Si", "C"), ["Si", "C"], "sic_dia"),
        ("library.meam", None, ("Mg",), ["Mg"], "mg_hcp"),
    ],
)
def test_meam_2nn_and_lattices_match_lammps(
    lib: str,
    meam_f: str | None,
    elems: tuple[str, ...],
    specs: list[str],
    kind: str,
) -> None:
    cmd = require_lammps(pair_styles=("meam",))
    if kind == "mo_bcc":
        atoms = bulk("Mo", "bcc", a=3.15, cubic=True).repeat((2, 2, 2))
    elif kind == "moco_b2":
        atoms = bulk("Mo", "bcc", a=2.95, cubic=True).repeat((2, 2, 2))
        atoms.set_chemical_symbols(
            ["Mo" if i % 2 == 0 else "Co" for i in range(len(atoms))]
        )
    elif kind == "sic_dia":
        atoms = bulk("SiC", "zincblende", a=4.36, cubic=True)
    else:
        atoms = bulk("Mg", "hcp", a=3.20, c=5.21).repeat((2, 2, 2))
    atoms.positions += np.random.default_rng(7).normal(
        scale=0.05, size=atoms.positions.shape
    )
    pot = MEAM(lib, meam_f, elements=elems, backend="numpy")
    e, f = pot.energy_and_forces(atoms)
    lib_p = resolve_potential(lib, "meam")
    meam_p = (
        "NULL" if meam_f is None else str(resolve_potential(meam_f, "meam"))
    )
    pe, fl, _ = run_lammps_single_point(
        cmd,
        atoms,
        (
            "pair_style meam\n"
            f"pair_coeff * * {lib_p} {' '.join(elems)} "
            f"{meam_p} {' '.join(specs)}"
        ),
        specorder=specs,
    )
    assert np.isclose(float(e), pe, atol=1e-7, rtol=1e-7)
    assert np.allclose(f, fl, atol=1e-6)


def test_meam_l12_delta_ialloy_analytic_matches_fd(tmp_path):
    """Offline analytic-vs-FD checks for L1_2, delta(i,j), bkgd_dyn,
    emb_lin_neg and ialloy=0/1/2 (plus MEAMFile delta round-trip).
    """
    from arrayff.io.meam_library import read_meam_file, write_meam_file

    # 1. AlSiMgCuFe.meam parses delta(i, j) and round-trips through writer.
    f_al = read_meam_file(resolve_potential("AlSiMgCuFe.meam", "meam"))
    assert f_al.delta[(0, 3)] == pytest.approx(0.19)
    rt_path = tmp_path / "rt.meam"
    write_meam_file(f_al, rt_path)
    assert read_meam_file(rt_path).delta == f_al.delta

    alcu = bulk("Al", "fcc", a=4.0, cubic=True)
    alcu.numbers[0] = 29
    alcu.rattle(0.05, seed=1)
    m_alcu = MEAM(
        "library.meam",
        "AlSiMgCuFe.meam",
        elements=["AlS", "SiS", "MgS", "CuS", "FeS"],
        backend="numpy",
    )
    e1, f1 = m_alcu.energy_and_forces(alcu)
    f1_fd = m_alcu.energy_and_forces(alcu, method="finite-difference")[1]
    assert np.isfinite(e1)
    np.testing.assert_allclose(f1, f1_fd, atol=1e-6)

    # 2. MoCoNiVFeAlCr_2nn.meam (L12 + 2NN + ialloy=2), mixed 3-species.
    monife = bulk("Ni", "fcc", a=3.55, cubic=True)
    monife.numbers[0] = 26
    monife.numbers[1] = 42
    monife.rattle(0.06, seed=7)
    m_hea = MEAM(
        "library_2nn.meam",
        "MoCoNiVFeAlCr_2nn.meam",
        elements=["Mo", "Co", "Ni", "V", "Fe", "Al", "Cr"],
        backend="numpy",
    )
    _, f_hea = m_hea.energy_and_forces(monife)
    f_hea_fd = m_hea.energy_and_forces(monife, method="finite-difference")[1]
    np.testing.assert_allclose(f_hea, f_hea_fd, atol=1e-6)

    # 3. Controlled L12 + 2NN + delta across ialloy=0, 1, 2.
    alsi = bulk("Al", "fcc", a=4.0, cubic=True)
    alsi.numbers[0] = 14
    alsi.rattle(0.08, seed=4)
    for ia in (0, 1, 2):
        mf = tmp_path / f"l12_ia{ia}.meam"
        mf.write_text(
            "lattce(1,2)='l12'\ndelta(1,2)=0.15\nre(1,2)=2.60\nalpha(1,2)=4.8\n"
            f"ialloy={ia}\nnn2(1,1)=1\nnn2(2,2)=1\nnn2(1,2)=1\n"
            "Cmin(1,1,1)=0.8\nCmin(1,1,2)=0.6\nCmin(2,2,1)=0.9\n"
        )
        m_ia = MEAM("library.meam", mf, elements=["Al", "Si"], backend="numpy")
        _, f_ia = m_ia.energy_and_forces(alsi)
        f_ia_fd = m_ia.energy_and_forces(alsi, method="finite-difference")[1]
        np.testing.assert_allclose(f_ia, f_ia_fd, atol=1e-6)


def test_meam_l12_delta_ialloy_match_lammps(tmp_path):
    """Live LAMMPS check for delta(i,j), L1_2 1NN+2NN, bkgd_dyn, ialloy=1."""
    from _lammps_snapshot import require_lammps, run_lammps_single_point

    cmd = require_lammps(pair_styles=("meam",))
    lib_p = resolve_potential("library.meam", "meam")
    lib2_p = resolve_potential("library_2nn.meam", "meam")

    # Al-Cu (AlSiMgCuFe.meam: delta + ialloy=1 + bkgd_dyn=1 + emb_lin_neg=1)
    alcu = bulk("Al", "fcc", a=4.0, cubic=True)
    alcu.numbers[0] = 29
    alcu.rattle(0.05, seed=1)
    mf_al = resolve_potential("AlSiMgCuFe.meam", "meam")
    m1 = MEAM(
        lib_p,
        mf_al,
        elements=["AlS", "SiS", "MgS", "CuS", "FeS"],
        backend="numpy",
    )
    e1, f1 = m1.energy_and_forces(alcu)
    pe1, fl1, _ = run_lammps_single_point(
        cmd,
        alcu,
        (
            "pair_style meam\n"
            f"pair_coeff * * {lib_p} AlS SiS MgS CuS FeS {mf_al} AlS CuS"
        ),
        specorder=["Al", "Cu"],
    )
    assert np.isclose(float(e1), pe1, atol=1e-7)
    assert np.allclose(f1, fl1, atol=1e-6)

    # Ni-Fe (MoCoNiVFeAlCr_2nn.meam: L12 + 2NN + ialloy=2)
    nife = bulk("Ni", "fcc", a=3.55, cubic=True)
    nife.numbers[0] = 26
    nife.rattle(0.05, seed=2)
    mf_hea = resolve_potential("MoCoNiVFeAlCr_2nn.meam", "meam")
    m2 = MEAM(
        lib2_p,
        mf_hea,
        elements=["Mo", "Co", "Ni", "V", "Fe", "Al", "Cr"],
        backend="numpy",
    )
    e2, f2 = m2.energy_and_forces(nife)
    pe2, fl2, _ = run_lammps_single_point(
        cmd,
        nife,
        (
            "pair_style meam\n"
            f"pair_coeff * * {lib2_p} Mo Co Ni V Fe Al Cr {mf_hea} Ni Fe"
        ),
        specorder=["Ni", "Fe"],
    )
    assert np.isclose(float(e2), pe2, atol=1e-7)
    assert np.allclose(f2, fl2, atol=1e-6)

    # SiC with ialloy=1
    sic = bulk("SiC", "zincblende", a=4.36, cubic=True)
    sic.rattle(0.06, seed=5)
    mf_sic = tmp_path / "SiC_ia1.meam"
    mf_sic.write_text(
        resolve_potential("SiC.meam", "meam").read_text() + "\nialloy = 1\n"
    )
    m3 = MEAM(lib_p, mf_sic, elements=["Si", "C"], backend="numpy")
    e3, f3 = m3.energy_and_forces(sic)
    pe3, fl3, _ = run_lammps_single_point(
        cmd,
        sic,
        f"pair_style meam\npair_coeff * * {lib_p} Si C {mf_sic} Si C",
        specorder=["Si", "C"],
    )
    assert np.isclose(float(e3), pe3, atol=1e-7)
    assert np.allclose(f3, fl3, atol=1e-6)


def test_meam_erose1_zbl_symmetry_and_2nn_empty_edges(tmp_path: Path):
    """Verify erose_form=1, short-range ZBL blending, unordered lattce/Cmin
    symmetry, cmax>cmin and mix_ref_t guards, and 2NN empty-edge safety.
    """
    from ase import Atoms

    from arrayff.io.meam_library import MEAMFile

    # 1. erose_form=1 analytic forces match finite differences.
    atoms_cu = bulk("Cu", "fcc", a=3.62, cubic=True)
    atoms_cu.rattle(0.1, seed=11)
    mf1 = MEAMFile(
        rc=4.0,
        delr=0.1,
        erose_form=1,
        attrac={(0, 0): 0.15},
        repuls={(0, 0): 0.25},
    )
    m_ef1 = MEAM(LIBRARY, mf1, ("Cu",), backend="numpy")
    f_ana = m_ef1.energy_and_forces(atoms_cu, method="analytic")[1]
    f_fd = m_ef1.energy_and_forces(atoms_cu, method="finite-difference")[1]
    np.testing.assert_allclose(f_ana, f_fd, atol=1e-6)

    # 2. Short-range ZBL blending (zbl=1 default vs zbl=0) analytic == FD.
    dimer = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [1.65, 0.0, 0.0]])
    m_zbl1 = MEAM(LIBRARY, MEAMFile(rc=4.0, delr=0.1), ("Cu",), backend="numpy")
    m_zbl0 = MEAM(
        LIBRARY,
        MEAMFile(rc=4.0, delr=0.1, zbl={(0, 0): 0}),
        ("Cu",),
        backend="numpy",
    )
    e1, f1 = m_zbl1.energy_and_forces(dimer)
    e0, _ = m_zbl0.energy_and_forces(dimer)
    assert abs(e1 - e0) > 0.5  # ZBL strongly changes compressed dimer
    f1_fd = m_zbl1.energy_and_forces(dimer, method="finite-difference")[1]
    np.testing.assert_allclose(f1, f1_fd, atol=1e-5)

    # 3. Omitted lattce(i,j) and asymmetric Cmin preserve permutation symmetry.
    cufe = Atoms("CuFe", positions=[[0.0, 0.0, 0.0], [2.4, 0.0, 0.0]])
    fecu = Atoms("FeCu", positions=[[0.0, 0.0, 0.0], [2.4, 0.0, 0.0]])
    mf_sym = MEAMFile(
        rc=4.0,
        delr=0.1,
        cmin={(0, 1, 0): 1.2, (1, 0, 0): 1.8},
    )
    m_sym = MEAM(LIBRARY, mf_sym, ("Cu", "Fe"), backend="numpy")
    assert m_sym.energy(cufe) == pytest.approx(m_sym.energy(fecu), abs=1e-12)
    if pytest.importorskip("torch"):
        m_sym_t = MEAM(LIBRARY, mf_sym, ("Cu", "Fe"), backend="torch")
        assert m_sym_t.energy(cufe) == pytest.approx(
            m_sym.energy(cufe), abs=1e-11
        )
        assert m_sym_t.energy(fecu) == pytest.approx(
            m_sym.energy(fecu), abs=1e-11
        )

    # 4. Invalid cmax <= cmin and unsupported mix_ref_t / erose_form guards.
    with pytest.raises(ValueError, match="Cmax must exceed Cmin"):
        MEAM(
            LIBRARY,
            MEAMFile(cmin={(0, 0, 0): 2.0}, cmax={(0, 0, 0): 2.0}),
            ("Cu",),
            backend="numpy",
        ).energy(dimer)
    with pytest.raises(NotImplementedError, match="mix_ref_t"):
        MEAM(LIBRARY, MEAMFile(mix_ref_t=1), ("Cu",), backend="numpy")
    with pytest.raises(NotImplementedError, match="erose_form"):
        MEAM(LIBRARY, MEAMFile(erose_form=3), ("Cu",), backend="numpy")

    # 5. 2NN MEAM on isolated atom (0 edges) works on torch without IndexError.
    iso = Atoms("Bi", positions=[[0.0, 0.0, 0.0]])
    m_2nn_t = MEAM(
        resolve_potential("library.meam", "meam"),
        resolve_potential("Bi.meam", "meam"),
        ("Bi",),
        backend="torch",
    )
    res_iso = m_2nn_t.evaluate(iso, properties=("energy", "forces"))
    assert np.isfinite(res_iso["energy"])
    np.testing.assert_allclose(res_iso["forces"], np.zeros((1, 3)))


def test_meam_erose1_and_zbl_match_lammps(tmp_path: Path):
    """Verify erose_form=1 and short-range ZBL blending against live LAMMPS."""
    from ase import Atoms

    cmd = require_lammps(pair_styles=("meam",))
    # 1. erose_form=1 on rattled Cu
    atoms_cu = bulk("Cu", "fcc", a=3.62, cubic=True)
    atoms_cu.rattle(0.12, seed=9)
    mf_ef1 = tmp_path / "ef1.meam"
    mf_ef1.write_text(
        "rc = 4.0\ndelr = 0.1\nerose_form = 1\n"
        "attrac(1,1) = 0.15\nrepuls(1,1) = 0.25\n"
    )
    m_ef1 = MEAM(LIBRARY, mf_ef1, ("Cu",), backend="numpy")
    e_ef1, f_ef1 = m_ef1.energy_and_forces(atoms_cu)
    pe1, fl1, _ = run_lammps_single_point(
        cmd,
        atoms_cu,
        f"pair_style meam\npair_coeff * * {LIBRARY} Cu {mf_ef1} Cu",
        specorder=["Cu"],
    )
    assert float(e_ef1) == pytest.approx(pe1, abs=1e-6)
    np.testing.assert_allclose(f_ef1, fl1, atol=1e-5)

    # 2. Short-range ZBL blending on compressed Cu dimer (a* < -1 and < -3).
    for r_sep in (1.20, 1.65, 1.95):
        dimer = Atoms(
            "Cu2",
            positions=[[5.0, 5.0, 5.0], [5.0 + r_sep, 5.0, 5.0]],
            cell=[15.0, 15.0, 15.0],
            pbc=True,
        )
        m_cu = MEAM(LIBRARY, CU, ("Cu",), backend="numpy")
        e_cu, f_cu = m_cu.energy_and_forces(dimer)
        pe_c, fl_c, _ = run_lammps_single_point(
            cmd,
            dimer,
            f"pair_style meam\npair_coeff * * {LIBRARY} Cu {CU} Cu",
            specorder=["Cu"],
        )
        assert float(e_cu) == pytest.approx(pe_c, abs=1e-5, rel=1e-5)
        np.testing.assert_allclose(f_cu, fl_c, atol=1e-4, rtol=1e-4)
