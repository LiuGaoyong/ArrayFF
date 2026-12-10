"""Tests for external potentials and the NequIP adapter (ASE + Torch)."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT as AseEMT

from arrayff.core.exceptions import MissingBackendError
from arrayff.core.optional import is_available
from arrayff.interfaces.ase import ArrayFFCalculator
from arrayff.models import LennardJones
from arrayff.models.external import ExternalASEPotential, NequIP, NequIPTorch
from arrayff.models.registry import build_potential

torch = pytest.importorskip("torch")


class _StubNequIPNet(torch.nn.Module):
    """Minimal differentiable ``AtomicDataDict`` module (harmonic pair sum).

    Implements the exact NequIP input/output contract without requiring the
    optional ``nequip`` package, so unit tests verify energy, forces, stress,
    batching, composites and parameter gradients deterministically.
    """

    def __init__(self, r_max: float = 4.5, r0: float = 2.4, k: float = 0.5):
        super().__init__()
        self.r_max = float(r_max)
        self.log_k = torch.nn.Parameter(
            torch.tensor(np.log(k), dtype=torch.float64)
        )
        self.r0 = torch.nn.Parameter(torch.tensor(r0, dtype=torch.float64))
        self.bias = torch.nn.Parameter(torch.tensor(-0.2, dtype=torch.float64))

    def forward(self, data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        pos = data["pos"]
        edge_index = data["edge_index"]
        edge_shift = data["edge_cell_shift"]
        cell = data["cell"]
        batch = data["batch"]
        n_graphs = int(cell.shape[0])

        senders, receivers = edge_index[0], edge_index[1]
        edge_batch = batch[senders]
        shift_vec = torch.einsum("ei,eij->ej", edge_shift, cell[edge_batch])
        vec = pos[receivers] - pos[senders] + shift_vec
        r = torch.linalg.norm(vec, dim=-1)
        inside = (r > 0.0) & (r < self.r_max)
        r_safe = torch.where(inside, r, torch.full_like(r, self.r_max))
        smooth = torch.clamp(1.0 - r_safe / self.r_max, min=0.0) ** 3
        k = torch.exp(self.log_k)
        pair_e = torch.where(
            inside,
            0.25 * k * (r_safe - self.r0) ** 2 * smooth,
            torch.zeros_like(r),
        )

        atomic_e = torch.full(
            (pos.shape[0],), 0.0, dtype=pos.dtype, device=pos.device
        )
        atomic_e = atomic_e.scatter_add(0, senders, pair_e) + self.bias
        total_e = torch.zeros(
            n_graphs, dtype=pos.dtype, device=pos.device
        ).scatter_add(0, batch, atomic_e)
        return {"atomic_energy": atomic_e, "total_energy": total_e}


def _si_crystal(seed: int = 0) -> Atoms:
    atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    atoms.rattle(0.08, seed=seed)
    return atoms


def test_nequip_forces_and_stress_match_finite_differences():
    atoms = _si_crystal(seed=1)
    pot = NequIP(_StubNequIPNet(), r_max=4.5, species=[14])
    res = pot.evaluate(
        atoms, properties=("energy", "forces", "stress", "energies")
    )
    assert res["energy"] == pytest.approx(
        float(np.sum(res["energies"])), rel=1e-12
    )

    # Finite-difference forces
    step = 1e-5
    forces = res["forces"]
    fd_forces = np.zeros_like(forces)
    for i in range(2):
        for axis in range(3):
            moved = atoms.copy()
            moved.positions[i, axis] += step
            e_plus = pot.energy(moved)
            moved.positions[i, axis] -= 2 * step
            e_minus = pot.energy(moved)
            fd_forces[i, axis] = -(e_plus - e_minus) / (2 * step)
    np.testing.assert_allclose(forces[:2], fd_forces[:2], atol=1e-6)

    # Finite-difference stress
    stress = res["stress"]
    eps = 1e-5
    vol = atoms.get_volume()
    fd_stress = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            strain = np.zeros((3, 3))
            strain[i, j] += 0.5 * eps
            strain[j, i] += 0.5 * eps
            plus = atoms.copy()
            plus.set_cell(
                atoms.cell.array @ (np.eye(3) + strain), scale_atoms=True
            )
            minus = atoms.copy()
            minus.set_cell(
                atoms.cell.array @ (np.eye(3) - strain), scale_atoms=True
            )
            fd_stress[i, j] = (pot.energy(plus) - pot.energy(minus)) / (
                2 * eps * vol
            )
    np.testing.assert_allclose(stress, fd_stress, atol=1e-5)


def test_nequip_ase_calculator_and_registry():
    atoms = _si_crystal(seed=2)
    net = _StubNequIPNet()
    pot = build_potential("nequip", model=net, r_max=4.5, species=[14])
    ref = pot.evaluate(atoms, properties=("energy", "forces", "stress"))

    atoms.calc = ArrayFFCalculator("nequip", model=net, r_max=4.5, species=[14])
    assert atoms.get_potential_energy() == pytest.approx(
        ref["energy"], rel=1e-12
    )
    np.testing.assert_allclose(atoms.get_forces(), ref["forces"], atol=1e-10)
    assert atoms.get_stress().shape == (6,)


def test_nequip_torch_model_and_composite_gradients():
    from arrayff.interfaces.torch import TorchModel

    frames = [_si_crystal(seed=3), _si_crystal(seed=4)]
    model = TorchModel(
        "nequip+qeq",
        species=[14],
        nequip={"model": _StubNequIPNet(), "r_max": 4.5},
        qeq={"chi": {14: 4.5}, "J": {14: 6.0}, "kernel": "gaussian"},
    )
    model.cache_structures(len(frames))
    out = model(frames, forces=True, stress=True)
    assert out["energy"].shape == (2,)
    assert out["forces"].shape == (sum(len(a) for a in frames), 3)
    assert out["stress"].shape == (2, 3, 3)

    loss = out["energy"].sum() + (out["forces"] ** 2).mean()
    loss.backward()
    nequip_comp = model.component("nequip")
    assert isinstance(nequip_comp, NequIPTorch)
    for param in nequip_comp.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()

    # Check ASE export from TorchModel
    calc = model.to_calculator()
    probe = frames[0].copy()
    probe.calc = calc
    assert np.isfinite(probe.get_potential_energy())


def test_nequip_missing_package_raises_clear_error():
    if is_available("nequip"):
        pytest.skip("nequip is installed in this environment")
    with pytest.raises(MissingBackendError, match="nequip"):
        NequIP({"r_max": 4.0, "chemical_symbols": ["Si"]})


def test_external_ase_potential_and_composite():
    cu = bulk("Cu", "fcc", a=3.6, cubic=True)
    cu.rattle(0.05, seed=5)
    ext = ExternalASEPotential(AseEMT())
    e_ext, f_ext = ext.energy_and_forces(cu)

    ref = cu.copy()
    ref.calc = AseEMT()
    assert e_ext == pytest.approx(ref.get_potential_energy(), rel=1e-12)
    np.testing.assert_allclose(f_ext, ref.get_forces(), atol=1e-10)

    lj = LennardJones(sigma=2.3, epsilon=0.05, cutoff=5.0)
    combo = ext + lj
    assert combo.energy(cu) == pytest.approx(e_ext + lj.energy(cu), rel=1e-12)
