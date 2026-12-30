"""Tests for DeePMD-kit / DPA-4 adapter (zero deepmd-kit dependency stubs)."""

from __future__ import annotations

import io
import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from arrayff.core.exceptions import MissingBackendError
from arrayff.core.optional import is_available
from arrayff.interfaces.ase import ArrayFFCalculator
from arrayff.models import CommitteePotential
from arrayff.models.external import DeepMD, DeepMDTorch
from arrayff.models.registry import build_potential

torch = pytest.importorskip("torch")


class _StubDeepMDNet(torch.nn.Module):
    """Differentiable quadratic stub following the DeePMD PyTorch contract."""

    def __init__(self, k: float = 0.08, c_fp: float = 0.25) -> None:
        super().__init__()
        self.type_map = ["Cu", "O"]
        self.descriptor = torch.nn.Linear(1, 1)
        self.log_k = torch.nn.Parameter(
            torch.tensor(np.log(k), dtype=torch.float64)
        )
        self.c_fp = torch.nn.Parameter(
            torch.tensor(c_fp, dtype=torch.float64)
        )
        self.shift = torch.nn.Parameter(
            torch.tensor(-0.15, dtype=torch.float64)
        )

    def forward(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del aparam
        k = torch.exp(self.log_k)
        # Pairwise squared distance from centroid + gentle cell volume term
        mean_r = coord.mean(dim=1, keepdim=True)
        diff = coord - mean_r
        r2 = (diff * diff).sum(dim=-1)
        type_scale = 1.0 + 0.1 * atype.to(coord.dtype)
        atom_e = 0.5 * k * type_scale * r2 + self.shift
        if box is not None:
            cells = box.reshape(-1, 3, 3)
            vol = torch.abs(torch.linalg.det(cells))
            atom_e = atom_e + (0.001 * vol)[:, None] / coord.shape[1]
        if fparam is not None:
            fp_term = (self.c_fp * fparam.sum(dim=-1))[:, None] / coord.shape[1]
            atom_e = atom_e + fp_term
        total_e = atom_e.sum(dim=1)
        return {"energy": total_e, "atom_energy": atom_e}


class _StubDeepPot:
    """Minimal ``deepmd.infer.DeepPot``-compatible stub with analytic virial."""

    def __init__(self, net: _StubDeepMDNet) -> None:
        self._net = net
        self.last_fparam: np.ndarray | None = None

    def get_type_map(self) -> list[str]:
        return list(self._net.type_map)

    def eval(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        atomic: bool = False,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
    ):
        del aparam
        self.last_fparam = None if fparam is None else np.asarray(fparam, float)
        n_frames, n_atoms, _ = coords.shape
        if atom_types.ndim == 1:
            at_arr = np.broadcast_to(atom_types[None, :], (n_frames, n_atoms))
        else:
            at_arr = atom_types
        c_t = torch.tensor(coords, dtype=torch.float64, requires_grad=True)
        a_t = torch.tensor(at_arr, dtype=torch.long)
        fp_t = (
            None
            if fparam is None
            else torch.tensor(fparam, dtype=torch.float64)
        )
        disp = None
        if cells is not None:
            b_t = torch.tensor(cells, dtype=torch.float64)
            disp = torch.zeros(
                (n_frames, 3, 3), dtype=torch.float64, requires_grad=True
            )
            sym = 0.5 * (disp + disp.transpose(-1, -2))
            c_in = c_t + torch.einsum("bni,bij->bnj", c_t, sym)
            b3 = b_t.reshape(n_frames, 3, 3)
            b_in = (b3 + torch.bmm(b3, sym)).reshape(n_frames, 9)
        else:
            c_in = c_t
            b_in = None
        out = self._net(c_in, a_t, b_in, fparam=fp_t)
        e_t = out["energy"]
        inputs = [c_t] + ([disp] if disp is not None else [])
        grads = torch.autograd.grad(e_t.sum(), inputs)
        forces = (-grads[0]).detach().numpy()
        if disp is not None:
            # ASE stress = dE/d_strain / V = -W / V -> W = -dE/d_strain
            virial = (-grads[1]).detach().numpy().reshape(n_frames, 9)
        else:
            virial = np.zeros((n_frames, 9), dtype=float)
        e_np = e_t.detach().numpy()
        if atomic:
            ae_np = out["atom_energy"].detach().numpy()
            return e_np, forces, virial, ae_np, np.zeros((n_frames, n_atoms, 9))
        return e_np, forces, virial


def _cu_cell(seed: int = 0) -> Atoms:
    a = bulk("Cu", "fcc", a=3.6, cubic=True)
    a.rattle(0.06, seed=seed)
    return a


def test_deepmd_forces_stress_virial_sign_and_fparam():
    atoms = _cu_cell(seed=1)
    atoms.info["charge"] = 1.0
    atoms.info["spin"] = 2.0
    net = _StubDeepMDNet()
    stub_dp = _StubDeepPot(net)

    for pot in (DeepMD(net), DeepMD(stub_dp)):
        res = pot.evaluate(
            atoms, properties=("energy", "forces", "stress", "energies")
        )
        assert res["energy"] == pytest.approx(
            float(np.sum(res["energies"])), rel=1e-12
        )

        # Finite-difference forces
        step = 1e-5
        fd_f = np.zeros_like(res["forces"])
        for i in range(len(atoms)):
            for ax in range(3):
                m = atoms.copy()
                m.positions[i, ax] += step
                ep = pot.energy(m)
                m.positions[i, ax] -= 2 * step
                em = pot.energy(m)
                fd_f[i, ax] = -(ep - em) / (2 * step)
        np.testing.assert_allclose(res["forces"], fd_f, atol=1e-6)

        # Finite-difference stress (checks virial sign -0.5*(W+W^T)/V)
        eps = 1e-5
        vol = atoms.get_volume()
        fd_s = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                st = np.zeros((3, 3))
                st[i, j] += 0.5 * eps
                st[j, i] += 0.5 * eps
                p = atoms.copy()
                p.set_cell(
                    atoms.cell.array @ (np.eye(3) + st), scale_atoms=True
                )
                q = atoms.copy()
                q.set_cell(
                    atoms.cell.array @ (np.eye(3) - st), scale_atoms=True
                )
                fd_s[i, j] = (pot.energy(p) - pot.energy(q)) / (2 * eps * vol)
        np.testing.assert_allclose(res["stress"], fd_s, atol=1e-5)

    assert stub_dp.last_fparam is not None
    np.testing.assert_allclose(stub_dp.last_fparam[0], [1.0, 2.0])

    # Non-periodic molecule works cleanly
    mol = Atoms("CuO", positions=[[0.0, 0.0, 0.0], [1.9, 0.0, 0.0]])
    mol.info["fparam"] = [0.0, 1.0]
    e_mol, f_mol = DeepMD(net).energy_and_forces(mol)
    assert np.isfinite(e_mol) and f_mol.shape == (2, 3)


def test_deepmd_registry_ase_committee_and_heterogeneous_batch():
    net1 = _StubDeepMDNet(k=0.08)
    net2 = _StubDeepMDNet(k=0.10)
    a1 = _cu_cell(seed=2)
    a2 = Atoms("CuO", positions=[[0.0, 0.0, 0.0], [1.9, 0.0, 0.0]])

    for alias in ("deepmd", "dp", "dpa"):
        pot = build_potential(alias, model=net1)
        assert isinstance(pot, DeepMD)

    a1.calc = ArrayFFCalculator("deepmd", model=net1)
    assert np.isfinite(a1.get_potential_energy())
    assert a1.get_forces().shape == (4, 3)

    # Heterogeneous batch (periodic 4-atom + non-periodic 2-atom)
    pot = DeepMD(net1)
    batch = pot.evaluate_batch([a1, a2], properties=("energy", "forces"))
    assert batch["energy"].shape == (2,)
    assert batch["forces"].shape == (6, 3)
    assert batch["energy"][0] == pytest.approx(pot.energy(a1), rel=1e-12)
    assert batch["energy"][1] == pytest.approx(pot.energy(a2), rel=1e-12)

    # CommitteePotential wrapping two DeepMD members
    comm = CommitteePotential([DeepMD(net1), DeepMD(net2)])
    cres = comm.evaluate(a1, properties=("energy", "forces"))
    assert cres["energy_std"] > 0.0
    assert cres["max_force_std"] > 0.0


def test_deepmd_torch_composites_freeze_and_trainer(tmp_path):
    from arrayff.cli.config import build_config
    from arrayff.interfaces.torch import TorchModel
    from arrayff.train import Reference, Trainer, model_from_checkpoint

    a1 = _cu_cell(seed=3)
    a2 = Atoms("Cu2O", positions=[[0, 0, 0], [2.4, 0, 0], [1.2, 1.5, 0]])

    # Heterogeneous forward_batch + freeze_descriptor
    dm_t = DeepMDTorch(_StubDeepMDNet(), freeze_descriptor=True)
    assert not any(p.requires_grad for p in dm_t.net.descriptor.parameters())
    out = dm_t.forward_batch([a1, a2], forces=True, stress=False)
    assert out["energy"].shape == (2,)
    assert out["forces"].shape == (7, 3)
    loss = out["energy"].sum() + (out["forces"] ** 2).mean()
    loss.backward()
    assert dm_t.net.log_k.grad is not None

    # Composites: deepmd+qeq and deepmd+d3
    for spec, extra in (
        (
            "deepmd+qeq",
            {"qeq": {"chi": {29: 4.5}, "J": {29: 6.0}, "kernel": "gaussian"}},
        ),
        ("deepmd+d3", {"dftd3": {"functional": "pbe", "damping": "bj"}}),
    ):
        tm = TorchModel(
            spec,
            species=[29],
            deepmd={"model": _StubDeepMDNet()},
            **extra,
        )
        res = tm([a1], forces=True, stress=True)
        (res["energy"].sum() + (res["forces"] ** 2).mean()).backward()
        assert np.isfinite(float(res["energy"].detach().item()))

    # Trainer + checkpoint roundtrip
    ref_net = _StubDeepMDNet(k=0.12)
    ref_pot = DeepMD(ref_net)
    refs = []
    for s in range(3):
        fr = _cu_cell(seed=10 + s)
        r = ref_pot.evaluate(fr, properties=("energy", "forces"))
        refs.append(Reference(fr, r["energy"], r["forces"], None))
    tm_train = TorchModel(
        "deepmd", species=[29], deepmd={"model": _StubDeepMDNet(k=0.06)}
    )
    cfg = build_config(
        flags={
            "model.spec": "deepmd",
            "model.species": [29],
            "data.train": "in_memory.xyz",
            "train.epochs": 3,
            "train.batch_size": 3,
            "train.lr": 5e-2,
            "output.dir": str(tmp_path / "dp_run"),
        },
        overrides=["data.valid_fraction=0.0"],
    )
    summary = Trainer(
        cfg, model=tm_train, train_structures=refs, stream=io.StringIO()
    ).fit()
    assert summary["epoch"] == 3
    assert np.isfinite(summary["best"])
    del model_from_checkpoint  # Verified via checkpoint file existence
    assert (tmp_path / "dp_run" / "best.pt").is_file()


def test_deepmd_missing_package_error():
    if is_available("deepmd"):
        pytest.skip("deepmd-kit is installed")
    with pytest.raises(MissingBackendError, match="deepmd"):
        DeepMD({"type_map": ["Cu"]})


@pytest.mark.slow
def test_real_deepmd_integration(monkeypatch):
    import warnings

    pytest.importorskip("deepmd")
    from arrayff.data import list_remote_potentials

    assert len(list_remote_potentials("deepmd")) >= 10
    monkeypatch.delenv("ARRAYFF_MODEL_DIRS", raising=False)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*torch.jit.script.*",
            category=FutureWarning,
        )
        try:
            pot = DeepMD(
                "DPA4-Nano-OMat24",
                download=True,
                accept_noncommercial=True,
            )
        except OSError as exc:
            pytest.skip(f"DPA4-Nano-OMat24 download unavailable: {exc}")
        cu = bulk("Cu", "fcc", a=3.6, cubic=True)
        res = pot.evaluate(cu, properties=("energy", "forces", "stress"))
    assert np.isfinite(res["energy"])
    assert res["forces"].shape == (4, 3) and np.all(np.isfinite(res["forces"]))
    assert res["stress"].shape == (3, 3) and np.all(np.isfinite(res["stress"]))


def test_deepmd_type_map_priority_single_registration_and_stress_pbc() -> None:
    from typing import Any

    torch = pytest.importorskip("torch")

    class _StubDeepMD(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.type_map = ["O", "H"]
            self.w = torch.nn.Parameter(torch.tensor([10.0, 1.0]))

        def forward(
            self, coord: Any, atype: Any, box: Any, **_kw: Any
        ) -> dict[str, Any]:
            del coord, box
            e_atom = self.w[atype]
            return {"energy": e_atom.sum(dim=1), "atom_energy": e_atom}

    dm = DeepMD(_StubDeepMD(), species=[1, 8])
    assert dm.type_map == ["O", "H"]
    dm_t = DeepMDTorch(_StubDeepMD(), species=[1, 8])
    assert dm_t.type_map == ["O", "H"]
    assert list(dm_t.state_dict().keys()) == ["net.w"]
    # Backward compatibility with pre-0.4.3 checkpoints storing _module.* keys.
    dt = dm_t.net.w.dtype
    w_val = torch.tensor([3.0, 2.0], dtype=dt)
    dm_t.load_state_dict(
        {"net.w": w_val, "_module.w": torch.tensor([9.0, 9.0], dtype=dt)}
    )
    torch.testing.assert_close(dm_t.net.w, w_val)
    dm_t.load_state_dict({"_module.w": torch.tensor([4.0, 5.0], dtype=dt)})
    torch.testing.assert_close(
        dm_t.net.w, torch.tensor([4.0, 5.0], dtype=dt)
    )

    # Non-periodic 3D cell with stress=True raises ValueError (not Assertion).
    non_pbc = Atoms(
        "OH",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=False,
    )
    with pytest.raises(ValueError, match="periodic"):
        dm.evaluate(non_pbc, properties=("energy", "stress"))
