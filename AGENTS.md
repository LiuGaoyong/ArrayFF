# AGENTS.md

Guide for code agents and contributors. Every command here is run from the
repository root.

## Environment

- Python 3.12 (3.13 is also tested in CI).
- `uv sync` creates `.venv` with the dev group (ruff, pytest, pyright, ...).
  Optional backends are extras: `uv pip install -e ".[torch,jax,autograd]"`.
- Always use the venv tools: `.venv/bin/python`, `.venv/bin/ruff`,
  `.venv/bin/pyright`.

## Required checks

```bash
.venv/bin/ruff check src                    # line length 80
.venv/bin/pyright                           # must report 0 errors
.venv/bin/python -m pytest src/tests -n 8 -m "not slow"
.venv/bin/python -m pytest src/tests -n 8 -m slow
```

The full suite runs in well under a minute with `-n 8`. `addopts` sets
`--maxfail=1`; pass `--maxfail=50 -rfs` to see every failure and skip.

## Architecture

| Package | Responsibility |
| --- | --- |
| `arrayff.core` | `do` dispatch (NumPy / autograd built in, torch / JAX through autoray), `ad` transforms, `jit`, `System`, B-splines, switching functions |
| `arrayff.data` | Bundled potential parameter files (11 families) and lookup helpers (`resolve_potential`, `list_potentials`) |
| `arrayff.neighbors` | pair tables (edge list or padded), mixed-PBC `MICKDTree` / `displacements_mic`, triplets / quadruplets, `NeighborCache` (Verlet skin) |
| `arrayff.models` | potentials, charge models, the registry (`"lj+qeq"` specs), composites, the `XxxTorch` modules |
| `arrayff.engine` | `Evaluator`: analytic vs autodiff split, compilation, strain stress |
| `arrayff.io` | file readers and writers, `export(model, path)` |
| `arrayff.interfaces` | `ArrayFFCalculator` (ASE), `TorchModel` |
| `arrayff.train` | training engine (`Trainer`, EMA, LR schedulers, loss schedules, checkpointing) |
| `arrayff.mc` | Monte Carlo samplers and moves |
| `arrayff.optimize` | ASE optimization, NEB, dimer and vibration helpers (`call_optimization`, `call_neb`, `call_dimer`, `call_vib`) |
| `arrayff.parallel` | Multi-backend parallel executors (`serial`, `thread`, `multiprocessing`, `joblib`, optional `ray`, `dask`, `dask-mpi`, `mpi`), persistent worker pools, broadcast handles, streaming reorderers, thread pinning and POSIX shared memory |
| `arrayff.cli` | `arrayff train` / `eval` / `export` / `mc` |

A model is a `Potential` implementing the kernel interface:

- `element_parameters(elements)`: backend arrays of the parameters;
- `per_atom_energy(system, nbrs, params)` and/or
  `total_energy(system, nbrs, params)` (shape `(B,)`);
- optional `analytic(system, nbrs, params, want)` returning closed-form
  `energy`, `forces`, `stress`, `energies`, `charges`;
- `capabilities` (`Capabilities`) says which of these exist.

`Potential.evaluate` builds `(system, nbrs, params)` with `_context` and
hands them to the `Evaluator`; it differentiates `total_energy` for whatever
`analytic` does not provide.

## Rules

- Kernels (`total_energy`, `per_atom_energy`, `analytic` and the helpers
  listed in `src/tests/test_purity.py`) call array functions only through
  `do(...)`, never `np.` / `torch.` directly. `test_purity` checks this.
  Move numpy-only work into a separately named helper.
- pytest turns every warning into an error. Call `.detach()` before
  `float()` on a tensor that requires grad.
- Every new model needs an external reference (LAMMPS or ASE) or a
  finite-difference test of forces and stress.
- Name test files and test functions after the module or behavior under test;
  do not include specific version numbers (e.g. `v042`) or words like
  `regression`/`regressions` in test file or function names.
- Tests that need LAMMPS (`lmp_serial`, potentials under
  `/opt/homebrew/share/lammps/potentials`) skip when it is missing and are
  listed in `_LAMMPS` in `src/tests/conftest.py` so they are marked `slow`.
- Do not commit, push or rewrite git history unless the user explicitly
  asks for it.
- `NeighborCache` (`src/arrayff/neighbors/cache.py`) has two guarantees
  that other caches rely on; keep both when changing it:
  - a table is reused only while every atom has moved at most `skin / 2`
    from the positions it was built (or last wrap-fixed) at. MEAM prunes
    triplets with the skin as margin (`_prune_triplets` in
    `models/meam/meam.py`), so a reused table must never outlive that;
  - `version` is incremented on every rebuild, every in-place wrap fix
    and every memo miss. PQEq (`_shell_pairs` in
    `models/electrostatics/pqeq.py`) and `CompositePotential` key their
    derived tables on it.
  `CompositePotential` shares one table across components, so it reuses
  it within the smallest component skin.
- Reply to the user in Chinese (简体中文) by default.
- README.md describes only what is implemented and tested. Known limits go
  to its "Limitations" section; do not document plans.
- Keep `CHANGELOG.md` synchronized with PyPI releases: link every release
  entry to its PyPI page (`https://pypi.org/project/arrayff/<version>/`) and
  GitHub tag, keep `pyproject.toml`'s `[project.urls].Changelog` pointing to
  `CHANGELOG.md`, and mark upcoming versions (e.g. `0.5.0`) as unreleased
  until published to PyPI.
- Whenever the package version (or dependencies) in `pyproject.toml` is
  updated, always run both `uv lock` and `pixi lock` from the repository root
  to keep `uv.lock` and `pixi.lock` up to date.

## Adding a model

1. Implement `Xxx(Potential)` under `src/arrayff/models/<name>/`.
2. Add an `Entry` to `_BUILTINS` in `src/arrayff/models/registry.py`
   (target class path, optional `torch=` module, `kind="charge"` for charge
   models).
3. For a trainable module, subclass `XxxTorch(Xxx, TorchPotential)`: call
   `nn.Module.__init__(self)` first, then `Xxx.__init__(..., backend="torch")`,
   register `nn.Parameter`s, override `element_parameters` to return them
   (log-parametrise values that must stay positive), and finish with
   `self._init_placement(dtype, device)`. Copy NumPy arrays into parameters
   (`np.array`, not `np.asarray`) so in-place optimizer steps cannot write
   back into the source data. Add `as_parameters()` and an `export` branch
   when the parameters map to a file format.
4. Tests go in `src/tests/test_<name>.py`: reference comparison, forces and
   stress against finite differences, backends against NumPy (`[jax]`
   parametrisations are marked slow automatically), and for torch modules
   parameter gradients against finite differences.
