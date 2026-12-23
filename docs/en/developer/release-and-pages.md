# Release & GitHub Pages Guide

This guide documents how ArrayFF releases packages to PyPI / conda-forge and
publishes this bilingual documentation site to GitHub Pages.

## Local Documentation Preview & Strict Build

Install the documentation toolchain (`arrayff[docs]`) and build or serve
locally:

```bash
uv sync --extra docs --no-dev --no-install-project
NO_MKDOCS_2_WARNING=1 uv run --no-sync mkdocs build --strict
NO_MKDOCS_2_WARNING=1 uv run --no-sync mkdocs serve
```

To verify a strict build without modifying your local `.venv`:

```bash
NO_MKDOCS_2_WARNING=1 uv run --isolated --extra docs --no-dev mkdocs build --strict
```

The built static site outputs:

- English (default): `site/index.html`
- Simplified Chinese: `site/zh/index.html`

!!! tip "Bilingual Symmetry Rule"
    Whenever you add or rename a page under `docs/en/`, create the matching
    Simplified Chinese page under `docs/zh/` and add its title translation to
    `plugins.i18n.languages[zh].nav_translations` in `mkdocs.yml`.

## Enabling GitHub Pages (One-Time Repository Setup)

1. Open **Settings → Pages** in `LiuGaoyong/ArrayFF`.
2. Under **Build and deployment → Source**, select **GitHub Actions**.
3. Trigger `.github/workflows/docs.yml` manually via **Actions → Docs → Run
   workflow**, or push a release tag `vX.Y.Z` (or edit `docs/**` / `mkdocs.yml`
   on `main`).

## Automated CI/CD Triggers

- **Code quality & tests (`pytest.yml`)**: runs `ruff`, `uv lock --check`,
  `pyright`, fast (`3.12`/`3.13`), slow, and minimal hard-dependency tests on
  PRs and pushes to `main` (skipping docs-only edits via `paths-ignore`), and
  is reused by `publish.yml` via `workflow_call` to gate every tag release.
- **Documentation build & deploy (`docs.yml`)**:
  - Validates `mkdocs build --strict` on PRs touching `docs/**`, `mkdocs.yml`,
    `src/arrayff/**/*.py`, `pyproject.toml`, or `.github/workflows/docs.yml`
    (build only, no deployment);
  - Builds and deploys `https://liugaoyong.github.io/ArrayFF/` on pushes to
    `main` touching those paths, every `v*` tag push, manual `release:
    [published]`, or `workflow_dispatch`.
- **Releases (`publish.yml`)**: runs on `v*` tag pushes (and `workflow_dispatch`
  dry-run builds); verifies tag/version parity against `pyproject.toml`, gates
  on `pytest.yml`, builds wheel/sdist/conda artifacts, publishes to PyPI, and
  creates/updates the GitHub Release (marking PEP 440 pre-releases
  automatically).

## Release Checklist

1. Bump `[project].version` in `pyproject.toml`.
2. Refresh lockfiles pinned to official PyPI:
   ```bash
   UV_DEFAULT_INDEX=https://pypi.org/simple uv lock
   pixi lock
   UV_DEFAULT_INDEX=https://pypi.org/simple uv lock --check
   pixi lock --check
   ```
3. Update `CHANGELOG.md` (verifying previous versions and dates against
   `https://pypi.org/pypi/arrayff/json`).
4. Verify locally:
   ```bash
   .venv/bin/ruff check src
   .venv/bin/pyright
   .venv/bin/python -m pytest src/tests -n 8 -m "not slow"
   .venv/bin/python -m pytest src/tests -n 8 -m slow
   NO_MKDOCS_2_WARNING=1 uv run --isolated --extra docs --no-dev mkdocs build --strict
   ```
5. Tag and push `vX.Y.Z` — `publish.yml` gates on `pytest.yml` + `check_tag`,
   builds wheels/conda packages, publishes to PyPI, and creates the GitHub
   Release, while `docs.yml` refreshes GitHub Pages independently on the tag.
