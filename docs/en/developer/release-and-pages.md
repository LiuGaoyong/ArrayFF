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

The built static site outputs:

- English (default): `site/index.html`
- Simplified Chinese: `site/zh/index.html`

## Enabling GitHub Pages (One-Time Repository Setup)

1. Open **Settings → Pages** in `LiuGaoyong/ArrayFF`.
2. Under **Build and deployment → Source**, select **GitHub Actions**.
3. Trigger `.github/workflows/docs.yml` manually via **Actions → Docs → Run
   workflow**, or push a release tag `vX.Y.Z` (or edit `docs/**` / `mkdocs.yml`
   on `main`).

## Automated CI/CD Triggers

- **Pull requests & pushes (`pytest.yml`)**: runs `ruff`, `pyright`, fast and
  slow `pytest` matrices, minimal hard-dependency tests, and `mkdocs build --strict`.
- **Documentation updates (`docs.yml`)**: builds and deploys to
  `https://liugaoyong.github.io/ArrayFF/` on:
  - `push` to `main` touching `docs/**` or `mkdocs.yml`;
  - `release: [published]`;
  - `workflow_call` invoked automatically by `publish.yml` after tag releases;
  - manual `workflow_dispatch`.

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
   NO_MKDOCS_2_WARNING=1 uv run --extra docs --no-sync mkdocs build --strict
   ```
5. Tag and push `vX.Y.Z` — `publish.yml` builds wheels/conda packages, publishes
   to PyPI, creates the GitHub Release, and invokes `docs.yml` to refresh
   GitHub Pages.
