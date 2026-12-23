# 发布与 GitHub Pages 指南

本页说明 ArrayFF 的本地双语文档构建、GitHub Pages 自动部署流程以及版本发布核查清单。

## 本地预览与严格构建

安装文档扩展（`arrayff[docs]`）并在本地执行严格构建或实时预览：

```bash
uv sync --extra docs --no-dev --no-install-project
NO_MKDOCS_2_WARNING=1 uv run --no-sync mkdocs build --strict
NO_MKDOCS_2_WARNING=1 uv run --no-sync mkdocs serve
```

如需在不改动本地 `.venv` 环境的前提下验证严格构建：

```bash
NO_MKDOCS_2_WARNING=1 uv run --isolated --extra docs --no-dev mkdocs build --strict
```

构建产物输出目录：

- 英文默认站点：`site/index.html`
- 简体中文站点：`site/zh/index.html`

!!! tip "中英文双语对称规范"
    在 `docs/en/` 下新增或重命名页面时，请同步在 `docs/zh/` 下维护对应中文页面，并在 `mkdocs.yml` 的 `plugins.i18n.languages[zh].nav_translations` 中补充导航栏译名。

## 首次启用 GitHub Pages

1. 在 GitHub 仓库 `LiuGaoyong/ArrayFF` 中打开 **Settings → Pages**。
2. 在 **Build and deployment → Source** 下拉菜单选择 **GitHub Actions**。
3. 在 **Actions → Docs** 中手动点击 **Run workflow** 完成首次部署，或推送版本标签 `vX.Y.Z` / 向 `main` 分支合入 `docs/**` 改动自动触发部署。

## 自动化 CI/CD 触发机制

- **代码质量与测试门禁（`pytest.yml`）**：在 PR 与推送 `main` 时运行 `ruff`、`uv lock --check`、`pyright`、Python 3.12/3.13 快速矩阵、慢速与最小硬依赖测试（通过 `paths-ignore` 自动跳过纯文档改动），并经由 `workflow_call` 被 `publish.yml` 复用为发版前置硬门禁。
- **双语文档校验与发布（`docs.yml`）**：
  - PR 触及 `docs/**`、`mkdocs.yml`、`src/arrayff/**/*.py`、`pyproject.toml` 或 `.github/workflows/docs.yml` 时执行严格构建校验（仅构建不部署）；
  - 推送 `main`（同路径）、推送任意 `v*` 标签、手动发布 GitHub Release 或手动 `workflow_dispatch` 时自动构建并部署至 `https://liugaoyong.github.io/ArrayFF/`。
- **打包与发版（`publish.yml`）**：仅由 `v*` 标签推送（以及 `workflow_dispatch` 干跑打包校验）触发；先执行 `pytest.yml` 全量门禁与 `check_tag`（校验标签与 `pyproject.toml` 版本号一致），全部通过后再发布 PyPI 并创建/更新 GitHub Release（自动识别 PEP 440 预发布版本）。

## 发版核查清单

1. 在 `pyproject.toml` 中更新 `[project].version`。
2. 固定官方 PyPI 源同步刷新锁文件：
   ```bash
   UV_DEFAULT_INDEX=https://pypi.org/simple uv lock
   pixi lock
   UV_DEFAULT_INDEX=https://pypi.org/simple uv lock --check
   pixi lock --check
   ```
3. 对照 `https://pypi.org/pypi/arrayff/json` 核验并更新 `CHANGELOG.md`。
4. 执行本地全套验证：
   ```bash
   .venv/bin/ruff check src
   .venv/bin/pyright
   .venv/bin/python -m pytest src/tests -n 8 -m "not slow"
   .venv/bin/python -m pytest src/tests -n 8 -m slow
   NO_MKDOCS_2_WARNING=1 uv run --isolated --extra docs --no-dev mkdocs build --strict
   ```
5. 推送 `vX.Y.Z` 标签后，`publish.yml` 将先运行 `pytest.yml` 门禁与 `check_tag` 校验，通过后自动构建 wheel 与 conda 包、发布 PyPI 并创建 GitHub Release；`docs.yml` 同步独立响应标签推送并刷新双语文档站点。
