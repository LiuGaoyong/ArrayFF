# 发布与 GitHub Pages 指南

本页说明 ArrayFF 的本地双语文档构建、GitHub Pages 自动部署流程以及版本发布核查清单。

## 本地预览与严格构建

安装文档扩展（`arrayff[docs]`）并在本地执行严格构建或实时预览：

```bash
uv sync --extra docs --no-dev --no-install-project
NO_MKDOCS_2_WARNING=1 uv run --no-sync mkdocs build --strict
NO_MKDOCS_2_WARNING=1 uv run --no-sync mkdocs serve
```

构建产物输出目录：

- 英文默认站点：`site/index.html`
- 简体中文站点：`site/zh/index.html`

## 首次启用 GitHub Pages

1. 在 GitHub 仓库 `LiuGaoyong/ArrayFF` 中打开 **Settings → Pages**。
2. 在 **Build and deployment → Source** 下拉菜单选择 **GitHub Actions**。
3. 在 **Actions → Docs** 中手动点击 **Run workflow** 完成首次部署，或推送版本标签 `vX.Y.Z` / 向 `main` 分支合入 `docs/**` 改动自动触发部署。

## 自动化 CI/CD 触发机制

- **PR 与主分支质量门禁（`pytest.yml`）**：自动执行 `ruff`、`pyright`、快速/慢速与最小依赖测试矩阵，以及 `mkdocs build --strict` 严格文档检查。
- **双语站点部署（`docs.yml`）**：在以下场景自动构建并发布至 `https://liugaoyong.github.io/ArrayFF/`：
  - `main` 分支修改 `docs/**` 或 `mkdocs.yml` 时自动触发；
  - GitHub Release 发布（`release: [published]`）时自动触发；
  - 推送 `v*` 标签触发 `publish.yml` 发布 PyPI 与 GitHub Release 后，通过 `workflow_call` 自动联动部署；
  - 支持随时通过 `workflow_dispatch` 手动部署。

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
   NO_MKDOCS_2_WARNING=1 uv run --extra docs --no-sync mkdocs build --strict
   ```
5. 推送 `vX.Y.Z` 标签后，`publish.yml` 将自动构建 wheel 与 conda 包、发布 PyPI、创建 GitHub Release 并联动刷新双语文档站点。
