---
name: pk-new-case
description: 为 passKit 新增对齐的 Triton / Oracle 算子对并完成空跑与零未知 Op 验收。
---

# `pk-new-case` — 新建算子对规范

## 1. 目录结构与契约
在 `cases/<op>/` 下创建：
- `case.py`：定义 `NAME`、`CONFIG`、`CONFIG_SPACE`、`ASSUMPTIONS`、`TOL`、包含 `dev / sweep / edge / holdout` 四组测试形状的 `SHAPES`，以及 `make_inputs(shape, device)` 与 `reference(inp)`。
- `triton_impl.py`：可移植 `@triton.jit` 实现，暴露 `build_source(cfg, shape)` 与 `launch_compiled(ck, inp, cfg)`。
- `oracle/<backend>.py`（或 `<backend>.ttgir`）：专家对照实现，每一项关键手工优化用 `FEATURES` 字典中的布尔/整型开关控制（支持 `knockout` 消融）。

## 2. 验收命令
```bash
pk check <op> --identity --cut-all
pk verify <op>
pk diff <op>
```
- 两侧数值对拍必须通过，`identity.passed` 为 `true`，且所有已接入后端的 `opaque_ops` 为空列表 `[]`。
