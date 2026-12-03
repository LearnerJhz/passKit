---
name: pk-implement
description: 将已验证出 Δgraft 收益的编译决策沉淀为默认安全、仅依赖编译期信息的 Triton C++ Pass 规则并完成自检（S3）。
---

# `pk-implement` — 规则实现规范（S3）

## 1. 实现原则
1. **优先落点**：改现有 Pass 选择条件/代价打分（A） > 调整默认配置（B） > 新增 Pass（C，至少两例受益再做）。能放在后端私有 Pass 的，不改公共 Pass。
2. **编译期静态白名单（硬红线）**：
   - 允许读取：Tile 形状、`dtype`、`num_warps`、`num_stages`、编码属性、`AxisInfo` 已证明的对齐/连续性、`TargetInfo` 硬件上限。
   - **严禁读取**：运行时动态 `M/N/K`、未证明的指针 16B 对齐、具体显卡商业型号。
3. **受控修改与默认关闭**：核心决策代码包裹在 `// PK-DECISION-BEGIN(R00x)` 与 `// PK-DECISION-END` 之间，阈值外置为 Pass Option，开关默认关闭（关闭时与原输出逐字节一致）。

## 2. 提交前自检命令
```bash
pk guard-diff --rule R00x --repo <triton_repo>
pk verify <case> --plan "<注入规格或开关>" --sanitizer
pk corpus --plan "<注入规格或开关>"
```
- 将候选规则及预期跨后端影响面更新至 `knowledge/rules/R00x.yaml`，移交独立上下文执行 `pk-verify`。
