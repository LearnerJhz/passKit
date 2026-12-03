---
name: pk-verify
description: 在独立全新上下文中对候选编译规则执行 S4 门禁审查（数值边界、资源退化、并发检查与跨后端影响面）。
---

# `pk-verify` — 独立审查门禁（S4）

> 必须在全新上下文执行，不依赖实现方的主观推导，只依据确定性门禁结果与规则卡片声明判定通过或打回。

## 必须执行的门禁
```bash
pk guard-diff --rule <R00x> --repo <triton_repo>
pk verify <case> --plan "<规格>" --sanitizer
pk corpus --plan "<规格>"
pk replay <exp_id>
```

## 放行标准
1. **修改边界**：`pk guard-diff` `passed: true`，无越界改动。
2. **全集数值与资源**：`dev / sweep / edge / holdout` 全套数值通过（含短循环、缓冲回绕、非 2 次幂尾块）；共享内存未超 `target_spec.yaml` 上限，寄存器 Spill 无退化。
3. **并发安全**：后端支持并发检查器时 `sanitizer.passed: true`；无并发检查器的平台需在卡片中明确标注 `pending sanitizer/HW`。
4. **跨后端影响面**：`pk corpus` 在所有已注册后端上的变化集合与规则卡片 `expected_blast_radius` 一致，公共 Pass 无意外波及。
