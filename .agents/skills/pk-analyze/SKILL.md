---
name: pk-analyze
description: 对 Triton/Gluon 算子对执行 S0 分流、S1 指纹对比与逆向追责、S2 注入与消融归因。
---

# `pk-analyze` — 分流、定位与归因（S0–S2）

## 1. S0 分流
```bash
pk check <case> --identity
pk bench <case> --mode vs-oracle
```
- 若 `significant: false`（`|\Delta| <= max(3%, 2*eps_aa)` 或 95% CI 跨 0）：判定为 **`covered`**（编译器已追平），直接结案，不改 Pass。
- 若存在显著差距：先尝试调整 Triton 配置（Tile / `num_warps` / `num_stages`）；调参即追平则归为 **`config`**，否则进入 S1。

## 2. S1 差异定位与责任 Pass 追责
```bash
pk trace <case> --side both
pk diff <exp_id>
pk pass-sweep <case>
pk blame <exp_id> --field <差异字段1> <差异字段2>
```
- 只读 `pk diff` 的归一化指纹差异表（布局已统一转成 $\mathbb{F}_2$ `LinearLayout`），不要通读几百行原始 TTGIR。
- `pk pass-sweep` 中敲除后显著变快的可选 Pass 直接列为头号假设。
- 根据 `pk blame` 标注根因：① 责任 Pass 未触发/选错；② 前序做对但被后序 Pass（`overwritten_at`）覆盖；③ 表达力缺口；④ `AxisInfo` 对齐/连续性未证出。

## 3. S2 注入（Δgraft）与消融（Δknockout）
```bash
pk bench <case> --mode graft --plan "drop=prefetch"
pk bench <case> --mode knockout --features SWIZZLE=false
```
- 仅 `graft` 实测变快代表可交付收益；`knockout` 仅衡量理论上限。
- **红线**：涉及异步拷贝或流水的差异（D3）只允许通过丢弃 Pass 或上游属性干预，禁止手改流水化后的 `async_wait` 或缓冲槽下标。
