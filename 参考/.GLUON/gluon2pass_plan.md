# Gluon → Triton Pass 提炼：架构与 SOP（v1）

> 目标：从「语义等价的 Triton / Gluon 算子对」中自动找出 `make_ttgir` 的决策缺口，并沉淀为**可在编译期执行、默认安全**的 Pass 规则。
> 本文只定架构和 SOP，不定具体文件接口。

---

## 0. 对 Gemini 方案的评估

整体方法论是对的（先分流 → 再归因 → 再泛化 → 最后验证），但它本质上是一份**给人看的研究流程**，没有回答「Agent 负责什么、工具负责什么」；另外有几处在工程上走不通或代价过高。

| 类别 | 内容 | 处理 |
| :--- | :--- | :--- |
| **直接保留** | Stage 0 双基准分流（固定配置 vs 同等调参预算）、「已覆盖负对照 / 转为调参问题」作为正式出口 | 原样保留，这是防止白做的最关键一道关 |
| | 编译期可见性审查（规则里每个变量都必须有静态 IR 来源，并有保守回退） | 保留，作为规则卡片的必填项 |
| | 四种落点 A/B/C/D（改现有启发式 > 加旋钮 > 新 Pass > 不改） | 保留 |
| | RAW/WAR 同步不变量、短循环和缓冲槽回绕压测、ConSan | 保留 |
| | Identity Replay（先验证重放与直接 JIT 逐字节一致）+ 透传完整 options | 保留，作为工具链的自检 |
| | L1 静态 / L2 汇编 / L3 实测三层证据，严格分开报告 | 保留 |
| **需要修正** | **以「最终 TTGIR 移植」为主要实验手段**：手改流水线之后的 IR 很容易弄坏 async wait 和缓冲槽索引，Agent 尤其容易出错 | 改成**在负责该决策的 Pass 上注入决策**（见 §2.3），让下游标准 Pass 自己生成同步，安全性由构造保证。最终 IR 移植降级为补充手段 |
| | 二分图锚点匹配 | 改成**统一签名约定**：两边 kernel 参数一一对应，锚点直接用「指针参数下标 + 访存角色」作键，基本不需要匹配算法 |
| | 让 Agent 直接读 IR 做 diff | Agent 不读原始 IR 做 diff。由确定性工具产出结构化的**决策指纹**，Agent 只看指纹差异 |
| | 用户只拿到「留出 shape 集」验证 | 不够。改一个 `Coalesce`/`AccelerateMatmul` 启发式会影响**所有 kernel**。必须加**语料库影响面分析**（§2.5） |
| | 纯离线假设 | 本机有 RTX 3050（sm_86），**Ampere 路径可以做 L3 实测**（cp.async / mma_v2 / swizzled smem，Gluon 有 `ampere.async_copy`、`mma_v2`）。AMD 路径只能离线编译到 L2 |
| **需要补充** | 缺口分两类：**启发式缺口**（现有 Pass 能生成目标 IR，只是选错了）vs **表达力缺口**（现有 Pass 根本生成不了） | 分流阶段就要判定，两者成本差一个数量级 |
| | 规则合入后的生命周期 | 规则一律先挂在默认关闭的 knob 后面；有语料库证据后才默认打开 |
| | 跨算子对的规则合并 | 增加 Rule Registry：新算子对优先尝试**复用或扩展已有规则**，避免规则越加越多 |

---

## 1. 设计原则

1. **Agent 只做判断，确定性工作交给工具。** 编译、dump、指纹提取、重放、计时、lit、ConSan 都是工具；Agent 负责提出假设、定位负责的 Pass、写规则、审查泛化是否合理。
2. **决策是比较的基本单位，IR 文本不是。** 比较的对象是「每个锚点上，布局 / smem 编码 / 流水级数 / 缓冲数 / 同步形态各选了什么」。
3. **在负责的 Pass 上注入，不在下游手改。** 实验时强制某个 Pass 做出 Gluon 的选择，后面的 Pass 链和同步生成保持原样。
4. **规则必须能在编译期执行。** 触发条件只能用 shape、dtype、module 属性、AxisInfo 下界、TargetInfo 这些编译期可见的信息。
5. **默认安全。** 新规则先挂在 knob 后、默认关闭 → 跑语料库 → 再默认打开。
6. **Rule of Two。** 同一操作出现第二次再抽成工具，不提前搭大框架。

---

## 2. 架构

```mermaid
flowchart TB
    subgraph K["知识层 Knowledge"]
        PC["Pass Catalog\n每个 make_ttgir Pass 负责哪些决策、\n读哪些属性、有哪些注入点"]
        TS["Target Spec\nwarp 大小 / smem 与 bank / MMA 形状族 / async 能力"]
        RR["Rule Registry\n规则卡片 + 状态"]
        NR["Negative Registry\n已覆盖 / 已拒绝的案例"]
    end

    subgraph H["确定性工具层 Harness（Python CLI，无 LLM）"]
        H1["trace：编译 + 逐 Pass 快照\n(MLIR_ENABLE_DUMP, 两条路径)"]
        H2["fingerprint：TTGIR → 决策指纹\n(布局统一转成 LinearLayout 比较)"]
        H3["inject/replay：在 Pass Pk 注入决策\n+ 跑完剩余 Pass 链 + make_llir"]
        H4["measure：L1 静态 / L2 汇编指标 / L3 计时"]
        H5["verify：数值、边界压测、ConSan、lit"]
        H6["corpus：语料库批量编译\nTTGIR 改动面 + 性能抽检"]
    end

    subgraph A["Agent 层"]
        O["Orchestrator\n调度案例、维护状态机"]
        T["Triage Agent\nS0 分流"]
        AN["Analyst Agent\nS1-S2 定位与归因"]
        CE["Compiler Engineer Agent\nS3 规则实现（隔离工作区）"]
        V["Verifier Agent\nS4 独立对抗审查（全新上下文）"]
    end

    HU(["人工关卡\nG1 立项 / G2 默认打开"])

    O --> T --> AN --> CE --> V
    T & AN & CE & V --> H
    T & AN & CE & V --> K
    V --> HU
    AN -. 提出立项 .-> HU
```

### 2.1 知识层

- **Pass Catalog**（一次性建立，持续更新）：按后端（NVIDIA / AMD / 后续新硬件）列出 `make_ttgir` 的 Pass 序列。每个 Pass 记录：
  - 它决定的**指纹字段**（例如 `Coalesce` → 全局访存布局；`AccelerateMatmul` → dot 编码 / 指令形状；`OptimizeDotOperands` / pipeliner → smem 编码；`AssignLatencies` / `ScheduleLoops` → stage / cluster）。
  - 它读取哪些**已有的提示属性或选项**（例如 `tt.num_stages`、`loop.stage`、`loop.cluster`、latency 属性、pass options）。这些就是现成的注入点。
  - 后面哪些 Pass 可能**覆写**它的决策（例如 `RemoveLayoutConversions`）。
  - 初稿由 Agent 读代码生成，再用快照实测校正：某个字段第一次出现在哪个快照，就归属哪个 Pass。
- **Target Spec**：声明式的硬件参数，迁移到新硬件时只替换这一层。
- **Rule Registry / Negative Registry**：所有结论都要落库，包括负结论。

### 2.2 核心数据对象：决策指纹

由工具从 TTGIR 中提取，结构固定，两条路径都能生成：

| 段 | 内容（按锚点组织） |
| :--- | :--- |
| 锚点 | 全局 load/store（以指针参数下标为键）、dot、reduce、smem 缓冲、主循环 |
| D1 寄存器布局 | 每个锚点的分布式布局（**统一转成 LinearLayout 比较**，避免 blocked 和 linear 写法不同却等价造成误报）、`convert_layout` 数量和位置 |
| D2 共享内存 | 编码（swizzle / padded / linear）、向量宽度、估算 bank conflict、字节数 |
| D3 流水 | 是否 async、缓冲数、stage 分配、wait 计数、prologue 结构 |
| D4 多 warp 协作 | warp_specialize 分区、pingpong 等 |
| D5 地址与调度 | buffer op、标量化基址、sched barrier |
| L2 附加 | 发射的向量指令宽度、寄存器数、spill、实际 smem |

**指纹差异**是 Analyst 唯一的主要输入，原始 IR 只在需要时按锚点切片查看。

### 2.3 核心实验手段：决策注入

对于差异 δ 和它的负责 Pass Pk，取 Pk 执行之前的快照 I(k-1)，**强制 Pk 选择 Gluon 的决策**，然后运行完全相同的后续 Pass 链和 `make_llir`。注入方式按优先级排列：

1. **已有的属性或选项**：例如 `num_stages`、`loop.stage/cluster`、latency 属性、`matrix_instr_nonkdim`、`kpack`。零编译器改动。
2. **布局锚定**：在 I(k-1) 中插入指向目标布局的 `convert_layout`，让 `RemoveLayoutConversions` 向外传播。零编译器改动。
3. **调试 hook**：给 Pass 加一个仅用于实验的强制选项（out-of-tree plugin 或 debug-only option），不进入默认路径。
4. **最终 TTGIR 移植**：只用于「这个形态在后端到底有没有收益」的可行性检查，并且只限不涉及异步或同步的差异。

**Oracle 侧消融直接改 Gluon 源码**，例如把某个 layout 常量换成朴素布局、或把缓冲数改小。Gluon 本身是参数化的，Agent 改源码比改 IR 可靠得多。

两个方向得到两个量：Δknockout（Gluon 去掉某项损失多少）和 Δgraft（Triton 注入某项获得多少）。只有 Δgraft 代表可交付收益；Δknockout 大而 Δgraft 小，说明存在耦合，需要组合注入。

### 2.4 规则卡片（Rule Card）

每条候选规则一张卡片，作为 S3 和 S4 的交付物：

- **负责 Pass**、**落点**（A/B/C/D）、**缺口类型**（启发式 / 表达力）
- **合法性条件**：例如对齐由 AxisInfo 证明、smem 容量不超出 Target Spec 限制
- **决策函数**：输入是 Pk 的输入 IR，输出是要做的选择
- **收益条件**（cost model）及**保守回退**
- **触发变量来源表**：每个变量对应哪个静态来源
- **knob 名称**（默认关闭）
- **证据**：来源案例、Δgraft、语料库影响面、留出集最差退化
- **状态**：`candidate → gated → corpus-validated → default-on`，或 `rejected`

### 2.5 语料库影响面分析

- **语料库来源**：`python/tutorials`、`python/test/unit` 里可编译的 kernel、`triton_kernels`、所有已入组的 Triton 算子（包括负对照）。
- **离线**：对整个语料库编译 knob 关 / 开两版，统计**有多少 kernel 的 TTGIR 发生变化**，并对变化的 kernel 输出指纹差异。改动面远超预期的规则，说明触发条件写宽了。
- **在线**：对变化的 kernel 抽样做 L3 计时，报告最差退化。

---

## 3. 单个算子对的 SOP

状态机：`S0 → S1 → S2 → [G1 人工立项] → S3 → S4 → [G2 人工批准默认打开]`。任何阶段都可以带结论退出到 Negative Registry。

### S0 入组与分流（Triage Agent）
- **输入**：Triton 算子、Gluon 算子、shape 集、目标后端。
- **约定检查**：两边**参数签名一一对应**（锚点键由此确定）；dtype、累加精度、mask、`allow_tf32` / fp_fusion 等保持一致；数值对拍通过。
- **双基准**：(A) 固定配置；(B) 同等调参预算的 autotune。
- **出口**：
  - `covered`：Triton 已经追平 → 入负对照库，同时加入语料库。
  - `config`：在已有配置空间内能追平 → 落点 B（调整默认配置 / autotune 空间），结束。
  - `gap`：进入 S1，并初步判断是**启发式缺口**还是**表达力缺口**。
- **退出标准**：基准结果可复现（Identity Replay 通过、计时方差在阈值内）。

### S1 指纹差异与 Pass 定位（Analyst Agent）
- 工具：trace 两条路径 → 分别提取指纹 → 输出指纹差异。
- Agent：给每个差异 δ 标注 D1–D5 分类，按 Pass Catalog 和快照找到**负责的 Pass Pk**，并检查后面是否有 Pass Pj **覆写**了决策。
- **产出**：差异清单 `[δ, D 类, Pk, (Pj), 假设的收益机制]`。

### S2 注入归因（Analyst Agent）
- 对每个 δ（必要时对组合）做决策注入，测 Δgraft（L1/L2，有卡时加 L3）；在 Gluon 源码上做消融，测 Δknockout。
- 识别独立项和耦合项；Δgraft 低于阈值的 δ 记为落点 D。
- **产出**：归因表和实验复核包（commit、options、I(k-1)、注入描述、重放命令、原始计时样本）。
- **G1 人工关卡**：确认要立项的 δ 和落点。

### S3 规则合成与实现（Compiler Engineer Agent，在隔离工作区）
- 先查 Rule Registry：**能扩展已有规则就不新建**。
- 写规则卡片，完成编译期可见性审查。
- 用参数化扫描（shape / dtype / 转置 / warps）确定触发边界和收益条件。
- 实现：落点 A 直接修改 Pass 内的选择逻辑；落点 C 先做插件，验证后再合入。一律挂 knob、默认关闭。
- 补 lit 测试（`test/`）和 pytest（`python/test/unit/` 或 `python/test/gluon/`），并遵守 AGENTS.md 的四条红线。

### S4 独立验证（Verifier Agent，全新上下文，对抗式审查）
- **硬门禁（任何一项失败直接打回）**：编译 / verifier 通过；数值对拍；短循环 K∈{0,1,S−1,S,S+1} 和回绕 ≥3S+1；非 2 次幂尾块；ConSan；资源上限。
- **审查**：触发条件里有没有偷偷用到运行时才知道的信息；有没有违反块级编程模型；lowering 有没有跨 op 推理。
- **语料库影响面** + 留出集最差退化。
- **G2 人工关卡**：批准默认打开（`default-on`）。无卡环境下状态停在 `corpus-validated (pending HW)`。

---

## 4. 多案例层面（Orchestrator）

- 案例之间相互独立，可以并行跑 S0–S2；S3 需要串行合入，避免多条规则同时改同一个 Pass 互相干扰。
- 每合入一条规则，重跑**所有已入组案例**和语料库：已有的 `covered` 案例不能退化，`gap` 案例可能被新规则顺带解决。
- 后续可以把各角色的 SOP 封装成 skill，用 workflow 脚本编排多案例并发。这一步放在 M2 之后，等 SOP 跑稳了再做。

---

## 5. 路线图

| 阶段 | 内容 | 退出标准 |
| :--- | :--- | :--- |
| **M0 基础工具**（1–2 周） | trace / fingerprint（先覆盖 D1、D2）/ Identity Replay / measure。先建 NVIDIA 路径的 Pass Catalog 初稿 | 本机 sm_86 上 Identity Replay 与直接 JIT 逐字节一致 |
| **M1 第一个闭环** | ① 2D 转置作为负对照，验证分流能得出 `covered`；② Ampere GEMM（Gluon `async_copy` + `mma_v2` + 显式 swizzle）vs `tl.dot`，选**一个** D1/D2 差异走完 S0–S4 | 一张规则卡片走到 `corpus-validated`，并附 L3 实测 |
| **M2 流水耦合** | 在同一 GEMM 上处理 D3（stage / 缓冲 / wait），主要用属性注入；抽取压测生成器和语料库工具 | 一个耦合组合规则通过 S4 |
| **M3 后端扩展** | 接入 AMD（离线 L2）或目标新硬件的 Target Spec，验证架构的可迁移性；扩展到 attention 类算子；封装 skill / workflow | 新后端上至少一个案例完成 S0–S2 |

---

## 6. 明确不做的事

- 不让 Agent 手改流水化之后的 TTGIR 作为交付路径。
- 不写依赖运行时 M/N/K、指针实际对齐方式、具体显卡型号（Target Spec 以外的信息）的规则。
- 不为表达力缺口贸然新增 Pass，除非 Δgraft 在多个案例上都显著（Rule of Two）。
- 不把 L1 估算结果当作加速结论报告。

---

## 7. 需要你确认的问题

1. **最终目标硬件**：Gemini 方案提到沐曦 / Wave64，是否确定？M1 是否同意先在本机 RTX 3050（Ampere）上做 L3 闭环，再迁移？
2. **Gluon 算子来源**：用你们自己的高性能 Gluon 算子，还是先用仓库里的 tutorials / examples？仓库里的 examples 大多面向 Hopper / Blackwell，本机跑不了。
3. **自动化程度**：G1 / G2 两个人工关卡是否保留？还是希望 S3 之前全自动？
4. **工具代码放在哪里**：放在本仓库内的独立目录（例如 `g2p/`），还是单独建仓库？
