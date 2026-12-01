# 面向新 GPU 硬件的 Oracle 驱动 Triton 编译器（TTGIR）归因与 Pass 演进深度技术调研（2023–2026）

> [!IMPORTANT]
> **核心结论先行**：你们定义的**「以 Gluon 显式高性能实现为同源 Oracle $\rightarrow$ 在 TTGIR 汇合点做跨 Pass 归因与半截管线消融 $\rightarrow$ 由 Agent 辅助提炼并固化为编译器 C++ Pass 启发式/重写规则/代价模型」**路线，正处于 2025–2026 年编译系统与 AI4Systems 最前沿的交汇处。目前业界已分别跑通了**「LLM 演进生产级编译器 C++ 启发式（Magellan）」**、**「基于 $\mathbb{F}_2$ 线性布局与 SMT/MaxSAT 的硬件规则形式化（Linear Layouts / Twill / Tensor Seeks Layout）」**以及**「Triton 插件化 Pass 与跨层追踪（TLX / TritonParse）」**，但**将同源 DSL 的 TTGIR 结构性 Diff 自动转化为 Pass 级归因与 C++ Pass 演进闭环**仍是尚未被开源工具打通的高价值空白区。

---

## 0. 你们的场景在 Triton 编译管线中的精确锚点

结合当前工作区代码与上游 Triton 架构，标准 Triton 与 Gluon 的编译路径在 `stages["ttgir"]` 精确汇合（以 NVIDIA 后端 [compiler.py](file:///home/huanzhijin/work/myTriton/triton/third_party/nvidia/backend/compiler.py#L659-L672) 为例，新硬件后端同理）：

```mermaid
flowchart LR
    subgraph HighLevel["简洁标准 Triton 路径"]
        A["Python @triton.jit"] --> B["make_ttir"]
        B --> C["make_ttgir (~40 个布局/流水/WS 启发式 Pass)"]
    end
    subgraph OraclePath["专家手写 Gluon (Oracle) 路径"]
        D["Python @gluon.jit (显式 Layout/Smem/Barrier/WS)"] --> E["glir"]
        E --> F["gluon_to_ttgir (仅 Inliner + AutoEncoding 解析 + TMA/DCE)"]
    end
    C --> G["汇合点: TTGIR (TritonGPU MLIR)"]
    F --> G
    G --> H["共享后端: make_llir (Smem/TMEM 分配 + Membar + LLVM Lowering)"]
    H --> I["目标硬件 ISA / 二进制"]
```

这一架构赋予了你们天然的**“同构 IR 标准答案（Isomorphic IR Oracle）”**优势：不同于传统的“从手写 CUDA/SASS 逆向提炼编译规则”（存在巨大的语义鸿沟），Gluon 产出的 TTGIR 与 `make_ttgir` 产出的 TTGIR **共享完全一致的 Dialect 类型系统、`LinearLayout` 编码属性以及下游 `make_llir`（含共享内存分配、Membar 同步插入）**。这意味着在对齐编译选项（`num_warps`、`maxnreg`、`waves_per_eu` 等）与等价分块算法的前提下，两者的性能差距几乎全部暴露在 `make_ttgir` 内部约 30～40 个 Pass 的布局推导、转换消除、异步流水或 Warp Specialization 决策差异中。

*工程审慎注记：不同硬件后端的汇合边界存在细微差异，需在接入新硬件时逐一核查——例如 NVIDIA 后端在 `make_llir` 中统一执行 `add_allocate_warp_groups`，而 AMD 后端（见 [AMD compiler.py](file:///home/huanzhijin/work/myTriton/triton/third_party/amd/backend/compiler.py#L654-L673)）在 `gluon_to_ttgir` 末尾提前运行了 `add_warp_pipeline` 与 `add_allocate_warp_groups`。因此对比前必须先拉出后端的实际 Pass 清单对齐边界。*

*注：遵照调研边界，本报告严格排除了纯黑盒修改算子源码刷榜的工作（如常规 KernelBench Agent、AI CUDA Engineer，以及直接绕过编译器生成 PTX 的 `AI as a Compiler` [arXiv:2609.36800](https://arxiv.org/abs/2609.36800)），仅聚焦于下钻到编译器 IR 归因、提炼编译规则或直接演进编译器内部 Pass 的代表性工作。*

---

## 方向一：用 LLM / Agent 直接修改、演进或合成编译器内部的 Pass 逻辑与启发式

本方向解决的核心问题是：**当定位到某个 Pass 的启发式或重写模式不足时，如何让 Agent 安全、可控地修改编译器 C++ 代码或重写规则，既不破坏编译正确性，又不在少量算子上过拟合？**

### 1.1 Magellan & AlphaEvolve：受控演化生产级编译器 C++ 启发式
- **出处**：
  - 论文：*Magellan: Autonomous Discovery of Novel Compiler Optimization Heuristics with AlphaEvolve*，Hongzheng Chen, Alexander Novikov, Ngân Vũ, Mircea Trofin, Amir Yazdanbakhsh 等（Google DeepMind / Google / Cornell，2026），[arXiv:2601.21096](https://arxiv.org/abs/2601.21096)；早期成果亦发表于 [2025 US LLVM Developers' Meeting (ML Workshop)](https://llvm.org/devmtg/2025-10/)。
  - 底层引擎：*AlphaEvolve: A coding agent for scientific and algorithmic discovery*（Google DeepMind，2025），[arXiv:2506.13131](https://arxiv.org/abs/2506.13131)。
- **作用层级**：**编译器 C++ Pass 源码中的启发式决策与代价计算函数**（已在 LLVM `InlineCost` 内联器、寄存器分配 Live-range 优先级以及 Google XLA 中验证）。
- **核心机制**：
  1. **代码修改边界隔离（`EVOLVE-BLOCK`）**：不让 Agent 随意改动 Pass 的 IR 遍历骨架或合法性检查（Legality Check），而是仅在源码中用 `// EVOLVE-BLOCK-START` 与 `// EVOLVE-BLOCK-END` 圈定纯决策/打分函数（Profitability / Cost Function），Agent 只能提交该区域的 C++ Diff，且仅能调用暴露在上下文中的标准分析 API（如 `TargetTransformInfo`）。
  2. **结构搜索与数值调参解耦（防震荡与过拟合）**：严禁 LLM 在 C++ 代码里硬编码魔法数字（Magic Thresholds）。LLM 负责合成**“策略结构模板（Policy Template）”**并将连续/离散阈值声明为显式命令行参数（`cl::opt`）；内层交由黑盒超参调优器（Google Vizier）在训练集上搜索最优参数。
  3. **防过拟合与安全性**：编译期依靠原有 Pass 的 Legality 守卫与全量回归测试保证不产生非法变换（启发式只回答“做不做/选哪个”，不直接裸写非法指针操作）；评估期采用端到端 Macro-benchmarks 留出集（Hold-out Workloads）+ 代码复杂度惩罚，演进出的精简 C++ 代码可直接合入上游仓库（摆脱了传统 MLGO 挂载神经网络推理引擎的部署负担）。
- **可抄作业的设计点**：
  - 在 Triton 的 `make_ttgir` Pass（如 [AccelerateMatmul.cpp](file:///home/huanzhijin/work/myTriton/triton/lib/Dialect/TritonGPU/Transforms/AccelerateMatmul.cpp)、[RemoveLayoutConversions.cpp](file:///home/huanzhijin/work/myTriton/triton/lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp)、`Pipeliner` 的 `num_stages` / Latency 分配函数）中，严格拆分 **Legality（硬件约束不可违背）** 与 **Profitability（代价打分）**，仅对后者加装 `EVOLVE-BLOCK` 供 Agent 演化。
  - 强制要求 Agent 将新硬件相关的 Bank 数、寄存器水线阈值暴露为可调参数，配合离线 Autotuner 在覆盖不同 `(M, N, K, dtype)` 形态的算子矩阵上拟合，杜绝针对单个 Shape 硬编码 `if (M == 4096)`。
- **局限与坑**：
  - 每次候选评估都需要增量重编编译器 C++ 目标文件并跑一轮 Benchmark，编译—评测循环开销大（在 Triton 中务必只增量编译 `libtriton.so` 或独立插件 `.so`）。
  - **仅适用于“演进已有 Pass 的启发式打分”**；如果编译器根本缺少某种 IR 变换（例如缺少某种新型 TMEM/LDS 异步搬运指令序列），纯启发式演化无法无中生有地创造新 Rewrite 逻辑。

### 1.2 Verified Learning / LLM + Alive2 神经符号重写闭环
- **出处**：
  - 论文 1：*Verified Learning for Compiler Optimization: An LLM-Guided Architecture with Formal Control*，Singh 等（2026 年 9 月），[arXiv:2609.27214](https://arxiv.org/abs/2609.27214)。
  - 论文 2：*Enhancing Translation Validation of Compiler Transformations with Large Language Models*，Wang & Xie（2024），[arXiv:2401.16797](https://arxiv.org/abs/2401.16797)。
  - 验证基座：**Alive2**（LLVM 翻译验证工具），[GitHub: AliveToolkit/alive2](https://github.com/AliveToolkit/alive2)。
- **作用层级**：**IR 级重写变换与条件守卫（Precondition Guards）**。
- **核心机制**：
  - 将形式化等价验证器（Alive2 + Z3 SMT Solver）作为 LLM 的外部确定性门控（Formal Runtime Control）。
  - 当 LLM 提议一条优化重写规则时，Alive2 在有界位宽/内存模型下做符号化等价证明；若存在边缘情况不等价（如整数溢出、`poison`/`undef` 传播、未对齐边界），Alive2 会直接生成具体的**反例输入（Counterexample）**喂回给 LLM，驱动 LLM 自动补齐前置守卫条件（例如补充 `nsw` 或对齐度谓词），实现零语义错误。
- **可抄作业的设计点**：
  - **“反例驱动补齐前置条件（Counterexample-Guided Guard Refinement）”**：Agent 初次从单个算子提炼出的 TTGIR 重写规则往往漏掉边界约束（例如未检查 `shape % vec_size == 0` 或 `num_ctas == 1`）。用反例自动打回让 Agent 收紧 `PatternRewriter` 的前置谓词，是防止新 Pass 在长尾算子上 Crash 或算错的核心手段。
- **局限与坑**：
  - Alive2 原生面向 LLVM IR 标量/向量无循环或小循环展开片段，遇到 GPU 特有的跨线程 Shuffle、共享内存多级流水与异步 Barrier 同步时，SMT 求解极易超时或缺乏硬件原语语义模型。

### 1.3 Minotaur：从真实负载切片合成向量/硬件内联函数重写规则并沉淀回 C++ Pass
- **出处**：
  - 论文：*Minotaur: A SIMD-Oriented Synthesizing Superoptimizer*，Zhengyang Liu, Stefan Mada, John Regehr（University of Utah，**OOPSLA 2024**），[arXiv:2306.00229](https://arxiv.org/abs/2306.00229)。
  - 代码：[GitHub: minotaur-toolkit/minotaur](https://github.com/minotaur-toolkit/minotaur)（Souper 在 SIMD/硬件内联指令方向的继任者）。
- **作用层级**：**从 IR 切片离线合成重写规则 $\rightarrow$ 人工/半自动提炼合入 LLVM C++ `InstCombine` / `VectorCombine` Pass**。
- **核心机制**：
  - **数据流切片提取（SSA Slicing）**：从真实程序编译期自动切出有界深度的 SSA 子图作为优化目标。
  - **硬件代价建模 + CEGIS 合成**：结合实测硬件吞吐/延迟模型（如 `llvm-mca`），在包含硬件特定 SIMD Intrinsics 的候选空间中做枚举/反例引导合成（CEGIS），并通过扩展了硬件内联语义的 Alive2 证明等价性。
  - **泛化入库**：将离线发现的高收益具体切片重写泛化为带符号约束的通用模式，最终写成 C++ Pass 合入上游 LLVM。
- **可抄作业的设计点**：
  - **“从双端 IR 切片到通用 Pattern”的工作流**：不要把整份几百行的 TTGIR 全喂给合成器或 Agent，而是围绕热点循环体（`scf.for`）切出局部的数据流子图（例如 `ttg.local_load -> ttg.convert_layout -> ttng.warp_group_dot` 链条），单独验证局部子图的替换收益，再泛化为 MLIR `RewritePattern`。
- **局限与坑**：
  - 枚举式程序合成随着指令步数增加呈指数级爆炸，通常只能处理 5～10 条指令以内的局部窥孔/向量重组，无法直接合成跨循环周期的流水线调度（Software Pipelining）。

### 1.4 MLIR 原生形式化验证与等式饱和重写合成（`xDSL` 验证方言 / `lean-mlir` / `DialEgg`）
- **出处**：
  - *First-Class Verification Dialects for MLIR*，Mathieu Fehr, Yuyou Fan, Hugo Pompougnac, John Regehr, Tobias Grosser（**PLDI 2025**，PACMPL Vol. 9, Article 206；Zenodo 制品：[10.5281/zenodo.15231119](https://doi.org/10.5281/zenodo.15231119)）；基于 Python MLIR 工具箱 **xDSL**（[GitHub: xdslproject/xdsl](https://github.com/xdslproject/xdsl)，[arXiv:2311.07422](https://arxiv.org/abs/2311.07422)）。
  - **lean-mlir**：*Verifying Peephole Rewriting in SSA Compiler IRs*，Siddharth Bhat, Tobias Grosser 等（**ITP 2024**），[arXiv:2407.03685](https://arxiv.org/abs/2407.03685)，[GitHub: opencompl/lean-mlir](https://github.com/opencompl/lean-mlir)。
  - **DialEgg**：*DialEgg: Dialect-Agnostic MLIR Optimizer using Equality Saturation with Egglog*（2025），[arXiv:2505.09363](https://arxiv.org/abs/2505.09363)，[GitHub: AzizZayed/DialEgg](https://github.com/AzizZayed/DialEgg)（将 Ruler / Halide Caviar [arXiv:2111.12116](https://arxiv.org/abs/2111.12116) 的 e-graph 等式饱和技术拓展为与具体 MLIR Dialect 解耦的通用优化器）。
- **作用层级**：**MLIR 声明式重写规则（PDL / TableGen DRR / `egglog` 规则集）与跨 Dialect 等价验证**。
- **核心机制**：
  - **受限语法边界**：要求生成的重写规则落在 MLIR **PDL（Pattern Description Language）**、TableGen DRR 或 `egglog` 等声明式 DSL 中，而非自由度过高的任意 C++ 指针操作，天然杜绝内存越界或破坏 SSA 支配关系的编译器 Crash。
  - **MLIR 内置 SMT 降维验证**：PLDI 2025 工作在 MLIR/xDSL 中引入头等的 `smt` 与 `verif` Dialect，把自定义 Dialect Op 的指称语义直接降维为 SMT 公式，从而对自定义 MLIR Dialect 上的 PDL 重写规则自动做有界等价性证明。
  - **解决 Pass 顺序耦合（Phase-Ordering）**：`DialEgg` 将 MLIR Region 转为 `egglog` e-graph，并行应用所有等价重写规则达到饱和后，再根据 Cost Model 一次性提取全局最优 IR，规避了传统串联 Pass“前一个转换被后一个 Pass 误删或顺序颠倒导致失效”的痛点。
- **可抄作业的设计点**：
  - 对于 TTGIR 中的代数化简与布局转换消解（类似 [RemoveLayoutConversions.cpp](file:///home/huanzhijin/work/myTriton/triton/lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp) 中 `ConvertLayoutOp` 穿透 elementwise / broadcast / transpose 的规则），优先让 Agent 先生成受约束的声明式重写或基于 `xDSL` 的 Python 原型并做小尺寸张量符号等价验证，验证通过后再翻译为 C++ `OpRewritePattern`。
- **局限与坑**：
  - `DialEgg` 等 e-graph 框架在处理带复杂副作用（Side-effecting Memory Ops、Shared Memory 分配与显式 `mbarrier` 状态机）的 Region 时表达受限；完整形式化全部 `TritonGPU` Op 语义的工程成本高，实践中只适合对**纯布局代数与无副作用张量变换子集**做 SMT 校验。

### 1.5 PeepholeBench：Coding Agent 直接编写编译器优化 Pass 的失败模式实证
- **出处**：
  - 论文：*Can Coding Agents Implement Missed Compiler Optimizations? Evaluating LLM Agents on LLVM Peephole Optimizations*，Hongxu Xu, Chunhao Liao, Xintong Zhou, Chengnian Sun（University of Waterloo，2026 年 7 月），[arXiv:2607.02684](https://arxiv.org/abs/2607.02684)。
- **作用层级**：**评测通用 LLM Coding Agent 直接提交编译器 C++ Pass（LLVM `InstCombine`）补丁的正确性与泛化收益**。
- **核心机制**：
  - 从 21 个真实 LLVM 漏优化 Issue 和 19 个人类合入 PR 构建基准集，将修复前的编译器仓库与具体未优化样例交给主流 Coding Agents，从**严格语义正确性（Correctness）**与**泛化优化收益（Profitability）**双维度对标人类编译器工程师。
  - **关键实证发现**：目前没有任何裸跑的 Coding Agent 能在正确性与收益性上同时匹敌人类专家，暴露出两大高频致命缺陷：
    1. **过度拟合单样例结构（Overly Narrow Patches）**：Agent 倾向于照着给定算子 IR 的字面拓扑写死匹配链，指令顺序稍作等价变形或换一个算子即完全失效；
    2. **误用内部不变量与偷渡运行时假设**：Agent 经常漏检编译器内部合法性前提（如位宽/对齐/溢出边界），而常规单元测试集往往抓不住这类隐蔽错误。
- **可抄作业的设计点**：
  - **编译期静态可知信息白名单（Compile-Time Knowledge Gate）**：严禁让实现端 Agent 把手写 Gluon 算子里隐含的运行时前提（如“默认 `K` 是 `BLOCK_K` 整数倍”、“默认地址 16B 对齐”、“默认循环至少跑 4 轮”）写进 C++ Pass！必须建立硬性审查清单——Pass 的触发条件只允许读取编译期 100% 静态可证的信息（Tile 尺寸、`dtype`、`num_warps`、`TargetInfo` 硬件资源上限、`AxisInfo` 静态证明出的连续性与对齐度）。
  - **全量语料影响面扫描（Blast-Radius TTGIR Diff）**：为了揪出 Agent 把匹配条件写得过宽（误伤无辜算子）或过窄（只命中目标算子），新规则必须带默认关闭的开关，对仓库内全量现有 Kernel（tutorials、`python/test/unit`、`triton_kernels`）各编译一遍，统计有多少 Kernel 的 TTGIR 发生了变化；影响面异常直接打回重改，并由**无历史上下文的独立审查 Agent** 复核静态前提。
- **局限与坑**：
  - `PeepholeBench` 聚焦于局部窥孔变换，尚未评测跨 Pass 耦合的 GPU 调度与布局传播；在 TTGIR 管线中，除了单 Pass 局部正确性，还面临“前序 Pass 改动被后序 Pass 覆盖”的额外复杂度。

---

## 方向二：从专家手写高性能代码逆向提炼编译规则（Oracle-Guided Optimization / Schedule & Layout Lifting）

本方向聚焦一个核心追问：**专家在 Gluon/CUTLASS 中手调的共享内存 Swizzle、寄存器排布、异步拷贝与多级流水/Warp Specialization 参数，究竟该如何数学化抽象为通用编译器推导规则与代价约束，而不是写成脆弱的算子特判模板？**

### 2.1 Linear Layouts over $\mathbb{F}_2$：将专家 Swizzle 与布局转换统一为二元域矩阵代数
- **出处**：
  - 论文：*Linear Layouts: Robust Code Generation of Efficient Tensor Computation Using $\mathbb{F}_2$*（OpenAI 及合作者，**ASPLOS 2025**），[arXiv:2505.23819](https://arxiv.org/abs/2505.23819)。
  - 代码与深度解析：已合入上游 Triton 核心库 [LinearLayout.h](file:///home/huanzhijin/work/myTriton/triton/include/triton/Tools/LinearLayout.h) 与 [DescriptorMemoryLayouts.cpp](file:///home/huanzhijin/work/myTriton/triton/lib/Dialect/TritonGPU/Transforms/DescriptorMemoryLayouts.cpp)；配套工业界解析见 Lei Zhang 技术博客系列 [Triton Linear Layout: Concept](https://www.lei.chat/posts/triton-linear-layout-concept/) 与 [Examples](https://www.lei.chat/posts/triton-linear-layout-examples/)。
- **作用层级**：**编译器核心布局表示层、自动 Swizzle 求解算法与通用布局转换代码生成Pass**。
- **核心机制**：
  - **万物皆 $\mathbb{F}_2$ 矩阵**：将硬件坐标位（Register bit、Lane bit、Warp bit、CTA bit 或 Shared Memory 字节偏移 bit）到逻辑张量坐标位 $(d_0, d_1, \dots)$ 的映射统一表示为二元域 $\mathbb{F}_2$（加法即按位异或 $\oplus$）上的线性矩阵：
    $$\text{Logical Bits} = L \cdot \text{Hardware Bits}$$
  - **自动求解零 Bank Conflict Swizzle 与最大向量化宽度**：专家手写的 XOR Swizzle 本质上就是作用在地址低位与高位之间的满秩 $\mathbb{F}_2$ 变换矩阵 $S$。编译器无需硬编码各种 shape 的 swizzle 分支，而是直接联立“全局/寄存器侧期望连续向量化宽度”与“同一周期内不同 Lane 访问不同 Shared Memory Bank（零空间正交条件）”的 $\mathbb{F}_2$ 线性方程组，自动求得最优共享内存编码矩阵。
  - **消解 $O(N^2)$ 手写转换路径**：任意源布局 $L_{\text{src}}$ 到目标布局 $L_{\text{dst}}$ 的转换只需在 $\mathbb{F}_2$ 上求逆与相乘（如 $C = L_{\text{dst}}^{-1} \cdot L_{\text{src}}$），即可直接分解为寄存器内置换、跨线程 Shuffle 或共享内存回环，数学上保证双射（Bijection）与零越界。
- **可抄作业的设计点**：
  - **这是你们新 GPU 硬件适配最该直接复用的数学底座**：当对比 Gluon Oracle 与标准 Triton 的 TTGIR 时，把两者的 Tensor/MemDesc Encoding 统一转成 `LinearLayout` 基向量矩阵做代数对比（检查 `register`、`lane`、`warp`、`offset` 基向量的秩与交集），就能把专家在 Gluon 里手写的精妙布局直接还原为目标硬件指令的输入/输出基向量约束，进而固化进新硬件的 `AccelerateMatmul` / `DescriptorMemoryLayouts` Pass，彻底告别手写 $O(N^2)$ 转换特判。
- **局限与坑**：
  - 纯 $\mathbb{F}_2$ 线性布局天然要求维度与分块基为 **2 的幂次（Power-of-Two）**；若新硬件存在非 2 幂次的 Bank 数量（如 24/48 Banks）或非 2 幂次矩阵核分块，则必须引入 Padding 子视图或退回到基于模运算的仿射映射（如 CuTe Layout Algebra / TVM `IndexMap`）。

### 2.2 Twill：从 TTGIR 依赖图出发，用 SMT/ILP 求解最优软件流水与 Warp Specialization
- **出处**：
  - 论文：*Optimal Software Pipelining and Warp Specialization for Tensor Core GPUs*，Rupanshu Soi, Rohan Yadav, Fredrik Kjolstad, Alex Aiken, Maryam Mehri Dehnavi, Michael Garland, Michael Bauer（Stanford / NVIDIA / UToronto，**OSDI 2026**），[arXiv:2512.18134](https://arxiv.org/abs/2512.18134)。
- **作用层级**：**直接消费 Triton TTGIR 循环依赖图，联合求解多级流水（SWP）+ Warp Specialization（WS）调度蓝图**。
- **核心机制**：
  - **零启发式联合形式化（Joint SWP + WS Formulation）**：直接从 Triton **TTGIR** 提取循环数据依赖图（DDG），将三个紧耦合子问题——(1) 每条指令的模调度周期与流水级（Stage）、(2) 指令分配到哪个专业化 Warp Group（Producer TMA vs Consumer MMA vs Softmax）、(3) 跨 Warp 同步通道（`mbarrier`）与寄存器/共享内存生命周期容量约束——联合编码为混合整数线性规划与无量词线性整数算术（CBC ILP + Yices2 QFLIA SMT + SCIP），数学证明解的最优性。
  - **自动重现专家级调度**：无需人工编写模板，在 Hopper 和 Blackwell 上自动推导出与手写 FlashAttention-3 同级的 Ping-Pong / 子分块多 Warp 协作流水方案。
- **可抄作业的设计点**：
  - **作为编译器流水线 Pass 的“离线理论上限参照器”**：除了手写 Gluon Oracle，你们可以仿照 Twill 将新硬件的各功能单元吞吐率、寄存器上限、SMEM/TMEM 容量写成小型 ILP/CP-SAT 约束模型，对 `make_ttgir` 中的循环 DDG 求解理想流水级划分，直接用来校准 Triton `AssignLatencies`、`ScheduleLoops` 和 `WarpSpecialize` Pass 中的静态启发式参数。
- **局限与坑（极具警示价值的踩坑实录！）**：
  - Twill 作者在论文中明确披露了一个关键工程教训：**他们最初试图把求解出的最优调度直接塞回 Triton TTGIR 让下游自动生成代码，结果发现 Triton 下游的共享内存分配、布局转换插入与同步放置 Pass 会与上游理想流水决策发生冲突，破坏寄存器水线或引入额外停顿！**
  - 这直接印证了你们在做 `make_ttgir` 演进时必须关注**跨 Pass 耦合**：修改上游 Pipeliner/WS Pass 时，必须联合检查下游 `CoalesceAsyncCopy`、`RemoveLayoutConversions` 以及 `make_llir` 中的 `AllocateSharedMemory` / `Membar` 是否保真承接了该调度意图。

### 2.3 TileLang 与 Ladder：通过锚点算子与不动点约束传播推导布局、Swizzle 与异步流水
- **出处**：
  - **TileLang**：*TileLang: A Composable Tiled Programming Model for AI Systems*，Lei Wang 等（Tile-AI / PKU / Microsoft Research，2025），[arXiv:2504.17577](https://arxiv.org/abs/2504.17577)，[GitHub: tile-ai/tilelang](https://github.com/tile-ai/tilelang)。
  - **Ladder**：*Ladder: Enabling Efficient Low-Precision Deep Learning Computing through Hardware-aware Tensor Transformation*（**USENIX OSDI 2024**），[arXiv:2402.11295](https://arxiv.org/abs/2402.11295)，[GitHub: tile-ai/Ladder](https://github.com/tile-ai/Ladder)。
- **作用层级**：**编译器中端 IR（Flow-Graph Tensor IR）上的不动点布局约束传播 Pass 与自动流水展开 Pass**。
- **核心机制**：
  - **两级布局推导（Strict vs Common Layout Inference）**：将硬件刚性指令（如 Tensor Core MMA、TMA 异步搬运、低比特解量化指令）定义为**强锚点（Strict Layout Anchors）**，在数据流图上跑双向不动点约束传播（Fixed-Point Constraint Propagation）：遇到 Shared Memory 到 MMA 的消费边时，自动根据读写访问步长合成无冲突 XOR Swizzle 映射；遇到低比特权重（Ladder，如 INT4/FP4 $\times$ FP16）时，将寄存器级位重排约束逆向传播至预处理与加载阶段，消除运行时解包开销。
  - **高层流水标注自动降维**：用户仅标注 `T.Pipelined(num_stages=k)`，编译器自动拆解 Producer-Consumer 依赖，在 Hopper 等架构上自动切分异步拷贝 Warp 与计算 Warp 并插入 `mbarrier` arrive/wait 状态机。
- **可抄作业的设计点**：
  - 在阅读专家 Gluon 代码时，区分哪些布局是**硬件指令刚性要求的锚点（Anchor）**，哪些是**顺着数据流传播出去的衍生布局**。在 Triton 的 `OptimizeDotOperands` / `LayoutPropagationUtility` 中，优先补全新硬件特殊指令（如新型矩阵核、低精度缩放点积 `DecomposeScaledBlocked`）的锚点传播函数，往往改一处传播规则就能同时修好 GEMM、Attention、MoE 一整类融合算子。
- **局限与坑**：
  - 当融合算子中存在多个相互冲突的强锚点（例如连续两次矩阵乘 `Q@K^T` 与 `P@V` 对中间累加器布局要求截然不同，且共享内存紧缺）时，贪心的不动点传播容易在错误位置插入昂贵的重排；此时需要全局代价规划（见 2.4）。

### 2.4 Tensor Seeks Layout（全局布局规划）与 Verified Lifting / Exo-GPU（语义等价提升）
- **出处**：
  - **Tensor Seeks Layout**：*Tensor Seeks Layout: Formalizing Layout Selection for ML Compilers*，Clemens Eisenhofer, Yuwen Jia, Daniel Kroening, Sergey Pupyrev（TU Wien & Amazon，2026 年 8 月），[arXiv:2608.21555](https://arxiv.org/abs/2608.21555)。
  - **多级超优化与可验证提升参考系**：
    - **Mirage**：*Mirage: A Multi-Level Superoptimizer for Tensor Programs*（**OSDI 2025**），[arXiv:2405.05751](https://arxiv.org/abs/2405.05751)，[GitHub: mirage-project/mirage](https://github.com/mirage-project/mirage)（基于 $\mu\text{Graph}$ 与有限域随机指纹概率等价检验的跨 Kernel/Threadblock/Thread 超优化）。
    - **Tenspiler**（ECOOP 2024，[arXiv:2404.18249](https://arxiv.org/abs/2404.18249)）与 **mlirSynth**（[arXiv:2310.04196](https://arxiv.org/abs/2310.04196)，[GitHub: alexanderb14/mlirSynth](https://github.com/alexanderb14/mlirSynth)）：从低层代码合成提升（Program Raising）至高层 MLIR/Tensor IR。
    - **Exo 2**（ASPLOS 2025，[arXiv:2411.07211](https://arxiv.org/abs/2411.07211)，[GitHub: exo-lang/exo](https://github.com/exo-lang/exo)）与 **Exo-GPU**（*Exo-GPU: Safe, Imperative, User-schedulable Programming for Tensor Cores*，2026 年 9 月，[arXiv:2609.16389](https://arxiv.org/abs/2609.16389)）：将专家调度拆解为保证语义不变的外部原子重写原语序列。
- **作用层级**：**编译器全局布局选择 Cost Model / 求解器，以及低层实现与编译变换的等价性校验层**。
- **核心机制**：
  - `Tensor Seeks Layout` 将整个数据流图上的张量布局分配与 `ConvertLayoutOp` 插入形式化为图组合优化：算子执行代价 + 边转换代价之和最小化；对有界树宽（Bounded Treewidth，绝大多数单算子内循环体树宽极小！）给出了**多项式时间精确动态规划算法**，对一般图给出 **Weighted MaxSAT** 编码。
  - 更关键的是，该论文展示了一种**归因分离法**：用精确求解器跑一遍后，如果结果依然不如专家手写版，说明**编译器的 Cost Model 算错了代价**；如果精确求解器能跑赢当前贪心 Pass，说明**当前 Pass 的贪心搜索算法漏掉了全局最优解**（在生产加速器编译器中发现贪心策略最高导致 $5\times$ 性能退化）。
  - `Mirage` 则利用有限域 $\mathbb{F}_p$ 上的随机求值指纹（Probabilistic Equivalence Verification），在毫秒级时间内以极高概率验证复杂分块、规约重排后的 GPU 子图与原图数学等价，绕开了浮点非结合律导致的 SMT 验证死结。
- **可抄作业的设计点**：
  - **用小规模精确 DP / MaxSAT 诊断 Triton `RemoveLayoutConversions`**：单 Kernel 的 TTGIR SSA 图通常只有几十个节点且树宽很小。当发现标准 Triton 比 Gluon 多出冗余的 `ttg.convert_layout` 或 `ttg.local_alloc` 往返时，用该框架能瞬间区分是“候选布局空间没覆盖 Gluon 所用的编码”，还是“启发式局部贪心传播选错了方向”。
  - **借用 `Exo-GPU` 视角拆解 Gluon Oracle**：要求专家在编写参考 Gluon 算子时尽量保留清晰的逻辑结构，或维护“朴素 Gluon $\rightarrow$ 加 Swizzle $\rightarrow$ 加多级流水 $\rightarrow$ 加 Warp Specialization”的分步递进版本，每一阶梯直接对应一个目标 TTGIR Pass 的单元测试标准答案！
- **局限与坑**：
  - 传统的纯逆向提升（如 `Tenspiler` / `mlirSynth` 从裸 C/CUDA 往回提升到高层 IR）在处理带复杂异步同步的完整 GPU Kernel 时扩展性极差——**这也反过来证明你们选择“从共享后端的 Gluon TTGIR 横向对比标准 Triton TTGIR”，避开了从裸汇编/CUDA 逆向提升的天坑，路线选择极其正确**。

---

## 方向三：Triton / MLIR 跨层性能归因与 Pass 级消融实验实践

面对 `make_ttgir` 中串联的约 40 个 Pass，如果标准 Triton 慢于 Gluon，**究竟是第 12 个 Pass 选错了 Layout，还是第 25 个 Pass 把前面选好的好 Layout 覆盖掉了，抑或是第 30 个 Pipeliner 因为某个多余依赖放弃了异步流水？**

### 3.1 TritonParse：工业界 Triton 多层 IR 对齐、自动二分与 AI 辅助 Diff 工具链
- **出处**：
  - 开源仓库：**Meta PyTorch** 团队维护，[GitHub: meta-pytorch/tritonparse](https://github.com/meta-pytorch/tritonparse)。
- **作用层级**：**编译管线全阶段观测、跨层源码映射、Bisect 二分定位与结构化 Diff 归因层**（不直接改编译器，为人类工程师与诊断 Agent 提供结构化证据）。
- **核心机制**：
  1. **基于 `loc` 的跨层 IR 双向溯源**：自动捕获 `Python -> TTIR -> TTGIR -> LLIR -> PTX/AMDGCN/SASS` 全链路产物，解析 MLIR 末尾的 `#loc` 位置信息，建立某一行 TTGIR 操作与上游 Python 语句及下游多少条物理指令/局部内存 Spill 之间的精确映射。
  2. **独立复现器剥离（Standalone Reproducer）**：把嵌在庞大模型里的单次 Triton 编译与运行参数一键剥离为可独立重放的小脚本。
  3. **确定性结构化对比 + LLM 归因（`tritonparse diff --ai`）**：不仅做文本 diff，还提取编译元数据、寄存器/共享内存占用统计、指令计数与行级映射差异，封装为结构化上下文生成 `DiffNote` 根因报告；配套 `tritonparse bisect` 支持跨版本或跨配置自动二分定位退化点。
- **可抄作业的设计点**：
  - 直接将 `tritonparse` 的结构化 IR 采集与 `#loc` 对齐能力接入你们的对比脚本：以 Python 算子中的核心计算锚点（如 `tl.dot` / `gl.mma`、`tl.load` / `gl.async_copy`）为对齐锚，将标准 Triton 与 Gluon 在汇合点处的 TTGIR、LLIR、最终汇编指令数（特别是 LDS/SMEM 读写指令、跨线程 Shuffle 指令、Barrier 等待指令、Spill 访存）拉成一张按语义块对齐的对照表喂给 Agent。
- **局限与坑**：
  - `tritonparse` 默认按大阶段（`ttir` / `ttgir` / `llir`）捕获快照，并对不同编译提交做 `git bisect`；对于 **`make_ttgir` 内部 40 个细粒度 MLIR Pass 之间的逐 Pass 演化与半截管线嫁接消融**，仍需结合 Triton 底层的 Pass 级重放机制自行扩充（见 3.3）。

### 3.2 Compiler-Grounded Hierarchical Diagnosis：面向非英伟达新硬件的分层编译器归因框架
- **出处**：
  - 论文：*Compiler-Grounded Hierarchical Diagnosis for LLM-Based Triton Kernel Optimization*（Huawei Technologies，2026 年 7 月），[arXiv:2607.23089](https://arxiv.org/abs/2607.23089)。
  - *说明：该文外层动作虽是指导改写昇腾 NPU 上的 Triton 算子（在 NPUKernelBench 子集上取得 $4.35\times$ 几何平均加速），但其核心贡献在于构建了一套面向新硬件后端的**“编译器 IR 落地分层诊断机制”**，与你们的新 GPU 场景高度契合。*
- **作用层级**：**运行时硬件计数器 $\leftrightarrow$ TTGIR / 后端降维日志的跨层因果归因层**。
- **核心机制**：
  - 针对新硬件上单纯看 Profiler 数字（如“访存带宽低”或“流水线停顿高”）LLM 只会盲目瞎猜源码参数的问题，设计了四级递进诊断阶梯：
    1. **表层反模式初筛（Pattern Triage）**：检查分块对齐与静态超参；
    2. **硬件运行时症状隔离（Runtime Symptom）**：区分 Compute Stall、Memory Stall 与 Sync Stall；
    3. **TTGIR 与降维日志归因（IR Structure & Compiler Log Attribution）**：下钻解析 TTGIR 中的布局编码、冗余转换节点、向量化退化（Vectorization Fallback）及流水线降维失败原因，确认硬件瓶颈究竟对应哪一处编译器未触发的优化；
    4. **证据驱动决策（Evidence-Backed Action）**：仅允许基于明确的 IR 证据输出修复动作。
- **可抄作业的设计点**：
  - **翻转其最后一棒即可直接复用**：保留它的前三级“硬件 Profiler 瓶颈指标 $\rightarrow$ TTGIR 结构特征异常 $\rightarrow$ Pass 级触发失败日志”诊断树，但把第四级的输出目标从“修改用户 Python 算子绕过编译器缺陷”，反转为**“定位 `make_ttgir` 中导致该降维退化的具体 C++ Pass 条件分支”**！
- **局限与坑**：
  - 该框架没有“高性能同源 IR Oracle”作对照，只能靠单侧启发式规则库识别 TTGIR 中的“坏味道（Anti-patterns）”；而你们手里有 Gluon TTGIR 作为正样本，诊断精度可以比单侧规则检查高出一个数量级。

### 3.3 Triton 原生半截管线重放、Pass 级消融与细粒度打点机制（含源码级重放避坑指南）
- **出处**：
  - 上游 Triton 源码与论文：[GitHub: triton-lang/triton](https://github.com/triton-lang/triton)、[PyTorch Blog: Triton Kernel Compilation Stages](https://pytorch.org/blog/triton-kernel-compilation-stages/)，以及编译器中心化性能剖析论文 **KPerfIR / Proton**（*KPerfIR: Towards an Open and Compiler-centric Ecosystem for GPU Kernel Performance Tooling on Modern AI Workloads*，Yue Guan 等 UCSD/Meta/OpenAI，**USENIX OSDI 2025**，[OSDI'25 链接](https://www.usenix.org/conference/osdi25/presentation/guan)）。
  - 当前工作区对应实现：[compiler.py](file:///home/huanzhijin/work/myTriton/triton/python/triton/compiler/compiler.py#L122-L366)、[ir.cc](file:///home/huanzhijin/work/myTriton/triton/python/src/ir.cc#L199-L250)、[GetEnv.h](file:///home/huanzhijin/work/myTriton/triton/include/triton/Tools/Sys/GetEnv.h#L15-L68) 与 `third_party/proton`。
- **作用层级**：**MLIR Pass 管线级拦截、半截管线重放（Mid-Pipeline Replay）与 Kernel 内周期级重叠率归因**。
- **核心机制与可抄作业的四大实操组合拳**：
  1. **全量 Pass 轨迹采集与后半截管线截取**：
     - 开启 `MLIR_ENABLE_DUMP=<kernel_name>` 与 `MLIR_DUMP_PATH` 导出 `make_ttgir` 内每一个 Pass 执行前的 IR 快照；开启 `TRITON_REPRODUCER_PATH=/tmp/repro.mlir` 自动生成带完整 `pipeline: "builtin.module(...)"` 参数化 Pass 列表的重放文件，可直接用 `triton-opt` 截取第 $k$ 个 Pass 之后的后半段管线跑离线验证（检出某个改动是否被后序 Pass 覆盖回退）。
  2. **严格区分「布局类消融」与「流水/同步类消融」（核心方法论红线！）**：
     - **布局与共享内存 Swizzle 差异**：安全支持局部替换重放——可在标准 Triton 的 TTGIR 上局部修改共享内存描述符编码或插入 `ttg.convert_layout` 锚点，用 `triton-opt -tritongpu-remove-layout-conversions -canonicalize` 修复局部类型一致性后跑完 `make_llir` 实测上板耗时。
     - **异步拷贝、多级流水与同步差异**：**严禁在最终 TTGIR 上手改流水状态机！** 因为 Gluon 在源码层已手动展开 Prologue / 多重缓冲循环 / Epilogue（`gluon_to_ttgir` 根本不跑 `Pipeliner`），而 Triton `Pipeliner` 跑完后的最终 TTGIR 耦合了环形缓冲槽下标、相位翻转与 `async_wait {num = N}` 计数——手改极易引入并发竞态，且**下游 `Membar` Pass 只负责自动插入读写栅栏，绝对不会帮你修补错误的异步等待深度或缓冲槽下标**！对流水类差异，正确做法是**“Gluon 源码侧逐项减法消融（测上限）+ Triton 侧在 `ScheduleLoops`/`Pipeline` 入口通过阶段属性（`loop.stage`、`tt.num_stages`）干预并重跑后半截管线（测实得收益）”**。
  3. **IR 归一化对比（IR Canonicalization before Diff）**：
     - 直接 `diff` 两份 TTGIR 会被 SSA 变量编号（`%0`, `%42`）、常量池顺序、属性别名（`#blocked` vs `#blocked1`）以及死代码淹没。工程标准做法是：先将所有布局统一换算为 `LinearLayout` 基向量矩阵做等价性归一化（避免写法不同但数学等价的编码被误判为差异），或通过 `triton-opt --canonicalize --cse --symbol-dce --mlir-print-local-scope` 内联全局属性消除重命名噪音，按全局读写、`dot`、共享内存缓冲与主循环逐项拉出结构化对比表。
  4. **Kernel 内部作用域级气泡与重叠率打点（KPerfIR / Proton + `USE_IR_LOC=ttgir`）**：
     - 利用 `USE_IR_LOC=ttgir`（见 [compiler.py](file:///home/huanzhijin/work/myTriton/triton/python/triton/compiler/compiler.py#L360-L364) 的 `create_location_snapshot`）把调试行号锚定到 `.ttgir` 行号上，配合 **Proton**（OSDI'25 `KPerfIR`，开销仅约 8%）直接观测 GPU 上哪段周期在等数据搬运、哪段与矩阵计算真正重叠。
- **局限与三大真实源码级重放陷阱（必避之坑！）**：
  1. **陷阱 A：切勿用 `IRSource("xxx.ttgir")` 做性能测试或 TMA/TDM 重放！**
     - 查验 [compiler.py](file:///home/huanzhijin/work/myTriton/triton/python/triton/compiler/compiler.py#L122-L131) 与第 308 行可见：`IRSource.parse_options()` 仅解析 `ttg.num-warps` 与 `ttg.num-ctas`，会**静默丢掉 `maxnreg`、`waves_per_eu` 等关键后端编译选项**导致测速失真；同时 `if ir_source: first_stage += 1` 会直接跳过 `stages["ttgir"]`，导致末尾的 `metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()` 根本不执行，Host 启动器 [driver.py](file:///home/huanzhijin/work/myTriton/triton/third_party/nvidia/backend/driver.py#L288) 退化为 `DECOMPOSED` ABI，使含硬件张量描述符（TMA/TDM）的算子无法正确启动！
  2. **陷阱 B：`TRITON_KERNEL_OVERRIDE` / `ir_override` 修改 TMA/TDM Swizzle 时会产生“静默脏元数据”！**
     - 查验 [compiler.py](file:///home/huanzhijin/work/myTriton/triton/python/triton/compiler/compiler.py#L341-L350) 可见：编译器先跑完原 `compile_ir`（此时写入 `metadata["tensordesc_meta"]` 的是**覆盖前旧 TTGIR** 的 Swizzle/Padding），第 347/350 行才 `parse` 覆盖后的新 `.ttgir`，**漏掉了重新调用 `next_module.get_tensordesc_metadata()`**（见 [ir.cc](file:///home/huanzhijin/work/myTriton/triton/python/src/ir.cc#L199-L250)）！一旦你在消融时替换了 TMA 共享内存 Swizzle，Device 二进制按新 Swizzle 读，Host 端构造 `CUtensorMap`/TDM 却按旧 Swizzle 配，不报错但数值全错！
  3. **工程铁律——空跑双重一致性自检（Null-Replay Check）**：
     - 重放工具推荐基于 `knobs.runtime.add_stages_inspection_hook` 拦截并在返回前显式刷新 `metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()`；正式做消融计时前，必须先跑一遍“原样导出再原样重放”，同时校验 **① GPU 二进制字节级一致** 与 **② `.json` 启动元数据（含 `tensordesc_meta`、`shared`、`maxnreg` 等）完全一致**。

---

## 方向四：Triton 生态下低层扩展与插件化 Pass 演进的真实工业界实践

各大头部团队（OpenAI、Meta、AMD）在新一代 GPU（Hopper / Blackwell / Instinct MI300X / MI355X / MI450）Bring-up 与性能优化中，几乎不约而同地走向了**「底层显式扩展探路上限 + 插件化机制快速试验 Pass + 成熟策略回流通用 TTGIR Pass」**的双轨协同模式。

### 4.1 OpenAI / Triton 上游：Gluon 显式探路与 `TritonGPU` AutoWS / 布局 Pass 协同演进
- **出处**：
  - 上游实现：[GitHub: triton-lang/triton (`python/triton/experimental/gluon`)](https://github.com/triton-lang/triton)。
  - 设计路线图与核心作者深度解析：PyTorch / Triton 官方合作博客 [*Warp Specialization in Triton: Design and Roadmap*](https://pytorch.org/blog/warp-specialization-in-triton-design-and-roadmap/)；核心维护者 Lei Zhang 博客 [*Gluon: Explicit Performance*](https://www.lei.chat/posts/gluon-explicit-performance/)。
- **作用层级**：**前端显式布局/同步/分区 API（Gluon）$\leftrightarrow$ 中端 `TritonGPU` 自动布局与自动 Warp Specialization（autoWS）C++ Pass 演进**。
- **核心机制**：
  - **刻意设计的“薄前端、同后端”架构**：Gluon 保持了与 Triton 完全一致的**块级编程模型（Block Programming Model，标量与描述符基址在逻辑块或 Warp 分区内保持一致，逐元素差异全部通过带 `LinearLayout` 的张量表达）**，严禁引入裸 `threadIdx.x` 后门。
  - 在编译路径上（见 [compiler.py](file:///home/huanzhijin/work/myTriton/triton/third_party/nvidia/backend/compiler.py#L394-L420)），Gluon 仅运行极简的 `infer_coalesced_encodings` 与 `resolve_auto_encodings` 便直接落地为标准 TTGIR，随后复用与标准 Triton 分毫不差的 `make_llir`（包括自动共享内存/TMEM 生命周期分配与 `Membar` 自动屏障分析）。
  - **真实的工业界正向飞轮**：在新硬件（如 Blackwell TMEM、`tcgen05.mma`、2-CTA 协作）刚推出时，编译器自动流水与自动分区尚未成熟，内核专家先用 Gluon 写出峰值算子验证硬件最优 TTGIR 形态（如 TMEM 双缓冲交错、特定 `mbarrier` 生命周期外提）；编译器团队直接以这些 Gluon 算子生成的 TTGIR 为蓝本，提炼出 `PromoteLHSToTMem`、`HoistTMEMAlloc`、`OptimizePartitionWarps`、`HoistMBarrierLifecycle` 等通用 C++ Pass 塞回 `make_ttgir`！
- **可抄作业的设计点**：
  - **利用 Gluon 的 `AutoLayout` 半自动过渡特性做“渐进式消融”**：Gluon 支持部分张量用显式硬件 Layout、部分张量留作 `AutoLayout` 交由编译器解析。你们在对比标准 Triton 与全手写 Gluon 时，可以把 Gluon 算子里的显式注解逐个退化回自动推导，观察退掉哪一个注解时性能发生断崖下跌——那个注解对应的就是 `make_ttgir` 最急需补强的自动推导规则！
- **局限与坑**：
  - 如果团队缺乏制度约束，业务侧一旦用 Gluon 写出了能跑通的关键算子（如 Attention / GEMM），很容易停留在维护一堆碎片化 Gluon 算子的舒适区，导致长尾融合算子依然享受不到 `torch.compile` / 标准 Triton 的自动加速红利。

### 4.2 Meta PyTorch：TLX（Triton Low-Level Extensions）与 Triton 插件化 Pass 架构
- **出处**：
  - 论文：*TLX: Hardware-Native, Evolvable MIMW GPU Compiler for Large-scale Production Environments*（UC San Diego & Meta，2026 年 5 月），[arXiv:2605.10905](https://arxiv.org/abs/2605.10905)。
  - 代码、插件模板与工程博客：[GitHub: facebookexperimental/triton](https://github.com/facebookexperimental/triton)、官方树外扩展框架仓库 [GitHub: triton-lang/triton-ext](https://github.com/triton-lang/triton-ext)；Meta Engineering 博客 [*How We Built TLX: A Hardware-Native GPU Compiler for Production ML at Scale*](https://engineering.fb.com/2026/11/10/open-source/tlx-a-hardware-native-gpu-compiler-for-production-ml/)；PyTorch 官方博客 [*Triton Plugin Extensions: Enabling TLX and Custom Compiler Passes Out of the Box*](https://pytorch.org/blog/triton-plugin-extensions-enabling-tlx-and-custom-compiler-passes-out-of-the-box/)、[*Optimizing Jagged Flash Attention with TLX*](https://pytorch.org/blog/optimizing-jagged-flash-attention-with-tlx/)。
- **作用层级**：**树外（Out-of-Tree）动态加载的自定义 MLIR Dialect 与细粒度 TTGIR Pass 插入/替换/删除插件层**。
- **核心机制**：
  - **MIMW（Multi-Instruction, Multi-Warp）显式表达**：在 TTGIR 层将跨 Warp Group 的不同角色指令流、显式异步屏障与硬件本地内存（SMEM/TMEM/LDS）建模为一等公民，同时跨 NVIDIA Hopper/Blackwell 与 AMD MI300/MI350 产线复用下游优化。
  - **Triton Plugin Extensions（`TRITON_EXT_ENABLED` + `TRITON_PLUGIN_PATHS`）**：见工作区 `lib/Tools/PluginUtils.cpp` 与 [GetEnv.h](file:///home/huanzhijin/work/myTriton/triton/include/triton/Tools/Sys/GetEnv.h#L55-L56)。开发者无需侵入式魔改上游 Triton 主干或重编整个巨型仓库，而是将实验性 C++ Pass 编译成独立动态库 `.so`，在 JIT 编译期通过插件钩子对 `make_ttgir` 管线做**任意锚点前后的 Pass 插入（Insert）、已有 Pass 替换（Replace）或冲突 Pass 旁路（Bypass）**。
- **可抄作业的设计点**：
  - **用动态插件 `.so` 作为 Agent 演进 C++ Pass 的安全沙盒！** 让 Agent 直接改 Triton 核心库 `lib/Dialect/TritonGPU/Transforms/` 不仅每次增量链接 `libtriton.so` 慢，而且一旦写崩会影响整个工作区。利用 Triton 插件机制，让 Agent 在独立的 `plugins/candidate_pass/` 目录下生成几十行代码的轻量级 C++ Pass `.so`（单文件秒级编译！），通过 `TRITON_PLUGIN_PATHS` 或 `add_stages_inspection_hook` 动态挂载到 `make_ttgir` 指定位置跑 A/B 性能与正确性回归；待完全成熟、泛化验证通过后，再正式合入核心仓库。
- **局限与坑**：
  - MLIR C++ ABI 与内部接口随上游迭代变化极快（因此 Triton 专门设置了 `TRITON_PLUGIN_VERSION_CHECK`），树外插件如果不及时沉淀回主干，跨大版本升级时仍会产生可观的同步维护成本。

### 4.3 AMD ROCm：从 `gl.amd` / 环境变量探路到 TTGIR 专用调度 Pass 固化的实战范式
- **出处**：
  - 官方教程仓库：[GitHub: ROCm/gfx950-gluon-tutorials](https://github.com/ROCm/gfx950-gluon-tutorials)（面向 MI350/MI355 CDNA4 架构，分阶段演示如何用 Gluon 递进调优 FP16 / BF8 / MXFP4 GEMM 的布局、异步拷贝、流水与寄存器预算）。
  - AMD ROCm 官方技术博客：
    1. [*Two Waves, One Stage Apart: Warp-Pipelining Triton GEMMs on AMD Instinct*](https://rocm.blogs.amd.com/software-tools-optimization/triton-warp-pipeline/README.html)（Jungwook Park, Lei Zhang, Lixun Zhang，2026 年 10 月，涵盖 MI300X `gfx942`、MI355X `gfx950` 与 MI450 `gfx1250`）。
    2. [*Unlock Peak Performance on AMD GPUs with Triton Kernel Optimizations*](https://rocm.blogs.amd.com/software-tools-optimization/triton-kernel-optimization/README.html) 及 [ROCm Triton 架构解析](https://rocm.blogs.amd.com/artificial-intelligence/triton/README.html)。
- **作用层级**：**底层阶段注解（Gluon AMD 扩展）$\rightarrow$ 受开关保护的实验性 TTGIR Pass $\rightarrow$ 默认开启的架构感知 TTGIR 管线**。
- **核心机制**：
  - **典型案例——解决多 Wave 同相争用（Phase Lockstep）**：在 Instinct GPU 的计算密集型 GEMM 中，常规 `num_stages` 双缓冲会让驻留的所有 Wavefront 同时撞上 Barrier、同时抢访存或同时空闲。AMD 团队先通过底层显式注解（如 `gl.amd.warp_pipeline_stage`）验证了“将 8 个 Wave 拆为两组、错开整整一个流水级（Two Waves, One Stage Apart）”的调度模式——在 MI355X FP16 GEMM ($4096\times 4096\times 8192$) 上跑出 **1,437 TFLOP/s**，追平甚至略超手写汇编/HIP 内核（1,425 TFLOP/s）且零寄存器溢出。
  - **三步渐进式入库机制**（可在工作区 [knobs.py](file:///home/huanzhijin/work/myTriton/triton/python/triton/knobs.py#L533-L545) 直接印证！）：
    1. **显式 DSL 探路**：用 Gluon / 阶段原语确认硬件最优交错节拍与 LDS Swizzle 编码；
    2. **Feature-Flag 门控 C++ Pass**：提炼为独立的 TTGIR C++ Pass（如 `BlockPingpong`、`StreamPipeline`、`InThreadTranspose`、`OptimizeLDSUsage`），并绑定细粒度门控开关（`TRITON_HIP_USE_BLOCK_PINGPONG`、`TRITON_HIP_USE_ASYNC_COPY`、`TRITON_HIP_USE_COEXEC_SCHEDULER`）；
    3. **Cost Model 自动准入**：在大规模形状扫描（Shape Sweep）摸清该策略的收益边界（例如仅在 Compute-bound、Wave 驻留数与寄存器压力满足特定不等式时开启，否则小 M 形状反而因同步开销负优化）后，把准入条件写进 Pass 内部的 `shouldEnable(...)` 启发式，升级为默认启用。
- **可抄作业的设计点**：
  - **完整复刻“显式 Oracle $\rightarrow$ 带开关的新 Pass $\rightarrow$ Shape Sweep 拟合准入条件（Activation Predicate）”三步走**：新硬件上绝大部分激进优化（Ping-Pong、多级预取、跨寄存器转置）都不是全形状通吃的银弹！在 Agent 写出新 Pass 变换逻辑后，必须强制增加一步**“自动边界扫描（Boundary Sweep）”**，在几十组覆盖 Memory-bound / Compute-bound / 尾块非对齐的 Shape 上开关该 Pass 跑对比，用决策树或 Magellan 式符号启发式拟合出精确的启用条件，防止新 Pass“修好大矩阵、跑崩小矩阵”。
- **局限与坑**：
  - 若门控开关过多且彼此正交组合（如同时存在 5 个实验性调度开关，产生 $2^5=32$ 种管线组合），Pass 之间的隐式交互极易失控；此外 TTGIR 层的指令重排（`ReorderInstructions`）有时会被底层 LLVM Machine Instruction Scheduler 二次打乱（因此 AMD 专门在 [knobs.py](file:///home/huanzhijin/work/myTriton/triton/python/triton/knobs.py#L541-L545) 中配备了 `TRITON_DUMP_MIR` / `TRITON_SWAP_MIR` 下探核查后端调度器是否“帮倒忙”）。

---

## 五、全路线横向对比总表：成熟轮子 vs 尚未解决的空白区

### 5.1 代表性项目与论文横向对比表

| 代表工作（年份 / 机构） | 所属方向 | 作用层级 | 正确性 / 安全性保障 | 防过拟合 / 泛化机制 | 开源与复用成熟度 | 在你们流程中的最佳定位 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Magellan / AlphaEvolve**<br>([arXiv:2601.21096](https://arxiv.org/abs/2601.21096), DeepMind/Google) | 方向 1 | 编译器 C++ Pass 内部启发式打分块 (`EVOLVE-BLOCK`) | 严格冻结 Pass 合法性守卫，仅演化可选项打分 + 全量测试 | LLM 生成符号策略结构 + Vizier 调数值阈值 + 留出集评测 | 方法清晰易复现（引擎未完全开源，但 `EVOLVE-BLOCK` 范式极易自建） | **Pass 启发式与准入条件（Cost Model）自动演进器** |
| **LLM + Alive2 / Minotaur**<br>([arXiv:2609.27214](https://arxiv.org/abs/2609.27214), [arXiv:2306.00229](https://arxiv.org/abs/2306.00229)) | 方向 1 | 局部 SSA 切片重写规则 $\rightarrow$ C++ Combine Pass | Alive2 + Z3 SMT 符号等价证明，反例驱动补齐前置守卫 | 从真实负载提取切片并泛化为符号位宽无关模式 | **高**（`Alive2`、`Minotaur` 均开源） | **反例驱动收紧 `RewritePattern` 前置条件（Guard）** |
| **xDSL 验证方言 / DialEgg**<br>(PLDI'25, [arXiv:2505.09363](https://arxiv.org/abs/2505.09363)) | 方向 1 | MLIR 声明式重写规则 (PDL / DRR / `egglog`) | MLIR `smt`/`verif` 方言自动降维证明；声明式语法防 Crash | e-graph 等式饱和消除 Pass 顺序敏感性 | **中高**（`xdsl`、`lean-mlir`、`DialEgg` 开源） | **TTGIR 纯代数/布局转换消解规则的原型沙盒与验证** |
| **PeepholeBench**<br>([arXiv:2607.02684](https://arxiv.org/abs/2607.02684), UWaterloo) | 方向 1 | 评测 Coding Agent 直接编写编译器 C++ 优化补丁 | 揭示裸 Agent 易漏检内部合法性前提且逃过常规单测 | 揭示裸 Agent 极易写“单样例字面拓扑特判” | **高**（评测方法直接可迁移为内部准入门控） | **反面警示：驱动建立“编译期静态白名单 + 全量语料影响面扫描”** |
| **Linear Layouts over $\mathbb{F}_2$**<br>([arXiv:2505.23819](https://arxiv.org/abs/2505.23819), OpenAI/Triton) | 方向 2 | TTGIR 核心布局代数、Swizzle 求解与通用转换生成 | $\mathbb{F}_2$ 矩阵满秩/双射检验，编译期静态保证无越界与无冲突 | 代数方程直接适配任意 2 幂次分块，消除 $O(N^2)$ 特判 | **极高**（已内置于你们工作区 `LinearLayout.h`） | **将 Gluon 专家布局/Swizzle 抽象为通用 Pass 规则的数学语言** |
| **Twill**<br>([arXiv:2512.18134](https://arxiv.org/abs/2512.18134), OSDI'26) | 方向 2 | 读取 TTGIR 循环 DDG，输出最优流水 + Warp 分区方案 | ILP + QFLIA SMT 严格编码数据依赖、同步通道与资源容量上限 | 零启发式精确硬件资源建模，无训练集过拟合问题 | **中**（论文公式详尽，官方核心求解器暂未独立开源） | **评估 `make_ttgir` 流水线与 Warp 分区理论上限的离线求解器** |
| **TileLang & Ladder**<br>([arXiv:2504.17577](https://arxiv.org/abs/2504.17577), OSDI'24) | 方向 2 | 中端张量流图上的强锚点不动点布局传播与流水展开 Pass | 双射 `IndexMap` 约束检查 + 结构化自动插入 `mbarrier` | 从硬件指令锚点出发做图上传播，天然泛化至各类融合算子 | **高**（`tile-ai/tilelang` 与 `Ladder` 开源） | **设计新硬件指令锚点布局双向传播规则的参考模板** |
| **Tensor Seeks Layout**<br>([arXiv:2608.21555](https://arxiv.org/abs/2608.21555), TU Wien/Amazon) | 方向 2 | 全局数据流图布局分配与转换插入优化（树宽 DP / MaxSAT） | 合法候选布局集合约束下的精确组合最优化 | 分离“Cost Model 误差”与“贪心搜索局部最优误差” | **中**（基于标准 MaxSAT 求解器，易在 TTGIR 图上自建） | **诊断 `RemoveLayoutConversions` 究竟缺候选布局还是输在贪心** |
| **TritonParse + Hook 重放 + KPerfIR/Proton**<br>(`meta-pytorch/tritonparse` & OSDI'25) | 方向 3 | 全阶段 IR 追踪、`#loc` 映射、受控重放（带元数据刷新）与气泡剖析 | 空跑二进制+元数据双一致性校验 + `consan`/`gsan` 消毒 | 跨输入形状对比 Launch/IR 统计与 `DiffNote` 归因 | **极高**（`tritonparse` 开源，钩子与 Proton 已在仓库中） | **采集证据、归一化对比与分类消融（布局嫁接 / 流水属性干预）底座** |
| **Compiler-Grounded Diagnosis**<br>([arXiv:2607.23089](https://arxiv.org/abs/2607.23089), Huawei) | 方向 3 | 硬件 Profiler 症状 $\rightarrow$ TTGIR 结构与降维日志分层诊断树 | 仅做归因诊断（原工作外层改源码需跑功能回归） | 面向新硬件后端共性降维盲点建立结构化因果树 | **中**（方法论清晰，可结合新硬件计数器定制） | **连接新 GPU 硬件性能计数器与 TTGIR 异常特征的诊断规范** |
| **Gluon + TLX + `triton-ext` + ROCm 实践**<br>([arXiv:2605.10905](https://arxiv.org/abs/2605.10905), OpenAI/Meta/AMD) | 方向 4 | 显式底层 DSL $\rightarrow$ 动态插件 `.so` Pass $\rightarrow$ 门控合入主干 | 遵循块级编程模型 + `Membar` / `consan` 同步安全守卫 | Feature-Flag 门控 + 全形状矩阵扫描拟合启用谓词 | **极高**（Gluon、`triton-ext` 与开关体系均已就绪） | **从 Oracle 探路、插件沙盒快筛到安全合入主干的工程闭环骨架** |

---

### 5.2 总结：「已经成熟可复用的轮子」vs「尚未解决的空白区」

#### 一、已经成熟、可直接拿来组装的现成轮子（不要重复造轮子！）
1. **同构汇合与受控重放底座（Triton 原生已备齐，但需补齐元数据刷新）**：
   - `Language.GLUON` 与 `Language.TRITON` 在 `stages["ttgir"]` 的同构汇合、`add_stages_inspection_hook` 内存级拦截（配合显式调用 `mod.get_tensordesc_metadata()` 修复 Override 元数据滞后问题）、`TRITON_REPRODUCER_PATH` 后半段管线截取重放，以及 `USE_IR_LOC=ttgir` + `Proton`（OSDI'25 `KPerfIR`）周期级气泡打点，**在你们当前代码库中全部现成可用**。
2. **共享内存 Swizzle 与寄存器布局的数学底座（$\mathbb{F}_2$ `LinearLayout`）**：
   - 只要新硬件的 Bank 数与张量核分块以 2 的幂次为主，`LinearLayout` 已经彻底解决了“如何无痛表达任意布局、归一化判等并自动生成安全转换代码”的问题；你们只需定义新硬件指令的基向量锚点，无需手写底层 Shuffle 拼接。
3. **动态插件编译沙盒与并发正确性守卫（`triton-ext` Plugin + `consan` / `gsan`）**：
   - `TRITON_EXT_ENABLED` + `TRITON_PLUGIN_PATHS` 提供了秒级编译、热插拔 C++ TTGIR Pass 的实验沙盒；内置的 `consan`（并发/Barrier 竞态消毒器）与 `gsan`（全局访存越界消毒器）补上了传统 SMT 验证器（Alive2）无法覆盖异步流水与共享内存同步安全性的短板。
4. **C++ 启发式演化防过拟合范式（Magellan `EVOLVE-BLOCK` + 外层黑盒调参）**：
   - “冻结 Legality 边界 + Agent 只改 `EVOLVE-BLOCK` 符号策略结构 + 数值阈值外置自动拟合 + 多算子/多形状留出集门控”是一套已经被工业界在大规模 LLVM/XLA 上验证成功的成熟工程配方。

#### 二、尚未解决的行业空白区（需要你们重点自研攻关的核心技术壁垒）
1. **空白区 1：面向 TTGIR 的“语义感知结构归一化 Diff 与分类消融器（Semantic TTGIR Differ & Stratified Ablator）”**
   - **现状缺口**：现有工具（包括 `tritonparse` 和 `mlir-opt`）只能做文本行级 Diff 或粗粒度算子统计。当 Gluon TTGIR 与标准 Triton TTGIR 同时在循环结构（如是否展开/流水级数）、张量布局属性（`LinearLayout` 矩阵差异）和同步原语（`warp_specialize` / `mbarrier`）上不同时，文本 Diff 几乎全屏飘红，Agent 极易迷失。
   - **攻关建议**：自研基于 Python/MLIR 绑定的轻量级 **TTGIR 骨架对齐与分类消融脚本**——先将所有布局统一换算为 `LinearLayout` 做等价归一化，按全局读写、`dot`、共享内存缓冲与主循环拉出差异清单；对**布局类差异**自动生成局部嫁接 TTGIR 走 Hook 重放测速，对**流水类差异**自动通过阶段属性（`loop.stage` / `num_stages`）干预并截取后半段 Pass 重跑测速，按真实 GPU 收益排序。
2. **空白区 2：从“汇合点处的静态 TTGIR 差异”逆向追责到“`make_ttgir` 第 $k$ 个责任 Pass”（Backward Pass Blame Attribution）**
   - **现状缺口**：汇合点只给你看第 40 个 Pass 跑完后的最终结果。如果某处布局次优，究竟是第 3 个 Pass（`Coalesce`）没推出来、第 9 个 Pass（`AccelerateMatmul`）给错了锚点，还是第 11 个 Pass（`OptimizeDotOperands`）做了一次负收益覆盖？目前业界没有任何自动化工具能跨 40 个 Pass 做自动追责。
   - **攻关建议**：构建**“Pass 轨迹属性追踪器（Pass-Trajectory Property Tracker）”**——利用 `MLIR_ENABLE_DUMP` 导出的逐 Pass 快照，追踪目标锚点 Op（通过 `#loc` 跨 Pass 持续锚定）的编码属性与外围 `ConvertLayoutOp` 数量随 Pass 序号 $t \in [1, 40]$ 的变化曲线，自动区分 4 类根因：① 责任 Pass 未触发/选错；② 前序做对但被后序 Pass 覆盖；③ 现有 Pass 均无此能力；④ Gluon 依赖了编译器无法通过 `AxisInfo` 静态证明的前提（如对齐度）。
3. **空白区 3：跨 Pass 耦合冲突检测与后端调度保真验证（Cross-Pass Coupling & Backend Preservation）**
   - **现状缺口**：如 `Twill`（OSDI'26）与 AMD ROCm 实践所揭示，单独把 `make_ttgir` 中间某个 Pass 改得像 Gluon，可能因为共享内存峰值超限被下游 `AllocateSharedMemory` 拒绝，或者排好的 TTGIR 指令顺序被 LLVM/汇编后端重排器打乱。
   - **攻关建议**：在 Agent 的验证闭环中，除了端到端延迟指标外，必须同时采集**中间不变量断言（Invariants）**——包括最终 `metadata.shared` 字节数、寄存器数与 Spill 字节数、硬件指令级 Shuffle/Barrier 计数——确保上游 Pass 的优化意图真正穿透了 `make_llir` 与目标硬件汇编器。
4. **空白区 4：带并发、静态可知性审查与全量影响面门控的 GPU 编译规则验证**
   - **现状缺口**：`Alive2` 无法验证异步 DMA 与跨 Warp 同步，而如 `PeepholeBench` 所证实，裸 Coding Agent 极易把测试用例的运行时巧合偷写成编译期规则或写出过窄/过宽匹配。
   - **攻关建议**：采用**“四层混合上线门控（Four-Tier Release Gate）”**：
     - **第 1 层（编译期静态前提白名单审查）**：独立无上下文审查 Agent 逐条核对 C++ 条件是否仅使用了编译期静态可证信息（Tile 尺寸、`AxisInfo`、`TargetInfo`），严禁假定动态维度整除或长循环；
     - **第 2 层（静态代数与物理子视图层）**：检查 `LinearLayout` 满秩双射与描述符物理分配边界；
     - **第 3 层（边界循环与 `consan` 竞态消毒层）**：强制覆盖 $0, 1, S-1, S, S+1$ 短循环与 $\ge 3S+1$ 多轮缓冲复用、非 2 幂次带 Mask 形状，并在支持平台上跑通 `consan` + `gsan`；
     - **第 4 层（全量语料影响面扫描）**：对比开关开启前后全仓现有 Kernel 的 TTGIR 变化率与真机最差退化，确认无非预期波及后再决定默认打开。

---

### 5.3 关键认知误区辨析与首个 MVP 试点选型纠偏

结合上述文献与本地源码验证，有三个极易踩中的认知误区必须在项目启动前提前规避：

1. **误区一：“在同一份 TTGIR 上，把布局或流水方案单独换成 Gluon 的方案即可直接测收益”**
   - **纠偏**：这句话只对**布局与共享内存 Swizzle**成立，对**流水线与异步同步**不成立！Gluon 在前端即手动展开了多缓冲状态机（不跑 `Pipeliner`），而标准 Triton 跑完 `Pipeliner` 后的最终 TTGIR 深度耦合了缓冲槽轮转下标与 `async_wait` 等待计数。手改最终 TTGIR 的流水极易造出静默数据竞态（`Membar` 不会修复错误的等待计数）。因此必须坚持**“布局局部替换重放，流水用阶段属性干预 + 后半截管线重跑 + Gluon 减法消融”**的双轨策略。
2. **误区二：“直接用 `triton.compile('xxx.ttgir')` 或原生 `TRITON_KERNEL_OVERRIDE` 就能无损重放测速”**
   - **纠偏**：如 3.3 节源码定位所示，`IRSource("xxx.ttgir")` 既丢 `maxnreg`/`waves_per_eu` 编译选项又丢 TMA/TDM `tensordesc_meta`；而原生 `TRITON_KERNEL_OVERRIDE` 在覆盖 `.ttgir` 修改了 TMA Swizzle 时**不会刷新旧的 `tensordesc_meta`**，会导致 Host 与 Device 的 Swizzle 错位算错。重放器必须先通过“空跑二进制 + 元数据双一致性自检”才能上板计时。
3. **误区三：“拿上游 [Issue #8706](https://github.com/triton-lang/triton/issues/8706)（循环外合并访存 vs 循环内每轮 `convert_layout` 的代价权衡）作为首个端到端试点”**
   - **纠偏**：虽然当前仓库 [RemoveLayoutConversions.cpp](file:///home/huanzhijin/work/myTriton/triton/lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp#L379-L399) 的 `resolveConflicts()` 确实写着 `// TODO: add a proper heuristic`，但**它并不适合作为你们「Gluon $\rightarrow$ 新 GPU」路线的首个试点**，原因有二：
     - **踩中“编译期动态 Trip Count 不可知”陷阱**：1 次循环外合并访存省下的时间能否抵消每轮循环内 `convert_layout` 的开销，取决于循环执行轮数 $N_{\text{trips}}$；而在绝大多数真实算子中，循环上界（如 `K` 或 `seq_len`）是运行时动态标量（非 `constexpr`），编译期根本无法获知！强行在 C++ 中写静态权衡极易在大 `K` 受益、短循环（$K=\text{BLOCK\_K}$）严重退化。
     - **偏离 Gluon 的核心高价值区**：工程师专门手写 Gluon 的主战场是矩阵乘、FlashAttention 与量化 GEMM，核心瓶颈在于**共享内存 Swizzle 编码匹配与异步流水**。
   - **更优的首个 MVP 试点建议**：
     1. **负向对照基线（验证“编译器已覆盖、无需白忙活”判定）**：2D 矩阵转置（验证第 0 步对齐配置后能自动结案）；
     2. **正向闭环首战（100% 编译期静态可证、零动态 Trip Count 歧义）**：**简单 GEMM 中矩阵核操作数的共享内存 Swizzle / 描述符布局选择**（输入仅依赖 `BLOCK_M/N/K`、`dtype`、`num_warps` 与硬件 Bank 参数，编译期全部静态已知，且支持在 TTGIR 上干净地做单因素替换消融，最适合第一枪跑通从归因、消融到插件 Pass 与测试固化的全流程）。
