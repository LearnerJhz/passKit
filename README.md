# passKit (`pk`)

**passKit** 是一个轻量、与具体 GPU 厂商无关的 Triton 编译器 Pass 归因与消融工具箱。

标准 `@triton.jit` 与手写高性能 `@gluon.jit`（或静态 `.ttgir` Oracle）最终都在同一套 **TTGIR** 层汇合并共用后端降级。`passKit` 利用这一特性对比两者的编译决策，定位 `make_ttgir` 中造成差距的责任 Pass，用 Pass 级注入实验验证真实收益，辅助将专家经验沉淀为通用编译规则。

详细方案见 [PLAN.md](PLAN.md)，协作约束见 [AGENTS.md](AGENTS.md)。

## 架构概览

- **`passkit/core/`（平台无关核心，零厂商关键字）**：
  - `intercept.py`：动态拦截 `passes.*.add_*`，无需复制后端管线即可实现逐 Pass 快照、丢弃 Pass、中间切开改写 IR 后续跑；
  - `ir.py` / `analyze.py`：调用底层 C++ `LinearLayout` 将不同写法的布局统一到 $\mathbb{F}_2$ 基向量判等，提供结构化决策指纹、`diff`、局部锚点切片（`slice`）与沿快照逆向追责（`blame`）；
  - `bench.py` / `verify.py`：基于 PyTorch Event 的交替轮次计时（含 L2 冲刷、A/A 噪声底与 Bootstrap 95% CI）、实验持久化重放（`replay`）、全集数值与资源/并发门禁（`verify`）、跨后端离线语料影响面（`corpus`）及 C++ 修改边界守卫（`guard-diff`）。
- **`passkit/backends/`（薄后端适配）**：隔离目标架构、厂商方言 Op 角色、SASS/PTX/AMDGCN 汇编统计与并发检查器（内置 `nvidia`、`amd` Wave64 与新硬件模板 `_template.py`）。
- **`.agents/skills/`（工作流 Skills）**：`pk-analyze`（S0–S2）、`pk-implement`（S3）、`pk-verify`（S4 独立审查）、`pk-new-case`、`pk-onboard-backend`。

## 目录结构

```text
passKit/
├── passkit/
│   ├── backends/        # 平台适配层 (nvidia.py, amd.py, _template.py)
│   ├── core/            # 零厂商依赖核心 (intercept, ir, analyze, bench, case, verify)
│   └── cli.py           # `pk` 命令行入口
├── cases/               # 对齐的算子对 (transpose2d, gemm_fp16, softmax)
├── knowledge/           # Pass 说明表、target_spec、rules/ 候选规则与 closed/ 结案库
├── experiments/         # 实验快照、归因报告与可复现 record.json
├── .agents/skills/      # Agent SOP Skills
└── tests/               # G1-G6 解耦、双后端切开续跑与门禁测试
```

## 快速开始

```bash
# 环境安装（已有虚拟环境可直接用 .venv/bin/pk）
pip install -e .

# 1. 查看后端能力、空跑一致性与配置扫描（S0）
pk doctor
pk check transpose2d --identity --cut-all
pk sweep gemm_fp16

# 2. 逐 Pass 快照、指纹对比、局部切片与逆向追责（S1）
pk trace gemm_fp16 --side both
pk diff <exp_id>
pk slice <exp_id> --anchor mma0
pk blame <exp_id> --field D5.subslice_prefetch D2.max_ring_buffers

# 3. 敲除快筛、注入/消融实测与实验重放（S2）
pk pass-sweep gemm_fp16
pk bench gemm_fp16 --mode vs-oracle --save
pk bench gemm_fp16 --mode graft --plan "drop=prefetch" --save
pk bench gemm_fp16 --mode knockout --features NUM_BUFFERS=2 --save
pk replay <exp_id>

# 4. 全集数值/资源/并发验证与跨后端离线影响面（S3–S4）
pk verify gemm_fp16 --plan "drop=prefetch" --sanitizer
pk corpus --plan "drop=prefetch"
pk guard-diff --rule R001 --repo <triton_repo>

# 5. 运行测试套件
pytest -v
```
