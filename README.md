# passKit (`pk`)

**passKit** 是一个轻量、与具体 GPU 厂商无关的 Triton 编译器 Pass 归因与消融工具箱。

标准 `@triton.jit` 与手写高性能 `@gluon.jit`（Oracle）最终都在同一套 **TTGIR** 层汇合并共用后端降级。`passKit` 利用这一特性对比两者的编译决策，定位 `make_ttgir` 中造成差距的责任 Pass，用 Pass 级注入实验验证真实收益，辅助将专家经验沉淀为通用编译规则。

详细方案见 [PLAN.md](PLAN.md)，协作约束见 [AGENTS.md](AGENTS.md)。

## 架构概览

- **`passkit/core/`（平台无关核心）**：
  - `intercept.py`：运行时动态拦截 `passes.*.add_*`，无需复制后端管线即可实现逐 Pass 快照、丢弃 Pass、中间切开改写 IR 后续跑；
  - `ir.py` / `analyze.py`：调用底层 C++ `LinearLayout` 将不同写法的布局统一到 $\mathbb{F}_2$ 基向量判等，生成结构化决策指纹并沿快照逆向追责（`blame`）；
  - `bench.py`：基于 PyTorch Event 的交替轮次计时（含 L2 冲刷、A/A 噪声底与 Bootstrap 95% CI）。
- **`passkit/backends/`（薄后端适配）**：隔离目标架构、厂商方言 Op 角色与汇编/寄存器统计（内置 `nvidia` 与 `amd` Wave64 离线/真机支持，单后端约 70 行）。
- **`.agents/skills/`（工作流 Skills）**：`pk-analyze`（S0–S2 分流定位归因）、`pk-implement`（S3–S4 规则实现与审查清单）、`pk-onboard-backend`（新硬件接入）。

## 目录结构

```text
passKit/
├── passkit/
│   ├── backends/        # 平台适配层 (nvidia.py, amd.py)
│   ├── core/            # 零厂商依赖核心 (intercept, ir, analyze, bench, case)
│   └── cli.py           # `pk` 命令行入口
├── cases/               # 对齐的 Triton / Gluon 算子对 (transpose2d, gemm_fp16)
├── knowledge/           # 公共与各后端 Pass 说明表
├── .agents/skills/      # Agent SOP Skills
└── tests/               # 核心解耦与双后端一致性测试
```

## 快速开始

```bash
# 环境安装（已有虚拟环境可直接用 .venv/bin/pk）
pip install -e .

# 1. 查看后端状态与一致性自检
pk doctor
pk check transpose2d --identity --cut-all
pk check gemm_fp16 --backend amd             # 无卡亦可跑离线编译校验

# 2. 导出逐 Pass 快照、对比决策指纹、逆向定位责任 Pass
pk trace gemm_fp16 --side both
pk diff <exp_id>
pk blame <exp_id> --field D5.subslice_prefetch D2.max_ring_buffers

# 3. 敲除快筛与注入/消融实测
pk pass-sweep gemm_fp16
pk bench gemm_fp16 --mode vs-oracle
pk bench gemm_fp16 --mode graft --plan "drop=prefetch"
pk bench gemm_fp16 --mode knockout --features SWIZZLE=false

# 4. 运行测试
pytest -v
```
