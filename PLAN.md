# passKit 最终方案 v2：通用的 Triton Pass 提炼工具箱

> 版本：v2.0（2026-12-01）。v1 是"针对某一台卡做出第一条规则"的作战计划；v2 按反馈改为**以通用性建设为主**。
> 输入材料：`参考/.GLUON/` 全部 7 份文档 + v1 + 本轮反馈（不绑定具体厂商、偏向 skill 化、计时用 PyTorch、平台差异大就做后端解耦）。

---

## 0. 摘要

**目标**：做一套**与具体 GPU 厂商无关**的工具箱（passKit）。任何能跑 Triton 的平台，只要接入一个薄后端适配器，就能走同一套流程：
1. 拿"简单 Triton 实现"和"专家实现"（Oracle，通常是 Gluon）在 TTGIR 上做对比；
2. 定位到 `make_ttgir` 中负责的 Pass；
3. 用注入实验证明收益；
4. 写成只依赖编译期信息、挂开关、带测试的 Pass 规则。

**判断：用 skill 驱动，底下垫一层薄的确定性工具，再加一层后端适配。**

只写 skill 不够，原因有三：
- 有些工作必须逐字节可复现：Pass 拦截、空跑自检、决策指纹、计时协议。
- 让 Agent 直接读几百行 IR 做 diff，既不稳定也很贵。
- 这些操作每个案例都要重复几十次，必须做成工具。

工具也不必做重。整体分三层：

| 层 | 是什么 | 谁来写 | 跨平台是否变化 |
| :--- | :--- | :--- | :--- |
| **Skills**（大脑） | 流程手册：先做什么、调用哪个命令、怎么判读、何时停 | 人写，迭代打磨 | 不变 |
| **`pk` CLI 核心**（手） | 确定性 Python 工具：编译、拦截 Pass、快照、指纹、计时、验证、影响面 | 一次写好 | 不变（核心代码中不允许出现厂商名） |
| **后端适配器 + 平台知识**（平台差异） | 约 100–150 行的 adapter + Pass 说明表 + 硬件参数 | 每个平台接入一次，由 skill 引导 Agent 生成 | 每个平台一份 |

**v2 最关键的技术改动**：v1 的 Pipeline Mirror 需要为每个后端照抄一份 `make_ttgir`，这本身就不通用。v2 改为 **Pass Interceptor**：在 Python 层拦截所有 `passes.*.add_*` 调用，然后**直接运行后端原生的 `make_ttgir`**，在拦截点上丢弃、替换、改参数，或者"在第 k 个 Pass 处切开 → 修改 IR → 续跑"。不需要复刻任何后端的管线，新后端零改动即可使用。

**计时**：基于 PyTorch。通过 Triton 当前 driver 返回的 PyTorch 设备接口（`torch.cuda`，或厂商插件提供的同类对象）创建 Event 计时，与平台无关。

---

## 1. 通用性分析：哪些通用，哪些跟着平台走

所有 Triton 后端共享 TTIR / TTGIR 方言、Python 侧的 `stages` 编译阶段字典、pybind 注册的 `add_*` Pass 函数，以及 `MLIR_ENABLE_DUMP` 等调试设施。真正随平台变化的部分很集中：

| 环节 | 通用部分（放进 core） | 随平台变化的部分（放进 adapter / knowledge） |
| :--- | :--- | :--- |
| 编译入口 | `triton.compile` / JIT，`stages` 字典，`GPUTarget` | 目标三元组、阶段名（`cubin` / `hsaco` / …） |
| Pass 拦截与快照 | `add_*` 函数拦截，`MLIR_ENABLE_DUMP`，`parse_mlir_module` | 可拦截函数所在的 Python 模块列表（可自动发现） |
| IR 解析 | `tt.*` / `ttg.*` / `scf.*` 方言、SSA、属性别名 | 厂商方言 op 的角色映射（例如某个 op 属于"异步拷贝"还是"矩阵乘"） |
| 布局规范化 | 借助 Triton 内置的 LinearLayout 转换 | 只有厂商编码没有实现 LinearLayout 接口时才需要兜底 |
| 计时 | 基于 PyTorch Event 的交替计时协议 | 无（driver 已经提供设备接口） |
| 汇编与资源 | 统一的指标类别（全局读写宽度、共享内存读写、barrier、矩阵指令、spill） | 反汇编命令、指令到类别的映射、metadata 中寄存器字段的名字 |
| 并发验证 | 短循环、回绕、尾块数值压测；ConSan（若平台支持） | 厂商自带的 sanitizer |
| Oracle | 任意能产出同后端 TTGIR 的来源 | Gluon 的架构专用模块（例如 `nvidia.ampere`、`amd.cdna3`） |
| 规则落点 | 公共 Pass（`lib/Dialect/TritonGPU/Transforms`） | 后端私有 Pass（`third_party/<vendor>`） |

**结论**：差异集中在"有哪些 Pass、有哪些方言 op、汇编长什么样"这三处，约八成工作是通用的。所以做**薄适配器**，而不是重度的后端分离。之前 gluonKit 里已有一份 `Backend` 协议（`probe` / `profile` / `dump_info`），思路一致，可以直接合并进来。

---

## 2. 架构

```mermaid
flowchart TB
    subgraph SK["Skills（.agents/skills/）"]
        S0["pk-onboard-backend：接入新平台"]
        S1["pk-new-case：编写算子对"]
        S2["pk-triage：S0 分流"]
        S3["pk-analyze：S1–S2 定位与归因"]
        S4["pk-implement：S3 写规则"]
        S5["pk-verify：S4 独立审查"]
        S6["pk-catalog：维护 Pass 说明表"]
    end

    subgraph CORE["pk CLI 核心（passkit/core，不含厂商名）"]
        C1["case / oracle"]
        C2["intercept：Pass 拦截、切开与续跑"]
        C3["trace / identity"]
        C4["ir / fingerprint / diff / blame"]
        C5["bench（PyTorch）"]
        C6["verify / corpus / rule-check"]
    end

    subgraph BE["后端层（passkit/backends + knowledge/）"]
        B0["adapter 协议 + 能力分级"]
        B1["nvidia.py"]
        B2["amd.py"]
        B3["_template.py → 新平台"]
        K1["knowledge/{backend}/pass_catalog.yaml、target_spec.yaml"]
    end

    SK -->|"只通过 pk 命令"| CORE
    CORE -->|"只通过 adapter 协议"| BE
    SK -.->|"读取"| K1
```

**三条铁律**：
1. **Skill 不直接写平台命令**（`cuobjdump`、`roc-obj` 等），一律调用 `pk`。这样同一份 skill 在所有平台上都能用。
2. **core 不出现厂商名**。CI 里加一个测试：在 `passkit/core/` 下搜索 `nvidia|amd|cuda|hip|rocm|sm_|gfx` 等关键字，结果必须为空。
3. **adapter 只回答"这个平台是什么样"**，不包含任何流程逻辑。

---

## 3. 仓库结构

```text
passKit/
├── PLAN.md
├── AGENTS.md                       # 仓库约定（Agent 进来先读）：三条铁律、实验目录规范、禁止事项
├── pyproject.toml                  # 包名 passkit，入口命令 pk
├── passkit/
│   ├── core/
│   │   ├── case.py                 # Case 规范 + 加载器
│   │   ├── oracle.py               # Oracle 来源：gluon / ttgir_file / triton_variant
│   │   ├── compile.py              # 统一编译入口、缓存隔离、产物收集
│   │   ├── intercept.py            # ★ Pass Interceptor
│   │   ├── trace.py                # 逐 Pass 快照 + 各阶段产物落盘
│   │   ├── identity.py             # 空跑自检
│   │   ├── ir/
│   │   │   ├── parse.py            # TTGIR 文本解析（op、SSA、属性别名展开、loc 去除）
│   │   │   ├── roles.py            # op → 角色（load/store/async_copy/mma/reduce/barrier/...），可被 adapter 扩展
│   │   │   ├── anchors.py          # 锚点识别
│   │   │   └── layout.py           # 编码 → LinearLayout 规范化
│   │   ├── fingerprint.py
│   │   ├── diff.py
│   │   ├── blame.py
│   │   ├── bench.py                # PyTorch 计时协议
│   │   ├── verify.py
│   │   ├── corpus.py               # 语料收割 + 跨后端离线影响面
│   │   ├── rulecheck.py            # 一键执行规则门禁 + guard-diff
│   │   └── record.py               # 实验记录 / 重放
│   ├── backends/
│   │   ├── base.py                 # BackendAdapter 协议 + 能力分级
│   │   ├── registry.py             # 自动探测 / --backend 指定
│   │   ├── nvidia.py
│   │   ├── amd.py
│   │   └── _template.py            # 新平台模板（带 TODO 注释）
│   └── cli.py
├── knowledge/
│   ├── common/pass_catalog.yaml    # 公共 Pass（各后端共享）
│   ├── nvidia/{pass_catalog.yaml, target_spec.yaml}
│   ├── amd/{...}
│   ├── rules/R*.yaml
│   └── closed/*.yaml               # 已覆盖 / 不改的结论
├── cases/<op>/
│   ├── case.py                     # 语义、参考实现、shape 集、前提声明（与平台无关）
│   ├── triton_impl.py              # 可移植的 Triton 实现
│   └── oracle/<backend>.py         # 各平台的专家实现（通常是 Gluon）
├── corpus/<harvest-id>/            # TTIR + 完整编译选项
├── experiments/<日期>-<case>-<n>/  # 只追加，不覆盖
├── tests/                          # passkit 自身的测试（含"core 无厂商名"检查）
└── .agents/skills/pk-*/SKILL.md    # 放在工作区的 skill，Antigravity 会自动发现
```

Triton 源码使用单独的仓库和分支（例如 `~/work/myTriton/triton` 上的 `pk/main`），passKit 只通过 import 依赖它。也可以直接用 pip wheel：编写规则时才需要源码，分析阶段用 wheel 就够了。

---

## 4. Core 组件设计

### 4.1 Case 与 Oracle 来源

一个 case 由三部分组成：与平台无关的语义 + 可移植的 Triton 实现 + 按平台区分的专家实现。

```python
# cases/gemm_fp16/case.py
NAME = "gemm_fp16"
PTR_ARGS = ["a", "b", "c"]             # 两侧 kernel 的指针参数顺序一致；锚点键 = (参数下标, 角色)
CONFIG = dict(BM=64, BN=64, BK=32, num_warps=4)
ASSUMPTIONS = ["K % BK == 0"]          # 专家实现隐含的前提，S3 要逐条核对
SHAPES = dict(
    dev=[dict(M=1024, N=1024, K=1024)],
    sweep=[dict(M=m, N=m, K=k) for m in (512, 1024, 2048) for k in (32, 128, 1024)],
    holdout=[dict(M=1536, N=2560, K=768)],
    edge="K=BK*{1,S-1,S,S+1,3S+1}；M/N 取非 2 的幂",
)
def make_inputs(shape, dtype, device): ...
def reference(inputs): ...             # torch 实现，fp32 累加
TOL = dict(atol=1e-2, rtol=1e-2)
```

```python
# cases/gemm_fp16/oracle/nvidia.py —— 某个平台的专家实现
KIND = "gluon"                          # gluon | ttgir_file | triton_variant
TARGETS = ["cuda:80", "cuda:86", "cuda:89"]
FEATURES = dict(NUM_BUFFERS=3, SWIZZLE=True, EPILOGUE_DIRECT=False)   # 特性阶梯：每项专家优化一个开关
TRITON_EQUIV = dict(num_stages=3)       # 与 Triton 配置的换算关系，并写明依据
def run(inputs, cfg, features): ...
```

**为什么要抽象 Oracle 来源**：不是每个平台都有 Gluon。

| 来源 | 适用场景 | 能力 |
| :--- | :--- | :--- |
| `gluon` | 平台的 Triton 支持 Gluon | 完整流程；可以通过翻转特性开关做 knockout |
| `ttgir_file` | 没有 Gluon，专家手写或手改 TTGIR | 通过编译最终 TTGIR 的入口编译（必须带全编译选项）；只适合布局、共享内存类差异 |
| `triton_variant` | 连手写 TTGIR 都没有 | Oracle = 同一个 Triton 实现 + 一组注入规格。passKit 退化为"Pass 级搜索器"，以厂商库的性能作为目标 |

**特性阶梯**：专家实现中每一项优化都用一个 constexpr 开关控制。这样 knockout 只需要翻转开关，不必手改代码或 IR。这也是 skill `pk-new-case` 的硬性要求。

### 4.2 编译驱动与缓存隔离

- 每个变体使用独立的 `TRITON_CACHE_DIR`，并设置 `TRITON_ALWAYS_COMPILE=1`；每次运行前清空 JIT 的内存缓存（`kernel.device_caches`，以所用版本为准）。
- 统一产物收集：对每个阶段（`ttir`、`ttgir`、`llir`、汇编、二进制、`metadata.json`）落盘，同时记录完整的编译选项。
- 离线跨目标编译：`triton.compile(src, target=GPUTarget(backend, arch, warp_size), options=...)`，不需要本地有对应的卡。

### 4.3 Pass Interceptor（核心中的核心）

**原理**：所有后端的 `make_ttgir`（包括 Gluon 的 `gluon_to_ttgir`）都在 Python 里写成 `passes.ttgpuir.add_xxx(pm, ...)` 这样的调用。这些调用发生时，会到 pybind 模块对象上查找属性。只要在这些模块上用 `setattr` 换成包装函数，就能在**不复制任何后端代码**的前提下记录和控制每一个 Pass。

```python
# passkit/core/intercept.py（示意）
@dataclass
class Plan:
    drop: set[str] = field(default_factory=set)          # {"ttgpuir.add_prefetch#0"}
    args: dict[str, Callable] = field(default_factory=dict)  # 键 → 改参数的函数
    insert_after: dict[str, list[Callable]] = field(default_factory=dict)
    stop_after: str | None = None                        # 切开点：之后的 add_* 一律跳过
    resume_after: str | None = None                      # 续跑点：到它为止（含）的 add_* 一律跳过

class Interceptor:
    def __init__(self, modules):                         # modules 由 adapter 给出，或自动发现
        self.calls, self.plan, self._orig = [], Plan(), {}
        self._counter = Counter()
    def install(self):
        for m in self.modules:
            for name in dir(m):
                if name.startswith("add_"):
                    f = getattr(m, name); self._orig[(m, name)] = f
                    setattr(m, name, self._wrap(m, name, f))
    def _wrap(self, m, name, f):
        def w(pm, *a, **kw):
            key = f"{short(m)}.{name}#{self._counter[name]}"; self._counter[name] += 1
            self.calls.append((key, a, kw))
            if self._suppressed(key): return
            a = self.plan.args.get(key, lambda x: x)(a)
            f(pm, *a, **kw)
            for g in self.plan.insert_after.get(key, []): g(pm)
        return w
```

**挂到编译流程上**：每个后端的 `add_stages` 都会写入 `stages["ttgir"] = lambda src, metadata: ...`，签名在各后端之间是统一的。passKit 通过 Triton 的 stages 检查钩子（`knobs.runtime.add_stages_inspection_hook`，以所用版本为准）替换这一项：

```python
def controlled_stage(orig_stage, interceptor, plan, edit=None, outdir=None):
    def stage(src, metadata):
        interceptor.reset(plan)
        if plan.stop_after and edit:                     # ① 切开：跑到 k 为止
            mid = orig_stage(src, metadata)              # 拦截器会跳过 k 之后的所有 Pass
            text = edit(str(mid))                        # ② 修改 IR 文本
            mod2 = parse_mlir_module(text, mid.context)  # 与 override 路径使用同一个解析器
            interceptor.reset(replace(plan, stop_after=None, resume_after=plan.stop_after))
            return orig_stage(mod2, metadata)            # ③ 再跑一遍原生 make_ttgir，跳过前缀
        return orig_stage(src, metadata)                 # 只做丢弃 / 改参数 / 插入时，跑一次即可
    return stage
```

要点：
- 续跑时**再调用一次原生的 `make_ttgir`**，只是把前缀 Pass 全部跳过。所以后端在 Pass 之间或末尾写的 Python 逻辑（例如写入 `tensordesc_meta`、cluster 信息）会自然执行，不需要复刻。
- Gluon 路径同样适用，可以对 Oracle 侧做逐 Pass 快照。
- 键使用 `模块.函数#出现次数`，例如 `ttgpuir.add_remove_layout_conversions#1` 表示第二次调用，因为有些 Pass 会出现多次。

**M0 必须核实的 4 个前提**（不成立就切换到兜底方案）：
1. pybind 模块属性可以 `setattr`，后端代码确实是通过模块属性调用（没有 `from x import add_y` 提前绑定）。自检方法：拦截到的 Pass 序列与 `TRITON_REPRODUCER_PATH` 导出的管线字符串一一对应。
2. 在原 context 中 `parse_mlir_module` 可用。
3. stages 钩子的签名与调用时机。
4. 跳过 `convert_to_ttgpuir` 等前缀 Pass 之后，原生 `make_ttgir` 末尾的逻辑不会因为看到中间态 IR 而出错。

兜底方案：`TRITON_REPRODUCER_PATH` 导出的管线字符串 + `triton-opt --pass-pipeline` 跑后缀。需要用编译了该厂商方言的 `triton-opt`。

### 4.4 trace：逐 Pass 快照

```bash
pk trace cases/gemm_fp16 --side both --shape dev
```

- 每个 Pass 运行之前的 IR：开启 `MLIR_ENABLE_DUMP=<kernel>` 和 `MLIR_DUMP_PATH`（Triton 核心功能，与后端无关），解析 `IR Dump Before <Pass>` 分隔头，按顺序对应到拦截器记录的键。
- 产物目录结构为 `experiments/<id>/<side>/{passes/NNN-<key>.mlir, ttir, ttgir, llir, asm, bin, metadata.json, calls.json, env.json}`。
- `env.json` 记录 triton 版本 / commit、adapter 名、设备、torch 版本、全部编译选项。

### 4.5 identity：空跑自检（所有实验之前的硬门槛）

```bash
pk identity cases/gemm_fp16 [--cut-all]
```

依次检查：
1. 原生编译 vs "装了拦截器但计划为空"：最终 TTGIR（去掉 loc 后）、二进制哈希、metadata 全部字段逐字节一致。
2. `--cut-all`：对每一个切开点 k，执行"切开 → 不做修改 → 续跑"，结果都与原生编译一致。这同时验证了 §4.3 的第 4 个前提，并能找出不能切开的位置，记入 Pass 说明表的 `cuttable: false`。
3. 数值输出一致。

新平台接入时，这一步就是"适配器是否合格"的验收。

### 4.6 IR 解析、锚点、布局规范化

- **解析**：先用文本解析（展开属性别名、建立 SSA 定义-使用关系、去掉 loc）。只有在文本方式不够用时才改用 MLIR 绑定。
- **op 角色**：core 内置 `tt.*`、`ttg.*` 的角色表，adapter 补充自家方言。例如 `{"ttng.warp_group_dot": "mma", "amdgpu.buffer_load_to_local": "async_copy"}`。**不认识的 op 标记为 `opaque` 并单独列出**，不能悄悄丢掉。
- **锚点**：从 load / store / 异步拷贝 / 描述符 load 的指针操作数出发，沿 `addptr`、`splat`、`broadcast`、`make_tensor_descriptor` 反向追溯到 `%argN`，得到键 `arg{N}.{role}`；dot / mma 按循环内出现的顺序编号；共享内存缓冲按"为哪个锚点服务"命名。
- **布局规范化**：统一换算成 LinearLayout 基向量后再判等。优先使用 Triton 自带的转换，因为每个后端的编码都实现了这个接口，所以天然通用。可用的途径依次为：
  1. Python 绑定（例如 Gluon 侧的 `to_linear_layout`，以所用版本为准）；
  2. Triton 自带的 `triton-tensor-layout` 命令行工具（输入编码字符串和张量类型，输出映射关系）；
  3. 前两者都不支持的厂商编码，才由 adapter 提供 `encoding_to_ll` 兜底，否则标记为 `opaque`。
- **注意**：如果平台的 bank 数、矩阵分块不是 2 的幂，LinearLayout 表达会受限。这类编码按原始参数比较，并在报告中标注。

### 4.7 fingerprint / diff / blame

**指纹**（按锚点组织的 JSON，字段与平台无关，值来自 IR）：

| 段 | 内容 |
| :--- | :--- |
| module | `num_warps`、warp 宽度、`num_ctas`、共享内存字节数 |
| D1 寄存器布局 | 每个锚点的 LinearLayout、向量字节数、`convert_layout` 的数量和位置（区分循环内 / 循环外） |
| D2 共享内存 | 编码参数、对应的 LinearLayout、字节数、bank 冲突估算（bank 参数取自 target_spec） |
| D3 流水 | 是否异步、缓冲数、stage / cluster 分配、wait 计数、prologue 结构、循环内 op 顺序 |
| D4 多 warp 协作 | `warp_specialize` 分区、pingpong 一类的属性 |
| D5 其他调度 | subslice 预取、循环携带的操作数、调度 barrier、buffer op |
| L2（adapter 可选） | 寄存器数、spill、循环内各类指令计数（按统一类别） |

```bash
pk diff  experiments/<id>                      # 输出 markdown 表：字段 | Triton | Oracle | 等价? | D 类
pk blame experiments/<id> --field <字段路径>   # 输出字段沿 Pass 序列的变化轨迹，并自动给出根因分类
```

**blame 的四类根因**：
1. 负责的 Pass 没有触发或选错了；
2. 前面的 Pass 已经做对，被后面的 Pass 改掉了；
3. 现有 Pass 都做不出这种结果；
4. 编译器无法证明这样做是安全的。

**pass-sweep**：Triton 侧逐个丢弃可选 Pass 并计时。这是最便宜的筛查手段，而且基于拦截器，在所有平台上都能用。哪些 Pass 可以丢弃，由 Pass 说明表中的 `optional: true` 标注。

### 4.8 bench：PyTorch 计时

```python
# passkit/core/bench.py（示意）
def bench(variants: dict[str, Callable], rounds=7, warmup=25, rep=100, flush=True):
    di = triton.runtime.driver.active.get_device_interface()   # torch.cuda / 厂商插件的 torch 设备模块
    cache = triton.runtime.driver.active.get_empty_cache_for_benchmark() if flush else None
    samples = {k: [] for k in variants}
    for r in range(rounds):
        for name in rotate(list(variants), r):                 # 交替执行，消除顺序偏差
            fn = variants[name]
            for _ in range(warmup): fn()
            starts = [di.Event(enable_timing=True) for _ in range(rep)]
            ends   = [di.Event(enable_timing=True) for _ in range(rep)]
            for s, e in zip(starts, ends):
                if cache is not None: cache.zero_()
                s.record(); fn(); e.record()
            di.synchronize()
            samples[name].append(median(s.elapsed_time(e) for s, e in zip(starts, ends)))
    return summarize(samples)          # 每轮取中位数 → 再取中位数；Δ 的 bootstrap 95% 置信区间
```

- 如果拿不到设备接口，回退到 `torch.accelerator` / `torch.Event` 这类通用 API。
- 可选 `--profiler` 模式：用 `torch.profiler` 取纯 kernel 耗时，排除 launch 开销，适合小 shape。
- **A/A 噪声底**：把同一个二进制当作两个变体跑一遍，得到 ε。判定规则：|Δ| > max(3%, 2ε) 且置信区间不跨 0，才算"有差距"或"有收益"。
- 计时之前先检查两个变体的二进制哈希确实不同，防止缓存导致"拿同一份二进制比较自己"。

### 4.9 verify

```bash
pk verify cases/gemm_fp16 --plan <注入规格或 knob> --suite full
```

**通用部分**：
- 数值：sweep / edge / holdout 三个集合都与参考实现对比；
- 短循环 K = BK × {1, S−1, S, S+1, 3S+1}；
- 非 2 的幂、带 mask 的尾块；
- 资源：共享内存 ≤ target_spec 上限，spill 不劣于基线。

**平台部分**：调用 adapter 声明的 sanitizer，例如 NVIDIA 的 `compute-sanitizer racecheck / synccheck`。平台支持时再加 Triton ConSan。没有 sanitizer 的平台必须在报告中明确写出"缺少并发检查"。

### 4.10 corpus：跨后端离线影响面

1. **收割**：通过拦截器钩子，在 `make_ttgir` 入口把 `(TTIR, 编译选项, 目标)` 落盘。来源包括 tutorials、`python/test/unit` 中可以编译的 kernel、`triton_kernels`，以及所有已入组 case 的 Triton 实现。
2. **离线比较**：对每个语料、每个**已注册的目标**（不需要有卡，只要 wheel 自带该后端即可离线编译），分别在规则开关关 / 开两种状态下运行 `make_ttgir`，比较规范化后的 TTGIR。
3. **影响面报告**：按目标给出"变化数 / 总数"，列出变化的 kernel 及其指纹差异。**规则卡片必须事先写明预期影响面**；实际影响面不等于预期就打回。
4. **公共 Pass 的规则必须在所有已注册目标上跑影响面**：改公共 Pass 会影响所有厂商，这是通用性建设中最容易被忽视的风险。

### 4.11 规则开发辅助

- `pk guard-diff`：检查 Triton 仓库的 `git diff`，只允许在 `// PK-DECISION-BEGIN(R00x)` 到 `// PK-DECISION-END` 之间、开关 / option 声明和测试文件里修改；其他改动需要人工豁免。
- `pk rule-check R00x`：一次跑完全部门禁（构建、lit、pytest、verify、影响面、holdout 集上的最差退化），输出一张通过 / 不通过表并更新规则卡片。
- 开关规范：优先用 Pass option（lit 中可以直接写 `--pass=opt=value`），由 `compiler.py` 根据 `knobs` 传入。如果改用环境变量，必须登记到 Triton 中影响编译缓存的环境变量列表，否则开 / 关会命中同一份缓存。

---

## 5. 后端适配器

### 5.1 协议与能力分级

```python
# passkit/backends/base.py
class BackendAdapter(Protocol):
    name: str                                  # "nvidia" / "amd" / "<vendor>"
    # —— L0 必需：编译与分析 ——
    def targets(self) -> list[GPUTarget]: ...  # 支持离线编译的目标列表
    def current_target(self) -> GPUTarget | None: ...   # 本机设备，没有则为 None
    pass_modules: list[str] = []               # 为空时自动发现：在 triton._C.libtriton 下查找含 add_* 的模块
    stage_names: dict = {"ttgir": "ttgir", "asm": ..., "bin": ...}
    op_roles: dict[str, str] = {}              # 自家方言 op → 角色
    def encoding_to_ll(self, enc: str, shape) -> Any | None: return None   # 兜底，通常不需要
    # —— L1：实测 ——
    torch_device: str | None = None            # "cuda" / "xpu" / 厂商插件设备名
    # —— L2：汇编指标 ——
    def asm_stats(self, artifacts) -> dict | None: return None   # 统一类别：gmem_ld/st 宽度、smem_ld/st、barrier、mma、spill
    def resources(self, metadata) -> dict: ...  # regs / spill / smem
    # —— L3：并发检查 ——
    def sanitizers(self) -> list[Sanitizer]: return []
```

| 能力等级 | 需要实现的部分 | 可用功能 |
| :--- | :--- | :--- |
| **L0 离线分析** | targets、stage_names（多数平台只需要这两项） | trace、identity、fingerprint、diff、blame、corpus、注入（看 IR） |
| **L1 实测** | + torch_device | bench、pass-sweep、Δgraft / Δknockout、数值验证 |
| **L2 汇编** | + asm_stats、resources | 机制验证（多了哪些指令） |
| **L3 并发检查** | + sanitizers | 完整的 S4 门禁 |

`pk doctor --backend <name>` 会逐项探测能力，输出当前平台能走到 SOP 的哪一步。

### 5.2 两个样例适配器的工作量估计

- **nvidia.py**：targets 为 `cuda:80/86/89/90/100`；汇编用 `ptx`，二进制用 `cubin`；`asm_stats` 调用 `cuobjdump -sass` 并做指令分类（LDG/STG 宽度、LDS/STS/LDSM、BAR、HMMA/WGMMA 等）；resources 读 metadata 中的寄存器数和 spill；sanitizers 为 compute-sanitizer。约 120 行。
- **amd.py**：targets 为 `hip:gfx942/gfx950`，warp 宽度 64；汇编用 `amdgcn`；`asm_stats` 直接解析 amdgcn 文本（`global_load_dwordx4`、`ds_read`、`s_barrier`、`v_mfma` 等，寄存器和 spill 从 `.vgpr_count` 一类的元数据行读取）；**没有卡时只能做到 L0 + L2**。约 100 行。

AMD 适配器的意义在于**尽早证明解耦确实成立**：本机没有 AMD 卡，也能离线跑通 trace / identity / diff / blame / corpus，同时可以演练 warp=64 的布局处理。

### 5.3 新平台接入流程（由 skill `pk-onboard-backend` 驱动）

1. 复制 `_template.py`，填写 targets 和 stage_names。
2. 运行 `pk doctor`：确认能离线编译，并且拦截器能捕获完整的 Pass 序列（与 `TRITON_REPRODUCER_PATH` 导出的管线对照）。
3. 运行 `pk identity --cut-all`，找出不能切开的位置。
4. 补充 `op_roles`：跑一遍 tutorials，把 `pk fingerprint` 报告的所有 `opaque` op 都分配好角色。
5. 按需实现 L1 / L2 / L3。
6. 用 skill `pk-catalog` 生成 `knowledge/<name>/pass_catalog.yaml` 和 `target_spec.yaml`。
7. 跑一个现成的通用 case（例如转置），确认流程跑通。

**验收**：adapter ≤ 150 行，接入 ≤ 1 天，core 零改动。

---

## 6. 知识层格式

### 6.1 Pass 说明表（每个后端一份，公共 Pass 单独一份）

```yaml
# knowledge/common/pass_catalog.yaml
- key: ttgpuir.add_remove_layout_conversions
  scope: common                 # common | backend
  source: lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp
  decides: [D1.convert_layout]
  reads: [各锚点的编码, 代价估计]
  overwrites: [D1.*]            # 可能改写前面 Pass 的决定
  optional: false
  cuttable: true
  injection: [前置插入 convert_layout 做布局锚定]
# knowledge/nvidia/pass_catalog.yaml
- key: ttgpuir.add_prefetch
  scope: common
  enabled_on: "cuda 80–89"      # 哪个后端在什么条件下调用了它
  decides: [D5.subslice_prefetch]
  optional: true
  injection: [drop]
```

初稿由 Agent 阅读源码生成（skill `pk-catalog`），再用 blame 实测校正：某个字段第一次出现在哪个快照，就归属哪个 Pass。

### 6.2 硬件参数（统一字段）

```yaml
name: <target>
warp_size: 32 | 64
smem_bytes_per_block: ...
smem_banks: 32
bank_width_bytes: 4
mma_shapes: [[16,8,16], ...]
async_global_to_shared: true | false
max_regs_per_thread: ...
notes: "非 2 的幂参数要写明，LinearLayout 适用性受影响"
```

### 6.3 规则库和结案库

格式见附录 A。负结论（已覆盖、配置问题、收益不足）**同样入库**。新案例先在库里检索，避免重复劳动。

---

## 7. Skills 设计

放在 `.agents/skills/`，Antigravity 会自动发现；需要时也可以打包成插件分发。每个 skill 都包含：触发条件、输入、必须执行的命令、判读规则、产出模板、禁止事项。

| Skill | 触发 | 主要命令 | 产出 | 上下文 |
| :--- | :--- | :--- | :--- | :--- |
| `pk-onboard-backend` | 接入新平台 | `doctor`、`identity --cut-all`、`fingerprint`（找出 opaque op） | adapter + 能力报告 | 新开 |
| `pk-catalog` | 新平台，或 Triton 升级之后 | 阅读源码 + `trace` + `blame` | `pass_catalog.yaml` | 新开 |
| `pk-new-case` | 加入一对算子 | `check`、`identity` | case 目录（含特性阶梯） | 任意 |
| `pk-triage` | S0 | `check`、`bench`、`sweep --config` | `S0.md`，结论为 covered / config / gap | 新开 |
| `pk-analyze` | S1–S2 | `trace`、`diff`、`blame`、`pass-sweep`、`inject`、`bench` | 差异清单 + 归因表 + 复核包 | 新开 |
| `pk-implement` | S3（经 G1 批准后） | `sweep`、`guard-diff`、构建、lit | 补丁 + 规则卡片 | 隔离工作区 |
| `pk-verify` | S4 | `rule-check`、`verify`、`corpus`，并自己构造等价变体 | 通过 / 打回意见 | **全新上下文，看不到实现方的推理** |

**示例：`.agents/skills/pk-analyze/SKILL.md` 骨架**

```markdown
---
name: pk-analyze
description: 对已判定为 gap 的 Triton/Oracle 算子对做差异定位与注入归因（S1–S2）。在 pk-triage 输出 gap 之后使用。
---
# 输入
- experiments/<id>/S0.md（结论必须为 gap）
- knowledge/<backend>/pass_catalog.yaml、knowledge/common/pass_catalog.yaml
# 步骤
1. `pk trace <case> --side both`，然后 `pk diff <exp>`。只看 diff 表，不要通读原始 IR；需要细节时用 `pk slice <exp> --anchor <键>`。
2. `pk pass-sweep <case>`：凡是丢弃后显著变快的 Pass，直接列为头号假设。
3. 对 diff 表中的每一行差异 δ，运行 `pk blame --field <字段>`，记下负责的 Pass、覆写它的 Pass 和根因类别。
4. 为每个 δ 写一条机制假设，必须对应可以检查的 L2 现象（无 L2 能力时写 L1 现象）。
5. Δgraft：按优先级选择注入方式，依次为丢弃 / 改参数 → 属性注入 → 编码替换 → 布局锚定。注入后用 `pk fingerprint` 确认目标字段保留到了最终 TTGIR。
6. Δknockout：翻转 Oracle 的特性开关。
7. 按判读表下结论；耦合项做 2×2 组合注入。
# 判读表
（Δknockout 与 Δgraft 的四种组合 → 结论，见 PLAN §8 S2）
# 禁止
- 手改已经流水化的 TTGIR 中的 wait、缓冲槽下标或 barrier，以此作为结论
- 把 L1 估算当作加速结论
- 置信区间跨 0 时宣称"有收益"
# 产出
experiments/<id>/S2.md（模板见 templates/S2.md）+ 每个注入一条 `pk replay` 命令
```

**编排**：等每个 skill 都手动跑过两次以上，再用 workflow 脚本实现多案例并发。S0–S2 可以并行，S3 必须串行合入。

---

## 8. 单案例 SOP（各平台通用）

状态机：`S0 → S1 → S2 → [G1 人工立项] → S3 → S4 → [G2 人工决定默认打开]`。任何阶段都可以带着结论退出到结案库。

**S0 分流**（`pk-triage`）
- 前置检查：两侧数值都正确；算法结构一致（grid、遍历顺序、是否 persistent、是否 split-K）；dtype、精度、`fp_fusion` 等选项一致。
- 基准 A：同配置下比较。基准 B：Triton 在同等调参预算内自由搜索（默认上限 64 组配置）。
- 出口：

| 结论 | 条件 | 去向 |
| :--- | :--- | :--- |
| `covered` | A 无显著差距 | 结案，加入语料库作为负对照 |
| `config` | A 有差距、B 追平 | 改默认配置或调参空间，结案 |
| `gap` | B 仍有差距，或 Triton 编译失败（例如共享内存超限） | 进入 S1 |

**S1 定位**（`pk-analyze`）：diff → pass-sweep → blame，产出差异清单 `[δ, D 类, 负责的 Pass, 覆写的 Pass, 根因, 机制假设]`。

**S2 归因**（`pk-analyze`）：

| Δknockout | Δgraft | 结论 |
| :--- | :--- | :--- |
| 大 | 大 | 独立收益项，立项候选 |
| 大 | 小 | 存在耦合，做组合注入 |
| 小 | 小 | 收益不足，结案 |
| 小 | 大 | Triton 侧还有别的问题，回到 S1 |

流水和同步类差异**只允许**用属性注入、丢弃或改参数，让标准 Pass 自己生成 wait 和缓冲下标。

**S3 实现**（`pk-implement`）：
1. 先查规则库，能扩展已有规则就不新建；
2. `pk sweep` 在静态特征网格上测 Δgraft，用深度 ≤ 2 的决策树拟合准入条件；
3. 编译期可见性审查（附录 C）；
4. 只在 PK-DECISION 区域内编写决策函数，阈值做成 option，开关默认关闭；
5. lit 写正反用例，pytest 做开 / 关对拍。

落点优先级：
- **A** 改现有 Pass 的选择逻辑（首选）；
- **B** 改默认配置或调参空间；
- **C** 新 Pass（至少两个案例受益后才做）；
- **D** 不改。

另外区分 `scope: common` 与 `scope: backend`：**能放进后端私有 Pass 的，就不要改公共 Pass**。

**S4 验证**（`pk-verify`，全新上下文）：`pk rule-check` 全部通过；影响面与预期一致（公共 Pass 的规则要覆盖所有已注册目标）；holdout 集上最差退化 ≤ max(1%, ε)；审查方自己构造两个结构不同但语义等价的变体，验证规则没有写成只匹配原样例的形状。平台没有 L3 能力时，状态停在 `corpus-validated (pending sanitizer/HW)`。

---

## 9. 通用性验收标准

| # | 标准 | 检查方式 |
| :--- | :--- | :--- |
| G1 | core 中不出现厂商名 | `tests/test_core_agnostic.py` 关键字检查 |
| G2 | 两个后端（nvidia 实卡 + amd 离线）都通过 `identity --cut-all` | CI |
| G3 | 同一个 case 的 Triton 实现能在两个后端上产出指纹和 diff，且没有 opaque op | `pk fingerprint` |
| G4 | 新后端接入只需 adapter ≤ 150 行 + 知识文件，core 零改动 | 用 `_template.py` 做一次模拟接入 |
| G5 | skill 文本中不出现平台专用命令 | 关键字检查 |
| G6 | 公共 Pass 的规则在所有已注册目标上都有影响面报告 | `rule-check` 强制执行 |

---

## 10. 路线图

| 阶段 | 时间 | 内容 | 完成标准 |
| :--- | :--- | :--- | :--- |
| **W0** | 2 天 | 安装 Triton（先用 wheel，规则阶段再从源码构建）和 torch；核实 §4.3 的 4 个前提 | 前提全部确认，或已选定兜底方案 |
| **M0 核心骨架** | 第 1–2 周 | `compile`、`intercept`、`trace`、`identity`、adapter 协议、nvidia 适配器（L0+L1）、amd 适配器（L0 离线）、`doctor` | G1、G2 通过 |
| **M1 分析与测量** | 第 3–4 周 | `ir` / `fingerprint` / `diff` / `blame` / `pass-sweep`；PyTorch `bench`（含 A/A）；`verify`；`corpus`（跨两个后端）；nvidia L2 | G3、G6 通过；能产出一份完整的 diff 和 blame 报告 |
| **M2 Skill 化 + 端到端演示** | 第 5–7 周 | 7 个 skill v1；`AGENTS.md`；演示案例（见 §11）由 skill 驱动走完 S0–S4 | 一条规则达到 `corpus-validated`，或者有一份由 skill 产出、证据完整的结案报告 |
| **M3 泛化打磨** | 第 8–10 周 | 第二、三个 case（softmax / reduce 一类，FlashAttention 前向）；在 amd 离线环境用上游 Gluon AMD 示例做一个 S1 分析；`_template` 模拟接入；workflow 多案例编排 | G4、G5 通过；跨平台 case ≥ 1 |
| **之后** | 按需 | 接入实际目标平台，只需走 `pk-onboard-backend` | 接入 ≤ 1 天 |

---

## 11. 演示与验证用的 case

| Case | 作用 | 平台 |
| :--- | :--- | :--- |
| `transpose2d` | 负对照：验证 S0 能得出 `covered`；验证没有 dot、没有循环的 kernel 也能跑通工具链 | nvidia 实卡 + amd 离线 |
| `gemm_fp16` | 主演示。头号假设：sm80–89 上 `Prefetch` 在小 BK 时是负优化（上次调研显示关掉它能追回约 70% 的差距），pass-sweep 一步就能复现或否定。备选：MMA warp 排布、`local_load` 时机、epilogue 写回方式、swizzle 参数 | nvidia 实卡；amd 离线做 diff |
| `softmax` / `layernorm` | 验证 reduce 布局类差异，并且对 warp=64 敏感，正好检验跨平台能力 | 两个后端 |
| `attention_fwd` | M3 阶段的复杂案例，涉及多锚点冲突和流水耦合 | nvidia |

**说明**：Triton 在 NVIDIA 上已经很成熟，可挖的缺口有限。这里的 case 主要用来**验证工具箱和 SOP**，产出规则是额外收获。如果第 7 周前在 NVIDIA 上没有找到值得做的缺口，就把负结论入库，重心转到泛化打磨。

---

## 12. 风险与对策

| 风险 | 对策 |
| :--- | :--- |
| 拦截器的前提不成立（例如函数被提前绑定、IR 无法重新解析） | W0 第一时间核实；兜底为 `TRITON_REPRODUCER_PATH` + `triton-opt` 跑后缀 |
| 某个平台的 Triton 版本太旧，缺少钩子或调试设施 | `doctor` 明确报告缺什么；最低要求是能用 `MLIR_ENABLE_DUMP` 做 L0 分析 |
| 平台没有 Gluon | Oracle 来源换成 `ttgir_file` 或 `triton_variant`（§4.1） |
| 厂商编码不支持 LinearLayout | 按原始参数比较 + 标注；可选由 adapter 提供兜底转换 |
| 改公共 Pass 误伤其他后端 | 公共 Pass 的规则强制做跨目标影响面分析；优先在后端私有 Pass 落地 |
| Agent 写出只匹配原样例、或条件过宽的规则 | PK-DECISION 修改边界 + 事先声明影响面 + 审查方构造等价变体 + holdout 集 |
| 计时噪声 | A/A 噪声底、交替执行、置信区间判定、计时前核对二进制哈希 |
| 工具做得太重 | 遵守 Rule of Two：同一操作在 skill 里手动做过两次，才沉淀成 `pk` 子命令 |

---

## 13. 待确认（不阻塞开工）

1. Triton 版本：先用 PyPI wheel 3.8.0 做 M0–M1，到写规则时再从源码构建同版本。是否同意？
2. 之前 gluonKit 的 Gluon GEMM 如果能找回，可以直接作为 `gemm_fp16/oracle/nvidia.py`；找不回就重写。
3. G1、G2 两道人工关卡是否保留？我建议保留。

---

## 附录 A：规则卡片

```yaml
id: R001
title: <一句话>
status: candidate          # candidate → gated → corpus-validated → default-on | rejected
scope: common | backend
backends: [nvidia]         # 规则生效的后端
pass: <Pass 键>
landing: A | B | C | D
root_cause: "①/②/③/④ + 一句解释"
decision_fn: "<函数签名与逻辑概述>"
features:                  # 每个变量都要有编译期来源
  - {name: ..., source: "IR 类型 / 模块属性 / AxisInfo / target_spec", static: true}
thresholds: {...}          # 来自 sweep 拟合
fallback: "条件不满足 → 原行为（逐字节一致）"
knob: "<option 名>，默认关闭"
expected_blast_radius: {nvidia: "...", amd: "无变化"}
evidence: {cases: [...], delta_graft: ..., corpus: ..., holdout_worst: ..., experiments: [...]}
tests: [lit: ..., pytest: ...]
review: {verifier: ..., human: ...}
```

## 附录 B：实验记录（`experiments/<id>/record.json`）

```json
{"id": "...", "case": "...", "stage": "S2", "backend": "nvidia", "target": "cuda:86",
 "versions": {"triton": "...", "passkit": "...", "torch": "..."},
 "options": {}, "variants": {"A": {"side": "triton", "plan": null}, "B": {"side": "triton", "plan": {"drop": ["ttgpuir.add_prefetch#0"]}}},
 "artifacts": {"A": {"bin_sha256": "..."}, "B": {}},
 "timing": {"protocol": "v1", "eps_AA": 0.0, "rounds": {}, "delta": 0.0, "ci95": [0, 0]},
 "replay": "pk replay <id>"}
```

## 附录 C：检查清单

**编译期可见性**
- [ ] 条件中没有运行时的 M/N/K、指针值、具体卡型号
- [ ] 对齐和连续性只使用 AxisInfo 证明出来的值
- [ ] trip count 只在上下界为常量时使用，否则回退
- [ ] 硬件上限来自 TargetInfo / target_spec
- [ ] case 中的每条 `ASSUMPTIONS` 都有依据，或者不进入规则

**同步与资源**
- [ ] wait 计数、缓冲槽下标由标准 Pass 生成
- [ ] 写完才读、读完才复用（包括跨迭代复用和 epilogue 复用）
- [ ] 短循环和回绕测试全部正确；sanitizer 通过，或在报告中写明缺失
- [ ] 共享内存不超上限，spill 不劣于基线

**报告**
- [ ] L1 / L2 / L3 分开报告，给出 ε 和置信区间
- [ ] 每个数字都能用 `pk replay` 复现
