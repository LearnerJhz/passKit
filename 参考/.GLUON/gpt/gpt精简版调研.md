# 精简版：怎样把 Gluon 的经验变成 Triton 的默认优化

**先证明哪项编译决策带来了收益，再让 Agent 改 C++。** 做法是从同一份 TTGIR 出发，一份用原来的布局或流水方案，一份只换成 Gluon 启发的方案。两份都跑完相同的后续编译步骤，再比较结果和 GPU 耗时。如果到后面收益消失，就查是哪个步骤改掉了这个决定。

| 调研方向 | 已经能借用什么 | 还缺什么 |
|---|---|---|
| Agent 改编译器 | **Magellan** 让 Agent 只改 C++ 里的候选评分，合法性检查仍由编译器负责。**PeepholeBench** 发现，Agent 的补丁经常只解决给定样例，换一种代码结构就失效。 [Magellan](https://arxiv.org/abs/2601.21096) · [PeepholeBench](https://arxiv.org/abs/2607.02684) | 从多个 Gluon 样例归纳出通用规则，并用未参与搜索的算子和 GPU 验证。 |
| 提炼手写优化 | **Triton Linear Layouts** 已能计算布局转换的部分成本。**Twill** 能用依赖和资源约束重新找到专家流水方案，但找到好方案后，后续编译仍可能产出慢代码。 [Linear Layouts](https://arxiv.org/abs/2505.23819) · [Twill](https://www.usenix.org/conference/osdi26/presentation/soi) | 自动从 Gluon 提取哪些选择值得移植，以及这些选择在哪些条件下仍然有效。 |
| 定位哪个 Pass 负责 | **MLIR** 能保存和重跑中间步骤。**Proton** 能看到 GPU 上哪段在等数据、哪段与计算重叠。 [MLIR](https://mlir.llvm.org/docs/PassManagement/) · [Proton](https://www.usenix.org/conference/osdi25/presentation/guan) | 自动做单项对照，分清是某个 Pass 漏做、前面没给它机会，还是后面又改回去了。 |
| 工业落地 | **Meta** 同时维护手写 TLX 参照和标准 Triton 的自动优化。**ROCm** 用分版本实验检查布局、异步拷贝和流水各自的贡献。Triton 插件可用来试验 Pass。 [Meta](https://facebookexperimental.github.io/triton/website/triton.html) · [ROCm](https://github.com/ROCm/gfx950-gluon-tutorials) · [Triton 插件](https://github.com/triton-lang/triton-ext) | 把特定内核上的收益变成默认优化，并控制其它内核的性能回退。 |

**本地验证发现一个实际的坑。** 从 `Coalesce` 前的快照重跑，得到了与完整管线相同的 TTGIR。但对一个 TMA 样例，即使直接重放 `.ttgir` 得到完全相同的 GPU 二进制，启动所需的张量描述符元数据仍会丢失。重放器应先检查二进制和启动参数都能复现，再做 GPU 计时。这次只做了离线编译验证。 [Triton 编译入口](/home/huanzhijin/work/myTriton/triton/python/triton/compiler/compiler.py:303)

**首个试点可以选循环里的布局转换。** 先测一次访存更快，能否抵消每轮都要转换布局的代价。若结果能在几类算子上复现，再把取舍写入 C++，并同时加入应该触发和应该跳过的测试。这个问题已有上游实例，适合先跑通整条流程。 [Triton 布局传播讨论](https://github.com/triton-lang/triton/issues/8706)