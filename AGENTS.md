# passKit Agent Guidelines (`AGENTS.md`)

1. **解耦边界**：`passkit/core/` 严禁出现任何厂商关键字（`nvidia/amd/cuda/hip/sm_/gfx/ptx/cubin/amdgcn/hsaco` 等），平台差异统一放在 `passkit/backends/<vendor>.py` 与 `knowledge/<vendor>/`。
2. **Skill 规范**：`.agents/skills/` 中只调用 `pk` 子命令，不硬编码平台专属外部工具。
3. **消融纪律**：
   - 实验前先跑 `pk check <case> --identity` 确认拦截器空跑与直接编译二进制一致；
   - 流水与同步类差异（D3）只允许用丢弃 Pass 或上游属性干预，禁止手改流水化后的 `async_wait` 或槽位下标；
   - 性能结论必须基于 `pk bench` 的交替轮次中位数与 95% CI（`|\Delta| > max(3%, 2*eps_aa)` 且 CI 不跨 0）。
4. **编译规则红线**：Pass 触发条件只允许读取编译期静态信息（Tile 尺寸、`dtype`、`num_warps`、`num_stages`、`AxisInfo` 对齐度、硬件上限），禁止依赖运行时动态 `M/N/K`。
