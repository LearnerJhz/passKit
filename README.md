# passKit (`pk`)

与具体 GPU 厂商无关的 Triton `make_ttgir` Pass 归因、消融与规则提炼轻量工具箱。架构说明见 [PLAN.md](PLAN.md)。

```bash
.venv/bin/pk doctor                                          # 查看已接入后端与真机/离线能力
.venv/bin/pk check transpose2d --identity --cut-all          # 数值对拍 + 拦截器/切开续跑自检
.venv/bin/pk trace gemm_fp16 --side both                     # 导出双端 IR/汇编与逐 Pass 快照
.venv/bin/pk diff <exp_id>                                   # F2 LinearLayout 归一化决策指纹对比
.venv/bin/pk blame <exp_id> --field D5.subslice_prefetch     # 沿逐 Pass 快照逆向定位责任 Pass
.venv/bin/pk pass-sweep gemm_fp16                            # 逐个敲除可选 Pass 快筛负优化
.venv/bin/pk bench gemm_fp16 --mode vs-oracle                # PyTorch 交替轮次计时 (vs-oracle / graft / knockout)
.venv/bin/pytest -v                                          # 运行核心测试
```
