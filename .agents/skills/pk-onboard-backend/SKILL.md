---
name: pk-onboard-backend
description: 为 passKit 接入新的 GPU 后端适配器并完成拦截器与指纹校准。
---

# `pk-onboard-backend` — 新后端接入流程

1. 参考 `passkit/backends/amd.py` 新建 `passkit/backends/<vendor>.py`（控制在 80 行以内），填写 `name`、`triton_backend_name`、`stage_names`、`targets()` 与 `op_roles`，并在 `passkit/backends/__init__.py` 注册。**严禁修改 `passkit/core/`**。
2. 运行 `pk doctor` 确认离线/真机目标识别正常。
3. 运行 `pk check transpose2d --backend <vendor> --identity --cut-all` 确认拦截器空跑与切开续跑二进制 100% 一致。
4. 补充 `op_roles` 直至 `extract_fingerprint` 输出 `"opaque_ops": []`，并补充 `knowledge/<vendor>/pass_catalog.yaml`。
