任务名称｜从手写 Gluon 到自动化编译：基于 Agent 的 Triton 编译器优化 Pass 逆向提取与演进

背景与目标： 在面向新硬件平台（如沐曦等 SIMT GPU）进行算子开发时，标准 Triton 编译器现有的启发式优化往往难以充分榨干硬件潜力；而使用更底层的 Gluon 编程接口，开发者可以显式控制线程排布（如 Wave64 布局）、共享内存无冲突 Swizzle、异步数据搬运及多级软件流水线，从而拿到逼近硬件极限的高性能算子实现。然而 Gluon 编写复杂度高，业务与算法侧仍希望使用简洁的标准 Triton 语法开发算子。

鉴于 Gluon 与标准 Triton 在编译器中后端共同收敛于同一 TTGIR（TritonGPU IR）方言层，手写的高性能 Gluon 算子本质上就是编译器优化 Pass 的“目标 IR 标准答案（Oracle）”。本任务旨在探索利用 Agent 将手写 Gluon 算子实现转化为 Triton 编译器 Pass 的方法论与工程实现：通过对比高性能 Gluon 算子与语义等价的简单 Triton 算子在 TTGIR 及底层汇编上的差异，自动解耦出布局推导、共享内存分配与 Swizzle、循环软件流水线及指令降低各阶段的关键优化点，通过 IR 级消融实验量化各项优化收益，并最终将高收益策略抽象、泛化为 Triton 编译器的通用 Pass 与 Cost Model，实现“用简单 Triton 编写，按最优 Gluon 策略自动编译”。