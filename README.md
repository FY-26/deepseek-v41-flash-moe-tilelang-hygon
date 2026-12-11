# DeepSeek V4.1 Flash EP8 BF16 MoE on Hygon

本项目实现 DeepSeek V4.1 Flash 在海光 HCU 上的本地专家前向。EP8 将 384 个路由专家切成 8 片，每片最多 48 个专家。每片计算 gate/up、融合 SwiGLU 与路由权重，再执行 down。调用方负责 token 分组、共享专家和跨卡通信。

激活和权重采用 BF16，GEMM 用 FP32 累加。权重由 TileLang 内核直接读取，gate/up 为 `[E,4608,5120]`，down 为 `[E,5120,2304]`，两者的 K 维 stride 均为 1。Gate/up 的输出维依次存放 W1 与 W3。

## 调用

```python
from moe import forward

y = forward(
    x, w_gate_up, w_down, metadata, routing_weights,
    layout="masked", max_rows_per_expert=largest_expert_load,
)
```

| 布局 | `x` | `metadata`（int32） | `routing_weights`（FP32） |
| --- | --- | --- | --- |
| `masked` | `[E,C,5120]` | `[E]`，每个专家的有效前缀长度 | `[E,C]` |
| `contiguous` | `[M_pad,5120]` | `[M_pad]`，专家索引或 padding 标记 `-1` | `[M_pad]` |

Contiguous 布局按 256 行对齐每个专家段，`moe.contiguous_row_ids` 可生成元数据。`forward` 支持预分配 `intermediate` 和 `out`，只写有效行。输入张量须连续并位于同一个 HCU。

当 `E=1` 且调用方传入 `max_rows_per_expert=1` 时，gfx936 上的 contiguous 前向使用 wave GEMV。它从设备上的专家元数据读取有效行，在同一张计算图内可接受元数据更新。

当调用方给出的每专家有效行数上界不超过 32 时，contiguous 的 gate/up 和 down 按该上界选用 16 或 32 行分块。判断与写回仍使用设备上的行元数据。

## 验证与复现

实测环境是 gfx936、DTK 26.04、PyTorch 2.10.0 和 TileLang-Hygon 0.1.15（`e90d56fb16ed1641bd9fffe1a8f2f8547841db76`）。对照使用 Hygon DAS 提交 `3910d3a89dcde925639e9997cb930370f00d2066`。先按对应项目的说明构建并安装这两个依赖。 [TileLang-Hygon](https://github.com/tile-ai/tilelang-hygon) · [Hygon DAS](https://github.com/HYGON-AI/deepgemm-das)

在已分配的 HCU 上运行。示例使用容器内可见设备 0 和 PCI 总线号 85，根据实际映射设置这两个值。

```bash
export HIP_VISIBLE_DEVICES=0
PCI_BUS=85
mkdir -p audit

python verify.py --groups 3 --graph-replay --pci-bus "$PCI_BUS"
python bench.py --case-file spec_v41_flash_ep8_cases.json --gpu-events \
  --routed-hint --sweep-das-pairs --pci-bus "$PCI_BUS" \
  --das-revision 3910d3a89dcde925639e9997cb930370f00d2066 \
  --out audit/modes.json
python paired_masked.py --case-file spec_v41_flash_ep8_cases.json \
  --baseline-file audit/modes.json --pci-bus "$PCI_BUS" --pairs 96 \
  --out audit/eager.json
```

`bench.py` 逐档枚举 DAS 通过数值检查的 gate/down 组合，以完整路径的实测耗时选择基线。DAS 权重打包、运算编译和缓冲区分配在计时前完成。`paired_masked.py` 交替测量默认 `forward` 和选中的 DAS 路径，覆盖两个布局并检查数值与 padding。

原版 DAS 的 contiguous `asm1000` 在调用时用 `hipMalloc` 分配参数，HIP 拒绝在 capture 期间执行这一步。下列 graph 对照继续使用同一份 DAS 代码对象，并在 capture 前分配参数。脚本核对 DAS 两种启动方式的有效行 gate 输出和最终输出逐元素相同。

```bash
hipcc -std=c++17 --offload-arch=gfx936 -O2 -shared -fPIC \
  das_contiguous_graph.hip -o audit/libdas_contiguous_graph.so
python paired_masked.py --case-file spec_v41_flash_ep8_cases.json \
  --baseline-file audit/modes.json --pci-bus "$PCI_BUS" --pairs 96 \
  --graph --contiguous-asm-graph audit/libdas_contiguous_graph.so \
  --out audit/graph.json
```

## 双卡结果

2026-12-10 的全量复测覆盖任务书 B.1 的 28 档，每卡每档各做 96 对直接调用和 graph replay 计时，全部通过数值与 padding 检查。第 5、6 张卡直接调用分别有 **25/28**、**25/28** 档领先 DAS，graph replay 分别有 **25/28**、**25/28** 档领先。两种模式在两卡均领先的用例有 **25/28** 档，其中 contiguous 达标 **14/14** 档。 [直接调用结果](benchmarks/eager-summary.json) · [Graph replay 结果](benchmarks/graph-summary.json)

在 gfx936 的 E15/C64 masked 路径中，gate/up 按设备端 mask 搬运有效激活行，并用同一 TileLang 启动完成两路 MMAC 和 SwiGLU。两卡各做 192 对专项计时，直接调用相对上一版分别快 6.23、6.17 μs，graph replay 分别快 7.57、7.78 μs。

同一轮 96 对全量计时中，E15/C64 在第 5、6 张卡分别领先 DAS 9.87、9.21 μs（直接调用）和 6.82、6.95 μs（graph replay）。

表中差值单位为 μs，正值表示 TileLang 慢于 DAS。

| Shape | 直接调用第 5 / 6 张卡 | Graph replay 第 5 / 6 张卡 |
| --- | ---: | ---: |
| masked E6/C16 | 10.07 / 11.88 | 12.31 / 12.61 |
| masked E8/C32 | 28.67 / 28.67 | 30.11 / 29.86 |
| masked E11/C32 | 7.70 / 6.95 | 26.37 / 28.35 |

## E11/C32 双卡复测

gfx936 的 masked E11/C32 通过 TileLang 启动两段 HIP 设备代码。Gate/up 按设备端 mask 搬运有效激活行并融合 SwiGLU。Down 使用相邻权重行发射、LDS XOR3 布局和两组成组读取。原始 K-major 权重直接进入 `forward`，两卡都通过了修改设备端 mask 后的图回放和 padding 检查。

与上一版交替计时 96 对后，第 5、6 张卡的完整路径在直接调用中分别快 1.99、2.36 μs，在 graph replay 中分别快 3.15、2.73 μs。同轮专项图回放仍落后 DAS 23.27、23.65 μs。

第 5、6 张卡各完成任务书 28 档的直接调用和 graph replay 配对回归，每档每种模式计时 96 对。全量结果在两卡两种模式上均为 **25/28**，其中 contiguous **14/14**，masked **11/14**。所有用例通过数值和 padding 检查。未超过 DAS 的用例仍是 masked E6/C16、E8/C32 和 E11/C32。 [本轮逐档结果](benchmarks/e11-forward-summary.json)

## DAS Eager 基线复核

2026-12-11 在第 5、6 张卡用发布内核对任务书的 14 档 masked 用例补测 Eager。DAS `3910d3a` 和 `9091fc0` 的合法 gate/down 组合分别为 25 种和 16 种。每个候选做 8 对筛选，最快候选用 64 对与原组合确认，再与 TileLang 完整 `forward` 做 64 对比较。DAS 权重准备在计时外，TileLang 直接读取原始 K-major 权重。

两张卡对 `3910d3a` 均领先 11/14 档，对 `9091fc0` 均领先 12/14 档。要求同时快于两版时，两卡均为 **11/14**，落后的仍是 masked E6/C16、E8/C32 和 E11/C32。第 5 张卡的 E8/C32 在 `9091fc0` 上更快，其余两档和第 6 张卡的三个残余用例在 `3910d3a` 上更快，基线按逐卡逐档实测选择。 [Eager 逐档复核](benchmarks/das-eager-sweep-summary.json)

## DAS Graph 基线复核

2026-12-11 在同两张卡上复测了两版公开 DAS 的 14 档 masked Graph。每档在 `3910d3a` 和 `9091fc0` 分别评估 25 和 16 种通过检查的 gate/down 组合，每个候选先做 8 对筛选，再用 64 对计时与原组合确认。按每卡每档选两版实测中更强的基线后，两卡仍各有 **11/14** 档 masked 达标。两版 contiguous Graph 使用相同的 gfx936 代码对象，计入其 **14/14** 后，两卡各为 **25/28**。 [逐档模式与结果](benchmarks/das-graph-sweep-summary.json)

这次 Graph 复核实测了 `3910d3a` 和 `9091fc0`。公开主分支 `8036355` 的源码核对显示，174 个 BF16 grouped 相关文件的 Git blob 和该测试使用的 BF16 Python 分派逻辑与 `9091fc0` 一致。 [公开主分支提交](https://github.com/HYGON-AI/deepgemm-das/commit/803635524cbee1e977a6e316901f3c61ffe9eab0)

先在对应 DAS 版本下运行 `bench.py` 生成该版本的 `audit/modes.json`。下列命令复测 masked Graph。

```bash
python sweep_das_masked_graph.py --cases spec_v41_flash_ep8_cases.json \
  --modes audit/modes.json --pci-bus "$PCI_BUS" --screen-pairs 8 \
  --confirm-pairs 64 --out audit/das-graph-modes.json
```

## E11/C32 的稳态 LDS 等待

两种有效行分支的稳态 gate 投影按四条 LDS 向量读为一组，在 gfx936 上依次使用 `lgkmcnt(12)`、`lgkmcnt(8)`、`lgkmcnt(4)` 和 `lgkmcnt(0)`。原始 K-major 权重、FP32 累加顺序、融合 SwiGLU 和 down 沿用原路径。

任务书 mask 下，每卡每模式各做 192 对完整前向配对。第 5、6 张卡的 Eager 分别快 3.61、3.77 μs，Graph replay 分别快 3.61、3.70 μs。轮换和缩短 mask 后，两张卡的数值、padding 与回放检查均通过，完整前向均比上一版快。

两张卡通过了任务书全部 28 档的 BF16 数值和 padding 检查。每卡每档每模式 96 对计时中，Eager 与 Graph 都是 **25/28** 档领先 DAS，其中 contiguous **14/14**、masked **11/14**。E11/C32 的 Graph 回放仍比同轮 DAS 慢 21.16、22.59 μs。 [本版全量结果与机器码校验和](benchmarks/e11-lds-waits-summary.json)

## E8/C32 与 E11/C32 的 LDS 发布屏障复用

两个 masked gate 在 K512 稳态段使用四次工作组屏障。当前阶段的发布屏障也确认前一段的 LDS 读取已经结束，再发射下一块 A 或 gate 权重搬运。两阶段计算继续直接读取原始 K-major 权重。

发布入口每卡每模式各做 192 对正常前向。第 5、6 张卡的 E8/C32 Eager 分别比上一版快 1.20、0.98 μs，Graph 分别快 1.29、1.07 μs。E11/C32 的 Eager 分别快 3.41、3.93 μs，Graph 分别快 3.54、3.74 μs。两张卡均通过 BF16、padding 和变更 mask 后的回放验证。

两卡均通过 28 档全量数值与 padding 回归。每卡每档各做 96 对计时，Eager 和 Graph 都有 25/28 档领先 DAS。E8/C32 在 Graph 中仍慢 28.61、28.53 μs，E11/C32 慢 16.16、18.75 μs。 [全量回归与实际发布入口复测](benchmarks/c32-publication-reuse-summary.json)

## E8/C32 的短专家 gate/up

专家有效行数为 1 到 16 时，每条 wave 用自己的 LDS 槽交错搬运激活和两路权重，将八列 gate 和八列 up 合并到同一组 MMAC。计算当前权重时可搬运下一块激活，最后由 wave shuffle 配对两路结果并完成 SwiGLU。第 5、6 张卡均通过带 0、16、17 和 32 行的 BF16、padding 和修改 mask 回放检查。

任务书 mask 下，每卡每模式各做 128 对完整前向计时。第 5、6 张卡的 Eager 分别比 `5c44824` 快 3.74、1.62 μs，Graph 快 3.68、1.54 μs。通过正常入口编译的 gfx936 指令与专项计时版本一致。 [配对结果和全量回归](benchmarks/e8-short-gate-summary.json)

28 档全量回归中，25 档在两卡两种模式都超过 DAS `3910d3a`。E8/C32 的 Graph 在两卡均慢约 27.27 μs。第 5 张卡按先前筛出的组合复测 DAS `9091fc0`，Eager 仍慢 26.84 μs，Graph 慢 27.93 μs。

## E11/C32 的 down 累加布局

E11/C32 down 在 LDS 读取时调整列顺序，并交换 MMAC 的 A/W 操作数。单条 lane 持有同一行的四个相邻输出列。TileLang 用 gfx936 的 ILP 调度编译该阶段，继续接收原始 K-major 权重。

在正常前向上，每卡每模式各做 192 组交叉计时，每组包含两种执行顺序。与 `2198c6b` 相比，第 5、6 张卡的 Eager 分别快 0.38 和 0.45 μs，Graph 快 0.37 和 0.31 μs。发布入口生成的 gfx936 指令与专项计时版本一致。 [配对数据与发布回归](benchmarks/e11-transposed-down-ilp-summary.json)

任务书 28 档全量回归在两卡通过 BF16 数值和 padding 检查。每档每模式 96 对，Eager 两卡各有 26 档领先，Graph 两卡各有 25 档领先。两卡两种模式同时领先的用例有 25 档。E11/C32 的 Graph 在第 5、6 张卡分别落后 DAS `3910d3a` 17.62 和 18.13 μs。
