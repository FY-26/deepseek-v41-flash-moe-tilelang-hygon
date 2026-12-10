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
  --baseline-file audit/modes.json --pci-bus "$PCI_BUS" --pairs 48 \
  --out audit/eager.json
```

`bench.py` 逐档枚举 DAS 通过数值检查的 gate/down 组合，以完整路径的实测耗时选择基线。DAS 权重打包、运算编译和缓冲区分配在计时前完成。`paired_masked.py` 交替测量默认 `forward` 和选中的 DAS 路径，覆盖两个布局并检查数值与 padding。

原版 DAS 的 contiguous `asm1000` 在调用时用 `hipMalloc` 分配参数，HIP 拒绝在 capture 期间执行这一步。下列 graph 对照继续使用同一份 DAS 代码对象，并在 capture 前分配参数。脚本核对 DAS 两种启动方式的有效行 gate 输出和最终输出逐元素相同。

```bash
hipcc -std=c++17 --offload-arch=gfx936 -O2 -shared -fPIC \
  das_contiguous_graph.hip -o audit/libdas_contiguous_graph.so
python paired_masked.py --case-file spec_v41_flash_ep8_cases.json \
  --baseline-file audit/modes.json --pci-bus "$PCI_BUS" --pairs 48 \
  --graph --contiguous-asm-graph audit/libdas_contiguous_graph.so \
  --out audit/graph.json
```

## 双卡结果

2026-12-10 的全量复测覆盖任务书 B.1 的 28 档，每卡每档各做 48 对直接调用和 graph replay 计时，全部通过数值与 padding 检查。第 5、6 张卡直接调用分别有 **25/28**、**25/28** 档领先 DAS，graph replay 分别有 **25/28**、**24/28** 档领先。两种模式在两卡均领先的用例有 **24/28** 档，其中 contiguous 达标 **14/14** 档。 [直接调用结果](benchmarks/eager-summary.json) · [Graph replay 结果](benchmarks/graph-summary.json)

此前的小行数分块复测中，contiguous 的 E3/C16、E6/C16、E8/C32 在两张卡的 graph replay 分别领先 DAS 约 117、306、255 μs。

Masked E15/C64 与 E19/C64 的固定 tile 组合在模块加载时构造。双卡专项复测各做 192 对直接调用，相比上一版，E15/C64 快 2.83、2.68 μs，E19/C64 快 4.05、3.64 μs。两个 GEMM 的 GPU 内核保持相同，gate/up 中间输出和 down 最终输出逐元素一致。

表中差值单位为 μs，正值表示 TileLang 慢于 DAS。

| Masked shape | 直接调用第 5 / 6 张卡 | Graph replay 第 5 / 6 张卡 |
| --- | ---: | ---: |
| E6/C16 | 13.07 / 13.95 | 12.59 / 12.67 |
| E8/C32 | 33.17 / 34.73 | 29.93 / 30.60 |
| E11/C32 | 13.79 / 14.07 | 26.78 / 26.31 |
| E15/C64 | 领先 / 领先 | 领先 / 0.49 |

两档 masked C64 使用同一入口、同一输入和同一 DAS 组合追加 192 对 graph replay。第 5、6 张卡上，E15/C64 分别领先 5.39、7.17 μs，E19/C64 分别领先 4.30、2.32 μs。将补测样本与全量复测中对应的 48 对合并后，E15/C64 的配对中位收益为 4.63、5.68 μs。上表和全量达标数仍采用同一轮 48 对复测。
