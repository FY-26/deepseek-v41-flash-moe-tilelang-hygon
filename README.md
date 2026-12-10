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

## 双卡结果

2026-12-10 的全量复测在第 5、6 张 gfx936 卡上分别执行。两张卡各有 **23/28 档**在直接调用配对中位数上领先 DAS。表中为未领先的五档，单位为 μs。

| Masked shape | 第 5 张卡落后 | 第 6 张卡落后 |
| --- | ---: | ---: |
| E6/C16 | 13.259 | 12.920 |
| E8/C32 | 32.866 | 32.227 |
| E11/C32 | 13.454 | 11.460 |
| E15/C64 | 2.487 | 2.061 |
| E19/C64 | 0.047 | 0.159 |

本轮完整 graph replay 在进入首个 contiguous 用例时发生段错误，两张卡均只完成了首个 masked 用例。上表仅使用完成的 28 档直接调用配对数据。 [完整路径配对汇总](benchmarks/eager-summary.json)
