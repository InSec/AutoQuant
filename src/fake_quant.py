"""
高性能伪量化模块：支持 MinMax 和 SSZ 两种算法，W8A8/W4A8 per-channel 及 W8A8 per-group 精度模式。

设计要点：
- 所有量化参数计算均使用 PyTorch 向量化操作（广播），避免 Python 循环
- 支持堆叠权重（fused QKV、MoE）：形状 [stack, out, in] 或 [out, in]
- 中间张量（scale、zero_point、float_int）用后立即 del，降低内存峰值
- 最终量化权重存储在 CPU 上
"""
from typing import Literal, Optional, Tuple

import torch

from .utils import logger


QuantAlgo = Literal["minmax", "ssz"]
QuantMode = Literal["w8a8_per_channel", "w4a8_per_channel", "w8a8_per_group"]


# ──────────────────────────────────────────────
# 内部工具
# ──────────────────────────────────────────────

def _get_qrange(bits: int, symmetric: bool) -> Tuple[int, int]:
    """返回量化范围 (q_min, q_max)。"""
    if symmetric:
        q_max = 2 ** (bits - 1) - 1
        return -q_max, q_max
    else:
        return 0, 2**bits - 1


def _reshape_for_group(w: torch.Tensor, group_size: int) -> torch.Tensor:
    """
    将 [out, in] 或 [stack, out, in] 重塑为 [..., num_groups, group_size]，
    以便对每个 group 独立计算量化参数。
    """
    *leading, in_features = w.shape
    assert in_features % group_size == 0, \
        f"in_features={in_features} 不能被 group_size={group_size} 整除"
    num_groups = in_features // group_size
    return w.reshape(*leading, num_groups, group_size)


# ──────────────────────────────────────────────
# MinMax 量化参数计算
# ──────────────────────────────────────────────

def _minmax_scale_zero(
    w: torch.Tensor,
    bits: int,
    symmetric: bool,
    reduce_dim: int,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    沿 reduce_dim 计算 MinMax scale 和 zero_point。
    w 形状：[..., reduce_dim_size]（reduce_dim 为最后一维）
    返回 scale [..., 1]，zero_point [..., 1]（对称时为 None）。
    """
    q_min, q_max = _get_qrange(bits, symmetric)
    w_min = w.amin(dim=reduce_dim, keepdim=True)
    w_max = w.amax(dim=reduce_dim, keepdim=True)

    if symmetric:
        abs_max = torch.maximum(w_min.abs(), w_max.abs())
        scale = abs_max / q_max
        scale = scale.clamp(min=1e-8)
        del w_min, w_max, abs_max
        return scale, None
    else:
        scale = (w_max - w_min) / (q_max - q_min)
        scale = scale.clamp(min=1e-8)
        zero_point = (q_min - w_min / scale).round().clamp(q_min, q_max)
        del w_min, w_max
        return scale, zero_point


# ──────────────────────────────────────────────
# SSZ（Step-Size）量化参数计算
# ──────────────────────────────────────────────

def _ssz_scale_zero(
    w: torch.Tensor,
    bits: int,
    symmetric: bool,
    reduce_dim: int,
    percentile: float = 0.9999,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    SSZ：用分位数截断异常值后计算 scale，减少离群点影响。
    """
    q_min, q_max = _get_qrange(bits, symmetric)
    # 沿 reduce_dim 计算分位数（需要展平该维度）
    w_flat = w.flatten(start_dim=reduce_dim)  # [..., N]
    lo = torch.quantile(w_flat, 1 - percentile, dim=reduce_dim, keepdim=True)
    hi = torch.quantile(w_flat, percentile, dim=reduce_dim, keepdim=True)
    del w_flat

    if symmetric:
        abs_max = torch.maximum(lo.abs(), hi.abs())
        scale = abs_max / q_max
        scale = scale.clamp(min=1e-8)
        del lo, hi, abs_max
        return scale, None
    else:
        scale = (hi - lo) / (q_max - q_min)
        scale = scale.clamp(min=1e-8)
        zero_point = (q_min - lo / scale).round().clamp(q_min, q_max)
        del lo, hi
        return scale, zero_point


# ──────────────────────────────────────────────
# 核心伪量化函数
# ──────────────────────────────────────────────

def _fake_quantize(
    w: torch.Tensor,
    scale: torch.Tensor,
    zero_point: Optional[torch.Tensor],
    bits: int,
    symmetric: bool,
) -> torch.Tensor:
    """
    执行伪量化：float -> int（round+clamp）-> float（反量化）。
    所有操作向量化，无 Python 循环。
    """
    q_min, q_max = _get_qrange(bits, symmetric)
    if symmetric:
        w_int = (w / scale).round().clamp(q_min, q_max)
        w_fq = w_int * scale
    else:
        w_int = (w / scale + zero_point).round().clamp(q_min, q_max)
        w_fq = (w_int - zero_point) * scale
    del w_int
    return w_fq


# ──────────────────────────────────────────────
# 公开 API
# ──────────────────────────────────────────────

def fake_quantize_weight(
    w: torch.Tensor,
    mode: QuantMode = "w8a8_per_channel",
    algo: QuantAlgo = "minmax",
    group_size: int = 128,
    symmetric: bool = True,
) -> torch.Tensor:
    """
    对权重张量执行伪量化，返回 float 格式的量化模拟权重（存储在 CPU）。

    支持形状：
      - [out, in]：标准 2D 权重
      - [stack, out, in]：堆叠权重（fused QKV / MoE）

    Args:
        w:          权重张量（CPU 或 GPU 均可，结果强制返回 CPU）
        mode:       量化精度模式
        algo:       量化算法（minmax / ssz）
        group_size: per-group 模式下的分组大小
        symmetric:  是否使用对称量化
    """
    assert w.dim() in (2, 3), f"权重维度应为 2 或 3，实际为 {w.dim()}"
    orig_dtype = w.dtype
    w = w.float()  # 统一用 float32 计算

    scale_fn = _minmax_scale_zero if algo == "minmax" else _ssz_scale_zero

    if mode == "w8a8_per_channel":
        # per output-channel：reduce 沿最后一维（in_features）
        # 形状 [out, in] 或 [stack, out, in]，reduce_dim=-1
        scale, zp = scale_fn(w, bits=8, symmetric=symmetric, reduce_dim=-1)
        w_fq = _fake_quantize(w, scale, zp, bits=8, symmetric=symmetric)
        del scale, zp

    elif mode == "w4a8_per_channel":
        # 4-bit 权重，per output-channel
        scale, zp = scale_fn(w, bits=4, symmetric=symmetric, reduce_dim=-1)
        w_fq = _fake_quantize(w, scale, zp, bits=4, symmetric=symmetric)
        del scale, zp

    elif mode == "w8a8_per_group":
        # per-group：将 in_features 分组后独立量化
        # 重塑为 [..., num_groups, group_size]
        w_grouped = _reshape_for_group(w, group_size)
        # reduce_dim=-1（group_size 维度）
        scale, zp = scale_fn(w_grouped, bits=8, symmetric=symmetric, reduce_dim=-1)
        w_fq_grouped = _fake_quantize(w_grouped, scale, zp, bits=8, symmetric=symmetric)
        del w_grouped, scale, zp
        # 恢复原始形状
        w_fq = w_fq_grouped.reshape(w.shape)
        del w_fq_grouped

    else:
        raise ValueError(f"未知量化模式: {mode}")

    del w
    result = w_fq.to(dtype=orig_dtype, device="cpu")
    del w_fq
    logger.debug(f"fake_quantize_weight 完成：mode={mode}, algo={algo}, shape={result.shape}")
    return result


def fake_quantize_activation(
    x: torch.Tensor,
    algo: QuantAlgo = "minmax",
    symmetric: bool = True,
) -> torch.Tensor:
    """
    对激活值执行 8-bit per-tensor 伪量化。
    x 形状任意，结果返回 CPU float。
    """
    orig_dtype = x.dtype
    x = x.float()
    scale_fn = _minmax_scale_zero if algo == "minmax" else _ssz_scale_zero

    # per-tensor：将 x 展平后计算全局 scale
    x_flat = x.flatten().unsqueeze(0)  # [1, N]
    scale, zp = scale_fn(x_flat, bits=8, symmetric=symmetric, reduce_dim=-1)
    del x_flat

    # 广播回原始形状
    x_fq = _fake_quantize(x, scale, zp, bits=8, symmetric=symmetric)
    del scale, zp, x
    return x_fq.to(dtype=orig_dtype, device="cpu")
