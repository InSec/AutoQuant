"""
Hook 系统：捕获 Transformer decoder 层中的中间激活值。

命名约定：
  r0  - input_layernorm 的输入（block 起点）
  r1  - post_attention_layernorm 的输入（Attention + 残差后）
  r2' - MLP 输出（加残差前），仅用于计算 r2 = r1 + r2'，不直接保存
  r2  - 最终残差输出（r1 + r2'），保存到磁盘

采集模式：
  Mode 1 (layer-wise/稀疏)：所有层采集 r0，仅最后一层采集 r1 和 r2
  Mode 2 (module-wise/密集)：所有层采集 r0 和 r1，仅最后一层采集 r2

批处理说明：
  每次 forward 捕获的 tensor 形状为 [batch, seq, hidden]。
  多个 batch 的结果沿 dim=0 拼接，最终保存为单个文件（包含所有校准样本）。
"""
import os
from typing import Dict, List, Literal, Optional

import torch

from .utils import logger


CollectMode = Literal["layer_wise", "module_wise"]


def _find_submodule(layer: torch.nn.Module, candidates: list[str]) -> Optional[torch.nn.Module]:
    """按候选属性名列表查找子模块，返回第一个匹配项。"""
    for name in candidates:
        mod = layer
        try:
            for part in name.split("."):
                mod = getattr(mod, part)
            return mod
        except AttributeError:
            continue
    return None


def _get_input_layernorm(layer: torch.nn.Module) -> Optional[torch.nn.Module]:
    return _find_submodule(layer, [
        "input_layernorm", "ln_1", "norm1", "self_attn_layer_norm", "input_norm"
    ])


def _get_post_attn_layernorm(layer: torch.nn.Module) -> Optional[torch.nn.Module]:
    return _find_submodule(layer, [
        "post_attention_layernorm", "ln_2", "norm2", "final_layer_norm", "post_attn_norm"
    ])


def _get_mlp(layer: torch.nn.Module) -> Optional[torch.nn.Module]:
    return _find_submodule(layer, [
        "mlp", "feed_forward", "ffn", "fc2_block"
    ])


class ActivationCollector:
    """
    管理单层的激活采集 hook，支持跨多个 batch 的累积采集。
    每次 forward 后调用 accumulate()，所有 batch 处理完后调用 flush() 落盘。
    r2 由 r1 + r2'（MLP输出）计算得到，r2' 不直接落盘。
    """

    def __init__(self, layer_idx: int, save_dir: str, collect_r1: bool, collect_r2: bool):
        self.layer_idx = layer_idx
        self.save_dir = os.path.join(save_dir, f"layer{layer_idx}")
        self.collect_r1 = collect_r1
        self.collect_r2 = collect_r2
        self._handles: list = []
        # 当前 batch 的原始捕获（每次 forward 覆盖）
        self._captured: Dict[str, torch.Tensor] = {}
        # 跨 batch 的累积列表
        self._accum: Dict[str, List[torch.Tensor]] = {}

    def register(self, layer: torch.nn.Module):
        """在给定层上注册 hook。"""
        os.makedirs(self.save_dir, exist_ok=True)

        ln_in = _get_input_layernorm(layer)
        if ln_in is not None:
            self._handles.append(ln_in.register_forward_hook(self._make_hook("r0")))
        else:
            logger.warning(f"层 {self.layer_idx}：未找到 input_layernorm，r0 将缺失")

        if self.collect_r1 or self.collect_r2:
            ln_post = _get_post_attn_layernorm(layer)
            if ln_post is not None:
                self._handles.append(ln_post.register_forward_hook(self._make_hook("r1")))
            else:
                logger.warning(f"层 {self.layer_idx}：未找到 post_attention_layernorm，r1/r2 将缺失")

        if self.collect_r2:
            mlp = _get_mlp(layer)
            if mlp is not None:
                self._handles.append(mlp.register_forward_hook(self._make_hook("r2_prime")))
            else:
                logger.warning(f"层 {self.layer_idx}：未找到 mlp，r2 将缺失")

    def _make_hook(self, key: str):
        def hook(module, input, output):
            if key in ("r0", "r1"):
                t = input[0] if isinstance(input, tuple) else input
            else:
                t = output[0] if isinstance(output, tuple) else output
            # 每次 forward 覆盖当前 batch 的捕获值
            self._captured[key] = t.detach().cpu()
        return hook

    def accumulate(self):
        """
        将当前 batch 的捕获值计算并追加到累积列表。
        需在每个 batch 的 forward 完成后调用。
        """
        if "r0" in self._captured:
            self._accum.setdefault("r0", []).append(self._captured.pop("r0"))

        if "r1" in self._captured:
            r1 = self._captured.pop("r1")
            if self.collect_r1:
                self._accum.setdefault("r1", []).append(r1.clone())
            # 计算 r2 = r1 + r2'
            if "r2_prime" in self._captured:
                r2_prime = self._captured.pop("r2_prime")
                r2 = r1 + r2_prime
                del r2_prime
                self._accum.setdefault("r2", []).append(r2)
                if not self.collect_r1:
                    del r1

        self._captured.clear()

    def flush(self):
        """
        将所有累积的 tensor 沿 dim=0 拼接后保存到磁盘，并释放内存。
        最终文件包含所有校准样本的激活（形状 [N_samples, seq, hidden]）。
        """
        for key, tensors in self._accum.items():
            merged = torch.cat(tensors, dim=0)
            torch.save(merged, os.path.join(self.save_dir, f"{key}.pt"))
            logger.debug(
                f"已保存 layer{self.layer_idx}/{key}.pt，shape={merged.shape}"
            )
            del merged, tensors
        self._accum.clear()

    def remove(self):
        """移除所有 hook。"""
        for h in self._handles:
            h.remove()
        self._handles.clear()


def build_collectors(
    num_layers: int,
    save_dir: str,
    mode: CollectMode,
) -> Dict[int, ActivationCollector]:
    """
    根据采集模式构建每层的 ActivationCollector 映射。

    Mode 1 (layer_wise)：
      - 所有层：r0
      - 最后一层：r0 + r1 + r2（= r1 + r2'）

    Mode 2 (module_wise)：
      - 所有层：r0 + r1
      - 最后一层：r0 + r1 + r2（= r1 + r2'）
    """
    last = num_layers - 1
    collectors = {}
    for i in range(num_layers):
        is_last = (i == last)
        if mode == "layer_wise":
            collect_r1 = is_last
            collect_r2 = is_last
        else:  # module_wise
            collect_r1 = True
            collect_r2 = is_last
        collectors[i] = ActivationCollector(i, save_dir, collect_r1, collect_r2)
    return collectors
