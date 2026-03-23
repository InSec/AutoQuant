"""
主编排器（Layer-Major 执行策略）：
1. 预处理：一次性计算所有样本的 embedding 和全局 kwargs，常驻内存
2. 外层循环按层迭代（Layer 0 → N-1），每层权重只加载/卸载一次
3. 内层循环按 batch_size 分批处理所有样本，hook 累积激活
4. 每层处理完毕后 flush 落盘，释放该层权重
"""

import gc
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
from transformers import AutoTokenizer

from .hooks import CollectMode, ActivationCollector, build_collectors
from .loader import LazyModelLoader
from .utils import get_data_generator, logger, timer, memory_monitor


# ──────────────────────────────────────────────
# Catcher：捕获 decoder 层的全局输入参数
# ──────────────────────────────────────────────


class _AbortForward(Exception):
    """用于中断前向传播的哨兵异常。"""


class _ArgCatcher(torch.nn.Module):
    """替换第一个 decoder 层，捕获其输入参数后立即中断前向传播。"""

    def __init__(self):
        super().__init__()
        self.captured_kwargs: Optional[dict] = None

    def forward(self, *args, **kwargs):
        self.captured_kwargs = kwargs
        raise _AbortForward()


def _capture_layer_kwargs(loader: LazyModelLoader, input_ids: torch.Tensor) -> Dict:
    """
    用 Catcher 替换第一层，执行一次前向传播以捕获 decoder 层的全局 kwargs。
    仅需对单个样本执行一次，kwargs（attention_mask、position_ids 等）对所有样本通用。
    """
    loader.load_layer(0)
    catcher = _ArgCatcher()

    setattr(
        loader._layer_parent,
        loader._layer_attr,
        torch.nn.ModuleList([catcher] + list(loader._layers[1:])),
    )
    try:
        with torch.no_grad():
            loader.model(input_ids)
    except _AbortForward:
        pass
    finally:
        setattr(loader._layer_parent, loader._layer_attr, loader._layers)

    kwargs = {
        k: v for k, v in (catcher.captured_kwargs or {}).items() if k != "hidden_states"
    }
    loader.unload_layer(0)
    return kwargs


def _get_embed_module(loader: LazyModelLoader) -> torch.nn.Module:
    """获取 embedding 模块，兼容不同架构。"""
    model = loader.model
    get_embed = getattr(model, "get_input_embeddings", None)
    if callable(get_embed):
        return get_embed()
    for attr_path in ("model.embed_tokens", "transformer.wte", "gpt_neox.embed_in"):
        obj = model
        try:
            for part in attr_path.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise RuntimeError("无法定位 embedding 模块")


# ──────────────────────────────────────────────
# 配置
# ──────────────────────────────────────────────


@dataclass
class RunConfig:
    model_path: str
    save_dir: str = "tensors"
    mode: CollectMode = "layer_wise"
    # 数据源配置
    data_source: str = "dummy"
    seq_len: int = 128
    n_samples: int = 128
    data_path: Optional[str] = None
    text_key: str = "text"
    seed: int = 42
    # 批处理大小（内层循环每次送入一层的样本数）
    batch_size: int = 32


# ──────────────────────────────────────────────
# 主运行器（Layer-Major）
# ──────────────────────────────────────────────


def run(cfg: RunConfig):
    """
    Layer-Major 执行流程：
      Phase 1 - 预处理：收集所有样本的 input_ids，计算全量 hidden_states（embeddings）
                        和全局 layer kwargs（只需一次 Catcher forward）
      Phase 2 - 逐层处理：对每一层，加载权重 → 分 batch 处理全部样本 → flush 激活 → 卸载权重
                          每层权重仅 IO 一次，消除 N_samples 倍的重复加载开销
    """
    loader = LazyModelLoader(cfg.model_path)
    num_layers = loader.num_layers

    # ── Phase 1：预处理 ──────────────────────────
    logger.info("Phase 1：预处理输入数据...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_path)
    except Exception:
        tokenizer = None

    # 收集所有 input_ids（列表，每项形状 [1, seq_len]）
    all_input_ids: List[torch.Tensor] = list(
        get_data_generator(
            source=cfg.data_source,
            vocab_size=loader.config.vocab_size,
            seq_len=cfg.seq_len,
            n_samples=cfg.n_samples,
            tokenizer=tokenizer,
            data_path=cfg.data_path,
            text_key=cfg.text_key,
            seed=cfg.seed,
        )
    )
    n_samples = len(all_input_ids)
    logger.info(f"共 {n_samples} 个样本，batch_size={cfg.batch_size}")

    # 用第一个样本捕获全局 kwargs（attention_mask、position_ids 等）
    # 这些 kwargs 对所有样本形状相同，可复用（seq_len 固定）
    layer_kwargs = _capture_layer_kwargs(loader, all_input_ids[0])

    # 计算所有样本的初始 hidden_states（embedding 输出）
    # 形状：[n_samples, seq_len, hidden_size]，常驻内存
    embed_module = _get_embed_module(loader)
    with timer("embedding 预计算"), torch.no_grad():
        # 拼接所有 input_ids 后批量过 embedding，避免逐样本循环
        all_ids_cat = torch.cat(all_input_ids, dim=0)  # [N, seq_len]
        all_hidden: torch.Tensor = embed_module(all_ids_cat)  # [N, seq_len, H]
        del all_ids_cat
    logger.info(f"embedding 预计算完成，hidden_states shape={all_hidden.shape}")

    # ── Phase 2：Layer-Major 逐层处理 ────────────
    collectors: Dict[int, ActivationCollector] = build_collectors(
        num_layers, cfg.save_dir, cfg.mode
    )

    # all_hidden 在层间传递，每层处理完后原地更新
    # 形状始终为 [N, seq_len, H]
    for layer_idx in range(num_layers):
        with timer(f"层 {layer_idx}"), memory_monitor(f"层 {layer_idx}"):
            logger.info(f"[层 {layer_idx}/{num_layers - 1}] 加载权重...")

            with loader.layer_context(layer_idx) as layer:
                collector = collectors[layer_idx]
                collector.register(layer)

                # 分 batch 处理所有样本，避免一次性占用过多内存
                next_hidden_list: List[torch.Tensor] = []

                for batch_start in range(0, n_samples, cfg.batch_size):
                    batch_end = min(batch_start + cfg.batch_size, n_samples)
                    # 取当前 batch 的 hidden_states
                    h_batch = all_hidden[batch_start:batch_end]  # [B, seq, H]

                    # 将标量/1D kwargs 广播到当前 batch size
                    batch_kwargs = _adapt_kwargs(layer_kwargs, batch_end - batch_start)

                    with torch.no_grad():
                        output = layer(h_batch, **batch_kwargs)

                    # 更新 hidden_states（取输出第一个 tensor）
                    h_out = output[0] if isinstance(output, tuple) else output
                    next_hidden_list.append(h_out.detach().cpu())

                    # 累积当前 batch 的激活
                    collector.accumulate()

                    del h_batch, output, h_out, batch_kwargs

                # 将所有 batch 的输出拼接，作为下一层的输入
                del all_hidden
                all_hidden = torch.cat(next_hidden_list, dim=0)
                del next_hidden_list
                gc.collect()

                # 落盘并释放累积的激活
                collector.flush()
                collector.remove()

            logger.info(f"[层 {layer_idx}/{num_layers - 1}] 完成，权重已卸载")

    del all_hidden
    gc.collect()
    logger.info(f"全部完成，激活已保存至 {cfg.save_dir}/")


def _adapt_kwargs(layer_kwargs: Dict, batch_size: int) -> Dict:
    """
    将 Catcher 捕获的 kwargs（基于单样本）适配到当前 batch size。
    对于形状含 batch 维度的 tensor，沿 dim=0 重复；标量/None 直接透传。
    """
    adapted = {}
    for k, v in layer_kwargs.items():
        if isinstance(v, torch.Tensor) and v.dim() >= 1 and v.shape[0] == 1:
            # 将 batch=1 的 tensor 扩展到当前 batch size
            adapted[k] = v.expand(batch_size, *v.shape[1:])
        else:
            adapted[k] = v
    return adapted


# ──────────────────────────────────────────────
# CLI 入口
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Transformer 激活采集工具（Layer-Major）"
    )
    parser.add_argument("model_path", help="HuggingFace 模型路径或名称")
    parser.add_argument("--save-dir", default="tensors")
    parser.add_argument(
        "--mode", choices=["layer_wise", "module_wise"], default="layer_wise"
    )
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--n-samples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--data-source", choices=["dummy", "txt", "json", "jsonl"], default="dummy"
    )
    parser.add_argument("--data-path", default=None)
    args = parser.parse_args()

    cfg = RunConfig(
        model_path=args.model_path,
        save_dir=args.save_dir,
        mode=args.mode,
        seq_len=args.seq_len,
        n_samples=args.n_samples,
        batch_size=args.batch_size,
        data_source=args.data_source,
        data_path=args.data_path,
    )
    run(cfg)
