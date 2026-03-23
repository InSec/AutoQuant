"""
工具函数：全局 logger、资源监控、数据生成器（支持 dummy/txt/json/jsonl）。
"""

import gc
import json
import logging
import os
import time
from contextlib import contextmanager
from typing import Iterator, List, Optional

import torch
from transformers import PreTrainedTokenizer

# ──────────────────────────────────────────────
# 全局 Logger
# ──────────────────────────────────────────────


def _build_logger() -> logging.Logger:
    _logger = logging.getLogger("transformer_analyzer")
    if not _logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", datefmt="%H:%M:%S"))
        _logger.addHandler(handler)
    _logger.setLevel(logging.INFO)
    return _logger


logger = _build_logger()


# ──────────────────────────────────────────────
# 资源监控
# ──────────────────────────────────────────────


@contextmanager
def timer(tag: str = ""):
    """计时上下文管理器，退出时打印耗时。"""
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        logger.info(f"[耗时] {tag}: {elapsed:.3f}s")


@contextmanager
def memory_monitor(tag: str = ""):
    """
    监控 CPU RAM 和 GPU VRAM（若可用）的使用量（当前值与峰值）。
    依赖 psutil（CPU）和 torch.cuda（GPU）。
    """
    try:
        import psutil

        proc = psutil.Process(os.getpid())
        cpu_before = proc.memory_info().rss / 1024**2  # MB
    except ImportError:
        proc = None
        cpu_before = 0.0
        logger.warning("psutil 未安装，CPU 内存监控不可用")

    has_gpu = torch.cuda.is_available()
    if has_gpu:
        torch.cuda.reset_peak_memory_stats()
        gpu_before = torch.cuda.memory_allocated() / 1024**2

    try:
        yield
    finally:
        if proc is not None:
            cpu_after = proc.memory_info().rss / 1024**2
            logger.info(f"[内存/{tag}] CPU RAM: 当前={cpu_after:.1f}MB, 增量={cpu_after - cpu_before:+.1f}MB")
        if has_gpu:
            gpu_after = torch.cuda.memory_allocated() / 1024**2
            gpu_peak = torch.cuda.max_memory_allocated() / 1024**2
            logger.info(
                f"[内存/{tag}] GPU VRAM: 当前={gpu_after:.1f}MB, "
                f"增量={gpu_after - gpu_before:+.1f}MB, 峰值={gpu_peak:.1f}MB"
            )


# ──────────────────────────────────────────────
# 数据生成器
# ──────────────────────────────────────────────


def dummy_data_generator(
    vocab_size: int,
    seq_len: int,
    n_samples: int,
    seed: int = 42,
) -> Iterator[torch.Tensor]:
    """生成随机 token ID，形状 (1, seq_len)。"""
    rng = torch.Generator()
    rng.manual_seed(seed)
    for _ in range(n_samples):
        yield torch.randint(0, vocab_size, (1, seq_len), generator=rng)


def _tokenize_and_pad(
    text: str,
    tokenizer: PreTrainedTokenizer,
    seq_len: int,
) -> torch.Tensor:
    """将文本 tokenize 并截断/填充到 seq_len，返回 (1, seq_len) tensor。"""
    ids = tokenizer.encode(text.strip(), add_special_tokens=True)
    ids = ids[:seq_len]
    ids += [tokenizer.pad_token_id or 0] * (seq_len - len(ids))
    return torch.tensor(ids, dtype=torch.long).unsqueeze(0)


def txt_data_generator(
    path: str,
    tokenizer: PreTrainedTokenizer,
    seq_len: int,
    n_samples: Optional[int] = None,
) -> Iterator[torch.Tensor]:
    """从 .txt 文件逐行读取并 tokenize。"""
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        if n_samples is not None and i >= n_samples:
            break
        yield _tokenize_and_pad(line, tokenizer, seq_len)


def json_data_generator(
    path: str,
    tokenizer: PreTrainedTokenizer,
    seq_len: int,
    text_key: str = "text",
    n_samples: Optional[int] = None,
) -> Iterator[torch.Tensor]:
    """从 .json（列表格式）读取文本字段并 tokenize。"""
    with open(path, "r", encoding="utf-8") as f:
        data: List[dict] = json.load(f)
    for i, item in enumerate(data):
        if n_samples is not None and i >= n_samples:
            break
        yield _tokenize_and_pad(item[text_key], tokenizer, seq_len)


def jsonl_data_generator(
    path: str,
    tokenizer: PreTrainedTokenizer,
    seq_len: int,
    text_key: str = "text",
    n_samples: Optional[int] = None,
) -> Iterator[torch.Tensor]:
    """从 .jsonl 文件逐行读取 JSON 对象并 tokenize（流式，内存友好）。"""
    count = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if n_samples is not None and count >= n_samples:
                break
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            yield _tokenize_and_pad(item[text_key], tokenizer, seq_len)
            count += 1


def get_data_generator(
    source: str = "dummy",
    vocab_size: int = 32000,
    seq_len: int = 128,
    n_samples: int = 1,
    tokenizer: Optional[PreTrainedTokenizer] = None,
    data_path: Optional[str] = None,
    text_key: str = "text",
    seed: int = 42,
) -> Iterator[torch.Tensor]:
    """
    统一数据生成器入口。
    source: 'dummy' | 'txt' | 'json' | 'jsonl'
    """
    if source == "dummy":
        return dummy_data_generator(vocab_size, seq_len, n_samples, seed)
    assert tokenizer and data_path, f"{source} 模式需要 tokenizer 和 data_path"
    if source == "txt":
        return txt_data_generator(data_path, tokenizer, seq_len, n_samples)
    elif source == "json":
        return json_data_generator(data_path, tokenizer, seq_len, text_key, n_samples)
    elif source == "jsonl":
        return jsonl_data_generator(data_path, tokenizer, seq_len, text_key, n_samples)
    else:
        raise ValueError(f"未知数据源: {source}")


# ──────────────────────────────────────────────
# 内存管理
# ──────────────────────────────────────────────


def free_memory(*tensors):
    """删除张量引用并触发 GC。"""
    for t in tensors:
        del t
    gc.collect()


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)
