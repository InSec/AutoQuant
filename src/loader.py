"""
懒加载模型框架：仅在需要时将单层权重加载到 CPU，其余时间保持 meta 设备状态。
"""

import gc
import contextlib
from typing import Optional

import torch
from accelerate import init_empty_weights, load_checkpoint_and_dispatch
from transformers import AutoConfig, AutoModelForCausalLM
from .utils import logger


def _find_decoder_layers(model):
    """
    自动探测模型中的 decoder 层列表（兼容 Llama/Qwen/Mistral 等架构）。
    返回 (parent_module, attr_name, layers_list)。
    """
    # 常见属性路径：model.layers / model.decoder.layers / transformer.h
    candidates = [
        ("model", "layers"),
        ("model", "decoder", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
    ]
    for path in candidates:
        obj = model
        try:
            for attr in path[:-1]:
                obj = getattr(obj, attr)
            layers = getattr(obj, path[-1])
            if isinstance(layers, torch.nn.ModuleList) and len(layers) > 0:
                return obj, path[-1], layers
        except AttributeError:
            continue
    raise RuntimeError("无法自动定位 decoder 层，请检查模型结构。")


class LazyModelLoader:
    """
    懒加载器：
    - 非 decoder 组件（embedding、final norm、lm_head）常驻 CPU。
    - decoder 层默认保持 meta 状态，按需加载/卸载。
    """

    def __init__(self, model_path: str):
        self.model_path = model_path
        self.config = AutoConfig.from_pretrained(model_path)
        if hasattr(self.config, "text_config"):
            self.config = self.config.text_config

        # 用 meta 设备初始化完整模型结构（不占用实际内存）
        with init_empty_weights():
            self.model = AutoModelForCausalLM.from_config(self.config)
        self.model.eval()
        logger.info("模型结构初始化完成，使用 meta 设备，未加载权重")

        # 定位 decoder 层容器
        logger.info("正在定位 decoder 层...")
        self._layer_parent, self._layer_attr, self._layers = _find_decoder_layers(
            self.model
        )
        logger.info(f"成功定位 decoder 层，共 {len(self._layers)} 层")
        self.num_layers = len(self._layers)

        # 记录当前已加载的层索引（None 表示无）
        self._loaded_idx: Optional[int] = None

        # 加载非 decoder 组件到 CPU
        self._load_non_decoder_weights()

    def _load_non_decoder_weights(self):
        """将 embedding、final norm、lm_head 等非 decoder 权重加载到 CPU。"""
        # 使用 accelerate 按模块名过滤加载
        # 先收集需要跳过的模块名前缀（即所有 decoder 层）
        layer_prefix = f"{self._layer_attr}"  # e.g. "layers"

        # 通过 load_checkpoint_and_dispatch 仅映射非 decoder 部分到 cpu
        # 构造 device_map：非 decoder -> cpu，decoder -> meta（不加载）
        device_map = {}
        for name, _ in self.model.named_modules():
            if name is None or name == "" or name == "model":
                continue
            # 跳过 decoder 层本身（它们将按需加载）
            parts = name.split(".")
            # 检查是否属于 decoder 层路径
            is_decoder = False
            for i, part in enumerate(parts):
                if part == self._layer_attr:
                    is_decoder = True
                    break
            if not is_decoder:
                logger.info(f"加载非 decoder 组件：{name}")
                device_map[name] = "cpu"
            else:
                device_map[name] = "meta"
        logger.info(
            f"Device map 覆盖率: {len(device_map)} / {len(list(self.model.named_parameters()))}"
        )
        logger.info(
            f"{set(device_map.keys()) - set(list(self.model.named_parameters()))} 模块未在 device_map 中明确指定，默认为 meta"
        )
        # 实际加载：使用 accelerate 的 load_checkpoint_and_dispatch
        # 注意：这里只加载非 decoder 权重，decoder 层保持 meta
        try:
            load_checkpoint_and_dispatch(
                self.model,
                self.model_path,
                device_map=device_map,
                no_split_module_classes=[type(self._layers[0]).__name__],
            )
        except Exception as e:
            logger.warning(
                f"load_checkpoint_and_dispatch 失败（{e}），回退到手动分片加载"
            )
            self._load_non_decoder_weights_manual()

        logger.info("非 decoder 权重加载完成，decoder 层保持 meta 状态")

    def _load_non_decoder_weights_manual(self):
        """
        手动从 checkpoint 分片中提取非 decoder 权重并加载到 CPU。
        逐分片读取，过滤掉 decoder 层的键，避免将完整模型载入内存。
        """
        import os
        from safetensors.torch import load_file as st_load

        decoder_prefix = self._get_decoder_prefix()

        st_files = sorted(
            f for f in os.listdir(self.model_path) if f.endswith(".safetensors")
        )
        bin_files = sorted(
            f
            for f in os.listdir(self.model_path)
            if f.startswith("pytorch_model") and f.endswith(".bin")
        )
        files = st_files if st_files else bin_files
        if not files:
            raise FileNotFoundError(
                f"在 {self.model_path} 中未找到 safetensors 或 pytorch_model.bin 文件"
            )

        shard_loader = (
            st_load
            if st_files
            else lambda p: torch.load(p, map_location="cpu", weights_only=True)
        )

        non_decoder_sd = {}
        for fname in files:
            shard = shard_loader(os.path.join(self.model_path, fname))
            for k, v in shard.items():
                if not k.startswith(decoder_prefix):
                    non_decoder_sd[k] = v
            del shard

        self.model.load_state_dict(non_decoder_sd, strict=False, assign=True)
        del non_decoder_sd
        gc.collect()

    def _get_decoder_prefix(self) -> str:
        """返回 decoder 层在 state_dict 中的键前缀，例如 'model.layers.'"""
        # 找到 _layer_parent 在模型中的路径
        for name, mod in self.model.named_modules():
            if mod is self._layer_parent:
                return f"{name}.{self._layer_attr}." if name else f"{self._layer_attr}."
        return f"{self._layer_attr}."

    def load_layer(self, idx: int):
        """将第 idx 个 decoder 层的权重从磁盘加载到 CPU。"""
        if self._loaded_idx == idx:
            return
        # 先卸载当前层
        if self._loaded_idx is not None:
            self.unload_layer(self._loaded_idx)

        prefix = self._get_decoder_prefix()
        layer_key_prefix = f"{prefix}{idx}."

        # 从完整 checkpoint 中只读取该层的权重
        # 使用 torch.load 配合 mmap 减少内存峰值
        sd = self._load_layer_state_dict(idx, layer_key_prefix)
        self._layers[idx].load_state_dict(sd, strict=True, assign=True)
        self._layers[idx].to("cpu")
        self._loaded_idx = idx

    def _load_layer_state_dict(self, idx: int, prefix: str) -> dict:
        """从 checkpoint 文件中提取单层权重。"""
        import os
        from safetensors.torch import load_file as st_load

        # 优先 safetensors，其次 pytorch_model.bin
        st_files = sorted(
            [f for f in os.listdir(self.model_path) if f.endswith(".safetensors")]
        )
        bin_files = sorted(
            [
                f
                for f in os.listdir(self.model_path)
                if f.startswith("pytorch_model") and f.endswith(".bin")
            ]
        )

        layer_sd = {}
        files = st_files if st_files else bin_files
        loader = (
            st_load
            if st_files
            else lambda p: torch.load(p, map_location="cpu", weights_only=True)
        )

        for fname in files:
            fpath = os.path.join(self.model_path, fname)
            shard = loader(fpath)
            for k, v in shard.items():
                if k.startswith(prefix):
                    # 去掉前缀，得到层内部的 key
                    layer_sd[k[len(prefix) :]] = v
            del shard

        return layer_sd

    def unload_layer(self, idx: int):
        """将第 idx 层的权重替换回 meta tensor，释放 CPU 内存。"""
        layer = self._layers[idx]
        # 将所有参数/buffer 置为 meta
        for name, param in list(layer.named_parameters(recurse=True)):
            # 用 meta tensor 替换
            parts = name.split(".")
            obj = layer
            for p in parts[:-1]:
                obj = getattr(obj, p)
            meta_t = torch.empty(param.shape, dtype=param.dtype, device="meta")
            setattr(obj, parts[-1], torch.nn.Parameter(meta_t, requires_grad=False))
        gc.collect()
        self._loaded_idx = None

    @contextlib.contextmanager
    def layer_context(self, idx: int):
        """上下文管理器：进入时加载层，退出时卸载。"""
        self.load_layer(idx)
        try:
            yield self._layers[idx]
        finally:
            self.unload_layer(idx)

    def get_layer(self, idx: int) -> torch.nn.Module:
        """返回已加载的第 idx 层（需先调用 load_layer）。"""
        return self._layers[idx]
