"""Source patches for packages pinned by NeMo 2.5 that predate torch 2.14.

Usage: python patch_site_packages.py <site-packages dir>   (idempotent)

- nvidia-modelopt 0.35.0 (pinned exactly by nemo-toolkit 2.5.0) imports
  torch.onnx._globals, which torch moved to
  torch.onnx._internal.torchscript_exporter._globals. Without the fallback,
  `import modelopt.torch` fails and NeMo silently drops nemo.collections.llm.api
  (import_ckpt, finetune, pretrain, ...).
- megatron-core 0.14 with apex but without Transformer Engine builds every norm
  (final_layernorm, LNImpl) as apex FusedLayerNorm, which rejects RMSNorm: fall
  back to WrappedTorchNorm for non-LayerNorm configs.
- WrappedTorchNorm ignores config.params_dtype (float32 norms in a bf16 model):
  import_ckpt then fails on a state-dict dtype mismatch.
- WrappedTorchNorm asserts on persist_layer_norm (an apex hint set by NeMo Llama configs).
- NeMo importers map HF norms to the TE-fused names (linear_qkv.layer_norm_weight...);
  with the local spec those keys do not exist and the per-layer norms silently stay
  at 1.0 in the converted checkpoint (loss ~10.7 instead of ~1).
"""

import sys
from pathlib import Path

PATCHES = [
    (
        "modelopt/torch/quantization/nn/modules/tensor_quantizer.py",
        "from torch.onnx._globals import GLOBALS\n",
        "try:\n"
        "    from torch.onnx._globals import GLOBALS\n"
        "except ModuleNotFoundError:  # torch>=2.9 moved it\n"
        "    from torch.onnx._internal.torchscript_exporter._globals import GLOBALS\n",
    ),
    (
        "megatron/core/fusions/fused_layer_norm.py",
        "    def __init__(\n"
        "        self,\n"
        "        config: TransformerConfig,\n"
        "        hidden_size: int,\n"
        "        eps: float = 1e-5,\n"
        "        persist_layer_norm: bool = True,\n",
        "    def __new__(cls, config, *args, **kwargs):\n"
        "        # [minerva patch] apex has no fused RMSNorm. With apex but without TE,\n"
        "        # TransformerBlock/LNImpl pick FusedLayerNorm for every norm, which asserts on\n"
        "        # RMSNorm models (Llama, Qwen, ...): fall back to the torch norm, as the\n"
        "        # no-apex path does.\n"
        "        if getattr(config, 'normalization', 'LayerNorm') != 'LayerNorm':\n"
        "            from megatron.core.transformer.torch_norm import WrappedTorchNorm\n"
        "\n"
        "            return WrappedTorchNorm(config, *args, **kwargs)\n"
        "        return super().__new__(cls)\n"
        "\n"
        "    def __init__(\n"
        "        self,\n"
        "        config: TransformerConfig,\n"
        "        hidden_size: int,\n"
        "        eps: float = 1e-5,\n"
        "        persist_layer_norm: bool = True,\n",
    ),
    (
        "megatron/core/transformer/torch_norm.py",
        "        return norm_cls(normalized_shape=hidden_size, eps=eps)\n",
        "        # [minerva patch] honour params_dtype like TENorm does (bf16 import_ckpt\n"
        "        # otherwise fails on a float32-vs-bf16 state-dict dtype mismatch)\n"
        "        return norm_cls(\n"
        "            normalized_shape=hidden_size, eps=eps, dtype=getattr(config, 'params_dtype', None)\n"
        "        )\n",
    ),
    (
        # persist_layer_norm is only an apex LayerNorm kernel hint; NeMo's Llama configs set it.
        "megatron/core/transformer/torch_norm.py",
        '        assert not config.persist_layer_norm, f"persist_layer_norm not supported by torch LayerNorm"\n',
        "        # [minerva patch] persist_layer_norm is an apex LayerNorm kernel hint only: ignore it\n",
    ),
    (
        # NeMo HF importers/exporters name the per-layer norms with the TE layout
        # (linear_qkv.layer_norm_weight, linear_fc1.layer_norm_weight). Without TE the local
        # spec has input_layernorm / pre_mlp_layernorm instead: the mapping then matches
        # nothing and the norms silently keep their init value (1.0) -> broken checkpoint.
        "nemo/lightning/io/state.py",
        "    for key, val in mapping.items():\n",
        "    # [minerva patch] local (non-TE) Megatron spec: use its per-layer norm names\n"
        "    _te_to_local = {\n"
        "        'self_attention.linear_qkv.layer_norm_weight': 'input_layernorm.weight',\n"
        "        'self_attention.linear_qkv.layer_norm_bias': 'input_layernorm.bias',\n"
        "        'mlp.linear_fc1.layer_norm_weight': 'pre_mlp_layernorm.weight',\n"
        "        'mlp.linear_fc1.layer_norm_bias': 'pre_mlp_layernorm.bias',\n"
        "    }\n"
        "\n"
        "    def _to_local(state, key):\n"
        "        if not any(k.endswith('input_layernorm.weight') for k in state):\n"
        "            return key\n"
        "        for te_name, local_name in _te_to_local.items():\n"
        "            key = key.replace(te_name, local_name)\n"
        "        return key\n"
        "\n"
        "    mapping = {\n"
        "        _to_local(ctx.source_state, k): _to_local(ctx.target_state, v) for k, v in mapping.items()\n"
        "    }\n"
        "    for key, val in mapping.items():\n",
    ),
]


def main(site_packages: str) -> None:
    root = Path(site_packages)
    for rel, old, new in PATCHES:
        path = root / rel
        text = path.read_text()
        if new in text:
            print(f"[skip] {rel} (already patched)")
            continue
        if text.count(old) != 1:
            sys.exit(f"[fail] {rel}: expected exactly one occurrence of {old!r}")
        path.write_text(text.replace(old, new))
        print(f"[ok]   {rel}")


if __name__ == "__main__":
    main(sys.argv[1])
