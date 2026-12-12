"""Model and dataset locations shared by the benchmark drivers."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "third_party/flashinfer/include/flashinfer/attention/prefill.cuh"


def assets(size):
    return json.loads((ROOT / f"configs/qwen3-{size}.json").read_text())


def model_source(size):
    location = os.getenv(f"QWEN3_{size.upper()}_PATH")
    if location:
        folder = Path(location).expanduser().resolve()
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing local model directory {folder}")
        return str(folder), {"local_files_only": True}
    config = assets(size)
    return config["model_id"], {"revision": config["model_revision"]}


def load_tokenizer(size):
    from transformers import AutoTokenizer

    name, options = model_source(size)
    return AutoTokenizer.from_pretrained(name, **options)


def load_model(size, adapter=None):
    import torch
    from transformers import AutoModelForCausalLM
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    name, options = model_source(size)
    tok = load_tokenizer(size)
    model = AutoModelForCausalLM.from_pretrained(
        name,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        **options,
    ).eval()
    config = model.config
    if (
        config.num_hidden_layers,
        config.num_attention_heads,
        config.num_key_value_heads,
        config.head_dim,
    ) != (36, 32, 8, 128):
        raise ValueError("Expected Qwen3 with 36 layers, 32 Q / 8 KV heads, head dimension 128")
    if adapter is not None:
        ALL_ATTENTION_FUNCTIONS["sdpa"] = adapter
    return model, tok
