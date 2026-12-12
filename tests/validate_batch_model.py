"""Check chunked NHD cache / ragged RoPE / batched continuation against SDPA."""

import json
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from scripts import govreport4b_batch8 as pilot

torch.set_grad_enabled(False)
torch.manual_seed(742)
pilot.CAPACITY = 256
cfg = Qwen3Config(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=32,
    num_key_value_heads=8,
    head_dim=128,
    vocab_size=256,
    max_position_embeddings=1024,
)
cfg._attn_implementation = "sdpa"
model = Qwen3ForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
native = ALL_ATTENTION_FUNCTIONS["sdpa"]
lengths = [33, 47, 65, 81, 99, 113, 127, 129]
tokens = [torch.randint(0, 256, (n + 2,), device="cuda") for n in lengths]
expected = []
for t in tokens:
    expected.append(model(input_ids=t[None, :], use_cache=False).logits[0, -2:].float())
cache = pilot.NHDCache(2, capacity=256)
adapter = pilot.Adapter(cache, {str(i): {"lambda": 0.0} for i in range(36)})
ALL_ATTENTION_FUNCTIONS["sdpa"] = adapter
for row, (t, n) in enumerate(zip(tokens, lengths)):
    for start in range(0, n, 32):
        end = min(n, start + 32)
        cache.prefill_row, cache.prefill_start, cache.prefill_end = row, start, end
        model(
            input_ids=t[None, start:end],
            past_key_values=cache,
            use_cache=True,
            position_ids=torch.arange(start, end, device="cuda")[None, :],
            cache_position=torch.arange(start, end, device="cuda"),
            attention_mask={"full_attention": None},
            logits_to_keep=1,
        )
        torch.cuda.synchronize()
        cache.before[row] = end
cache.prefill_row = None
snapshot = cache.snapshot(lengths)
params = {i: {"lambda": 0.0, "split_size": 4096} for i in range(36)}
records = []
for mode in ("dense", "blasst", "ours"):
    cache.restore(snapshot)
    adapter.reset(mode, params)
    for step in range(2):
        current = torch.stack([t[n + step] for t, n in zip(tokens, lengths)])
        actual = pilot.forward_step(model, cache, adapter, current).float()
        ref = torch.stack([x[step] for x in expected])
        rel = ((actual - ref).norm() / ref.norm()).item()
        assert rel < 0.02, (mode, step, rel)
        assert torch.isfinite(actual).all()
        records.append({"mode": mode, "step": step, "relative_l2_vs_sdpa": rel})
        print(json.dumps(records[-1]), flush=True)
ALL_ATTENTION_FUNCTIONS["sdpa"] = native
Path("batch_model_validation.json").write_text(json.dumps(records, indent=2))
print("Chunked prefill / batch8 cache and RoPE validation passed", flush=True)
