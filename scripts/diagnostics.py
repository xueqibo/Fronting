"""Figure 2. Observe dense SDPA without changing the attention output."""

import csv
import math
from collections import defaultdict

import numpy as np

from scripts.govreport import reports
from scripts.models import load_model

SOURCES = (789, 667, 821, 21, 337, 311, 253, 508)
CONTEXT = 8192
CONTINUATION = 100
CENTERS = (2048, 4096, 6144, 8192)
DELTAS = (1, 2, 4, 8)
PAIRS = [(c, c + i, d) for c in CENTERS for i in range(-5, 5) for d in DELTAS]
POSITIONS = sorted({t for _, p, d in PAIRS for t in (p, p + d)})
FINAL = CONTEXT + CONTINUATION


def half_threshold(weights):
    """Choose the nearest attainable 50% skip count for the strict weight < lambda rule."""
    values = weights.ravel()
    if not np.isfinite(values).all():
        raise ValueError("Non-finite diagnostic weights")
    middle = len(values) // 2
    cutoff = np.partition(values, middle)[middle]
    below = np.count_nonzero(values < cutoff)
    through = np.count_nonzero(values <= cutoff)
    if cutoff < 1 and abs(2 * through - values.size) < abs(2 * below - values.size):
        return float(np.nextafter(cutoff, np.float32(1)))
    return float(cutoff)


def running_max(scores, split):
    return np.concatenate(
        [
            np.maximum.accumulate(scores[..., start : start + split], axis=-1)
            for start in range(0, scores.shape[-1], split)
        ],
        axis=-1,
    )


def thresholds(scores):
    """Scores are [document, query head, key]. Each KV head serves four query heads."""
    global_max = scores.max(axis=-1, keepdims=True)
    tiles = np.maximum.reduceat(scores, np.arange(0, scores.shape[-1], 128), axis=-1)

    def grouped(reference):
        weights = np.exp(tiles - reference)
        return weights.reshape(len(tiles), 8, 4, -1).max(axis=2)

    return [
        half_threshold(grouped(running_max(tiles, 4096 // 128))),
        half_threshold(np.exp(scores - running_max(scores, 4096))),
        half_threshold(grouped(global_max)),
        half_threshold(np.exp(scores - global_max)),
    ]


class DenseTrace:
    def __init__(self, sdpa):
        self.sdpa = sdpa
        self.unions = defaultdict(dict)
        self.final_scores = {}

    def __call__(self, module, query, key, value, attention_mask, scaling, **kwargs):
        import torch

        layer = module.layer_idx
        end = key.shape[2]
        before = end - query.shape[2]
        selected = [pos for pos in POSITIONS if before < pos <= end]
        if end == FINAL:
            selected.append(end)
        if selected:
            q = query[0, :, [pos - before - 1 for pos in selected], :].float()
            k = key[0].float()
            scores = torch.matmul(q.reshape(8, 4 * len(selected), -1), k.transpose(-1, -2))
            scores = scores.reshape(32, len(selected), end) * scaling
            for i, pos in enumerate(selected):
                row = scores[:, i, :pos]
                if pos == FINAL:
                    self.final_scores[layer] = row.cpu().numpy()
                else:
                    # Stable sorting selects the earlier logical page when scores tie.
                    order = torch.argsort(row, dim=-1, descending=True, stable=True)
                    self.unions[layer][pos] = set(order[:, : math.ceil(pos / 100)].flatten().tolist())
        return self.sdpa(module, query, key, value, attention_mask, scaling=scaling, **kwargs)


def write_csv(name, header, rows):
    with open(name, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    import torch
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    torch.backends.cuda.matmul.allow_tf32 = False
    docs = reports()["report"]
    model, tok = load_model("4b")
    sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]
    scores = defaultdict(list)
    retention = defaultdict(list)
    for index in SOURCES:
        print(f"Observing GovReport test row {index}", flush=True)
        tokens = tok(docs[index].as_py(), add_special_tokens=False).input_ids[:CONTEXT]
        if len(tokens) != CONTEXT:
            raise ValueError(f"GovReport row {index} has only {len(tokens)} tokens")
        trace = DenseTrace(sdpa)
        ALL_ATTENTION_FUNCTIONS["sdpa"] = trace
        ids = torch.tensor([tokens], device="cuda")
        cache = None
        with torch.inference_mode():
            # Process the last generated token as well to observe the query at 8292.
            for _ in range(CONTINUATION + 1):
                out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                ids = out.logits[:, -1].argmax(-1, keepdim=True)
        del cache, out
        for layer in range(36):
            scores[layer].append(trace.final_scores[layer])
            keys = trace.unions[layer]
            for center, p, d in PAIRS:
                retention[center, p, d].append(len(keys[p] & keys[p + d]) / len(keys[p]))
    ALL_ATTENTION_FUNCTIONS["sdpa"] = sdpa
    write_csv(
        "experiment1_layer_thresholds.csv",
        [
            "layer",
            "blasst_lambda",
            "single_kv_running_max_lambda",
            "tile_global_max_lambda",
            "ideal_single_kv_lambda",
        ],
        ([layer, *thresholds(np.stack(scores[layer]))] for layer in range(36)),
    )
    write_csv(
        "experiment2_token_retention.csv",
        [
            "context_center_tokens",
            "query_position_1based",
            "query_offset_from_center",
            "future_offset_tokens",
            "mean_retention_percent",
        ],
        ([c, p, p - c, d, 100 * np.mean(retention[c, p, d])] for c, p, d in PAIRS),
    )


if __name__ == "__main__":
    main()
