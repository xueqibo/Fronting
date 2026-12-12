"""Post-timing counters; this subclass is never used for speed measurements."""

import torch

from scripts.govreport4b_batch8 import BATCH, Adapter


class PruningAdapter(Adapter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.measuring = False

    def begin_pruning_replay(self):
        self.all_counts = torch.zeros((36, BATCH, 2), device="cuda", dtype=torch.int64)
        self.active_counts = torch.zeros_like(self.all_counts)
        self.step_counts = torch.zeros((BATCH, 2), device="cuda", dtype=torch.int64)
        self.checked_calls = 0
        self.measuring = True

    def prepare(self):
        super().prepare()
        if self.measuring:
            self.active_mask = torch.tensor(self.active, device="cuda", dtype=torch.int64)[:, None]

    def __call__(self, module, query, key, value, attention_mask, scaling=None, **kwargs):
        if not self.measuring:
            return super().__call__(module, query, key, value, attention_mask, scaling=scaling, **kwargs)
        layer = module.layer_idx
        op = self.ours[layer]  # Instantiated by the two non-instrumented warmup steps.
        p = self.params[layer]
        q = query[:, :, 0, :]
        k, v = self.cache.k[layer].view(-1, 8, 128), self.cache.v[layer].view(-1, 8, 128)
        self.step_counts.zero_()
        stats_output = op.run(
            q,
            k,
            v,
            self.orders[layer],
            self.cache.current_gpu,
            self.metadata[p["split_size"]],
            p["split_size"],
            p["lambda"] / self.our_divisor,
            prefix=4,
            stats=self.step_counts,
            stats_by_row=True,
        ).clone()
        # The model, candidates and page order continue through the performance
        # kernel. Counters only inspect the exact same input before fronting.
        out, weights = super().__call__(
            module, query, key, value, attention_mask, scaling=scaling, **kwargs
        )
        assert torch.equal(stats_output, out[:, 0]), (self.step, layer, "stats/perf output mismatch")
        self.all_counts[layer].add_(self.step_counts)
        self.active_counts[layer].add_(self.step_counts * self.active_mask)
        self.checked_calls += 1
        return out, weights

    def pruning_summary(self):
        all_rows = self.all_counts.cpu()
        active_rows = self.active_counts.cpu()
        all_total = all_rows.sum((0, 1)).tolist()
        active_total = active_rows.sum((0, 1)).tolist()
        return {
            "definition": "actual skipped / eligible whole 128-KV tile iterations per KV-head group; repeated prefix seeding excluded",
            "measurement_scope": "full generated-path replay after all timing; stats and perf attention outputs bitwise equal on every call",
            "active_generated_tokens": {
                "skipped": active_total[0],
                "eligible": active_total[1],
                "skip_rate": active_total[0] / active_total[1],
            },
            "all_executed_including_finished_PAD_rows": {
                "skipped": all_total[0],
                "eligible": all_total[1],
                "skip_rate": all_total[0] / all_total[1],
            },
            "stats_perf_bitwise_equal_calls": self.checked_calls,
            "per_layer": [
                {
                    "layer": i,
                    "active_counts": active_rows[i].sum(0).tolist(),
                    "all_counts": all_rows[i].sum(0).tolist(),
                }
                for i in range(36)
            ],
            "per_sequence": [
                {
                    "sequence": i,
                    "active_counts": active_rows[:, i].sum(0).tolist(),
                    "all_counts": all_rows[:, i].sum(0).tolist(),
                }
                for i in range(BATCH)
            ],
        }
