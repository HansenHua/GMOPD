"""Use Rethinking OPD's actual reference actor for sampled-token teacher prefill."""

from __future__ import annotations

import torch


class VerlTeacher:
    def __init__(self, model):
        from omegaconf import OmegaConf
        from verl.workers.actor.dp_actor import DataParallelPPOActor

        config = OmegaConf.create(
            {
                "use_remove_padding": False,
                "use_fused_kernels": False,
                "ulysses_sequence_parallel_size": 1,
                "entropy_from_logits_with_chunking": False,
                "use_torch_compile": False,
            }
        )
        self.actor = DataParallelPPOActor(config, model, actor_optimizer=None)

    @torch.no_grad()
    def __call__(self, ids, attention, length):
        from verl import DataProto

        data = DataProto.from_dict(
            tensors={
                "input_ids": ids,
                "attention_mask": attention,
                "position_ids": (attention.long().cumsum(-1) - 1).clamp_min(0),
                "responses": ids[:, -length:],
            },
            meta_info={
                "temperature": 1.0,
                "micro_batch_size": len(ids),
                "use_dynamic_bsz": False,
                "top_k": 0,
            },
        )
        logps, _, _, _ = self.actor.compute_log_prob(data, calculate_entropy=False)
        return logps
