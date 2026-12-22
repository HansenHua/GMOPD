"""Generate from the active student and score just its actions with one frozen teacher."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Rollout:
    ids: torch.Tensor
    attention: torch.Tensor
    teacher: torch.Tensor
    truncated: torch.Tensor

    @property
    def mask(self):
        return self.attention[:, -self.teacher.size(1) :].bool()


def response_mask(tokens, eos_ids):
    # Count EOS strictly before each position. Includes the first EOS even when pad == EOS.
    eos = torch.zeros_like(tokens, dtype=torch.bool)
    for token in eos_ids:
        eos |= tokens.eq(token)
    return (eos.long().cumsum(-1) - eos.long()).eq(0), ~eos.any(-1)


def action_logps(model, ids, attention, length):
    """Teacher forcing with the same positions used in left-padded generation."""
    device = next(model.parameters()).device
    ids, attention = ids.to(device), attention.to(device)
    positions = (attention.long().cumsum(-1) - 1).clamp_min(0)
    out = model(input_ids=ids, attention_mask=attention, position_ids=positions, use_cache=False)
    logits = out.logits[:, -length - 1 : -1, :]
    labels = ids[:, -length:]
    # Bound the temporary FP32 conversion for long responses and large vocabularies.
    scores = []
    for chunk, actions in zip(logits.split(128, dim=1), labels.split(128, dim=1)):
        logp = chunk.float().log_softmax(-1)
        scores.append(logp.gather(-1, actions.unsqueeze(-1)).squeeze(-1))
    return torch.cat(scores, dim=1)


class Sampler:
    def __init__(self, student, tokenizer, teacher_score, max_new_tokens=16384, micro_batch=1):
        from transformers import GenerationConfig

        self.student, self.tokenizer = student, tokenizer
        self.teacher_score, self.micro_batch = teacher_score, micro_batch
        eos = student.generation_config.eos_token_id
        if eos is None:
            eos = tokenizer.eos_token_id
        self.eos = [eos] if isinstance(eos, int) else list(eos)
        self.config = GenerationConfig(
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=self.eos,
            use_cache=True,
        )

    def __call__(self, prompts):
        for start in range(0, len(prompts), self.micro_batch):
            yield self.sample(prompts[start : start + self.micro_batch])

    @torch.no_grad()
    def sample(self, prompts):
        texts = [
            self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for messages in prompts
        ]
        inputs = self.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        device = next(self.student.parameters()).device
        prompt = inputs["input_ids"].to(device)
        attention = inputs["attention_mask"].to(device)
        ids = self.student.generate(input_ids=prompt, attention_mask=attention, generation_config=self.config)
        response = ids[:, prompt.size(1) :]
        valid, truncated = response_mask(response, self.eos)
        attention = torch.cat([attention, valid.to(attention.dtype)], dim=1)
        teacher = self.teacher_score(ids, attention, response.size(1))
        return Rollout(ids.cpu(), attention.cpu(), teacher.detach().float().cpu(), truncated.cpu())
