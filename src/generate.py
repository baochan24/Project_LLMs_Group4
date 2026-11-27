"""Greedy và sampling; không có KV cache trong custom model (TV5)."""
import math

import torch


def _validate_decoding_parameters(top_k, top_p):
    """Validate sampling filters before they reach torch operations."""
    if type(top_k) is not int or top_k < 0:
        raise ValueError("top_k must be a non-negative integer")
    if (
        isinstance(top_p, bool)
        or not isinstance(top_p, (int, float))
        or not math.isfinite(top_p)
        or not 0 < top_p <= 1
    ):
        raise ValueError("top_p must be finite and in (0, 1]")


def filter_logits(logits, top_k=0, top_p=1.0):
    """Apply exact top-k and nucleus filtering along the vocabulary axis.

    When several tokens tie at the top-k boundary, exactly ``top_k`` indices
    are retained (rather than every token equal to the boundary logit).
    """
    _validate_decoding_parameters(top_k, top_p)
    if (
        not isinstance(logits, torch.Tensor)
        or logits.ndim < 1
        or logits.shape[-1] == 0
        or not logits.is_floating_point()
    ):
        raise ValueError("logits must be a non-empty floating-point tensor")

    filtered = logits.clone()
    if top_k > 0:
        k = min(top_k, filtered.shape[-1])
        top_indices = torch.topk(filtered, k=k, dim=-1).indices
        keep = torch.zeros_like(filtered, dtype=torch.bool)
        keep.scatter_(-1, top_indices, True)
        filtered = filtered.masked_fill(~keep, float("-inf"))

    if top_p < 1.0:
        ordered, indices = filtered.sort(descending=True, dim=-1)
        cumulative_probs = ordered.softmax(dim=-1).cumsum(dim=-1)
        remove = cumulative_probs > top_p
        # Keep the first token crossing the threshold, as in nucleus sampling.
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        ordered = ordered.masked_fill(remove, float("-inf"))
        filtered = torch.empty_like(filtered).scatter(-1, indices, ordered)

    return filtered


@torch.no_grad()
def generate(
    model,
    tokenizer,
    prompt,
    max_new_tokens=100,
    strategy="sample",
    temperature=1.0,
    top_k=0,
    top_p=1.0,
    seed=42,
):
    """Generate tokens and restore the model's previous train/eval mode."""
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("prompt must be a non-empty string")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a non-negative integer")
    if strategy not in ("greedy", "sample"):
        raise ValueError("strategy must be 'greedy' or 'sample'")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("temperature must be finite and positive")
    _validate_decoding_parameters(top_k, top_p)
    if type(seed) is not int:
        raise ValueError("seed must be an integer")

    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        raise ValueError("prompt must encode to at least one token")
    ids = torch.tensor([prompt_ids], device=device, dtype=torch.long)

    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            context = ids[:, -model.cfg["context_length"]:]
            logits = model(context)[:, -1, :]
            if strategy == "greedy":
                next_token = logits.argmax(-1, keepdim=True)
            else:
                filtered_logits = filter_logits(
                    logits / temperature,
                    top_k=top_k,
                    top_p=top_p,
                )
                probabilities = filtered_logits.softmax(dim=-1)
                next_token = torch.multinomial(
                    probabilities,
                    num_samples=1,
                    generator=generator,
                )
            ids = torch.cat((ids, next_token), dim=1)

        return {
            "prompt": prompt,
            "text": tokenizer.decode(ids[0].tolist()),
            "generated_ids": ids[0, len(prompt_ids):].tolist(),
            "strategy": strategy,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "seed": seed,
            "max_new_tokens": max_new_tokens,
        }
    finally:
        model.train(was_training)
