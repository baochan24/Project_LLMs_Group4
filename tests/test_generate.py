"""Unit tests for custom-model decoding and sampling filters."""

import pytest
import torch
from torch import nn

from src.generate import filter_logits, generate


class TinyTokenizer:
    """Minimal tokenizer for deterministic generation tests."""

    def encode(self, text):
        return [0] if text == "a" else [0, 1]

    def decode(self, ids):
        return " ".join(str(token_id) for token_id in ids)


class FixedLogitModel(nn.Module):
    """Tiny model that returns fixed next-token logits."""

    def __init__(self, logits=None, context_length=4):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.cfg = {"context_length": context_length}
        if logits is None:
            logits = [0.0, 1.0, 2.0, 3.0]
        self.register_buffer("fixed_logits", torch.tensor(logits, dtype=torch.float32))

    def forward(self, input_ids):
        batch, seq_len = input_ids.shape
        return self.fixed_logits.view(1, 1, -1).expand(batch, seq_len, -1)


def test_top_k_keeps_exact_k_tokens_when_boundary_has_ties():
    logits = torch.tensor([[5.0, 4.0, 4.0, 4.0, 1.0]])

    filtered = filter_logits(logits, top_k=2)

    assert torch.isfinite(filtered).sum(dim=-1).item() == 2
    assert torch.isfinite(filtered).nonzero(as_tuple=False).tolist()[0][1] == 0
    assert sorted(filtered[torch.isfinite(filtered)].tolist()) == [4.0, 5.0]


def test_top_k_larger_than_vocab_keeps_all_tokens():
    logits = torch.tensor([1.0, 2.0, 3.0])

    filtered = filter_logits(logits, top_k=10)

    assert torch.isfinite(filtered).sum().item() == 3


def test_top_p_keeps_at_least_the_most_likely_token():
    logits = torch.tensor([[5.0, 4.0, 3.0]])

    filtered = filter_logits(logits, top_p=0.01)

    assert torch.isfinite(filtered).sum(dim=-1).item() == 1
    assert filtered.argmax(dim=-1).item() == 0


def test_top_k_and_top_p_can_be_combined():
    logits = torch.tensor([[5.0, 4.0, 3.0, 2.0]])

    filtered = filter_logits(logits, top_k=3, top_p=0.8)

    assert torch.isfinite(filtered).sum(dim=-1).item() == 2


@pytest.mark.parametrize(
    "top_k, top_p",
    [
        (-1, 1.0),
        (1.5, 1.0),
        (True, 1.0),
        (0, 0.0),
        (0, 1.1),
        (0, float("nan")),
        (0, float("inf")),
    ],
)
def test_filter_logits_rejects_invalid_parameters(top_k, top_p):
    with pytest.raises(ValueError):
        filter_logits(torch.tensor([1.0, 2.0]), top_k=top_k, top_p=top_p)


def test_filter_logits_rejects_invalid_logits():
    with pytest.raises(ValueError):
        filter_logits(torch.tensor([1, 2, 3]))
    with pytest.raises(ValueError):
        filter_logits(torch.empty(2, 0))


def test_greedy_generation_returns_expected_metadata_and_restores_training_mode():
    model = FixedLogitModel()
