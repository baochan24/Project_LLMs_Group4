"""Verify the GPT-2 stopping rule counts completion characters, not prompt/BPE IDs."""
import torch

from scripts.evaluate_gpt2_reference import CharacterBudget


class TokenizerStub:
    def decode(self, ids, **kwargs):
        return ''.join({1:'prompt', 2:'a', 3:'several', 4:''}[int(i)] for i in ids)


def test_excludes_prompt_and_counts_decoded_characters():
    stop = CharacterBudget(TokenizerStub(), prompt_tokens=2, limit=8)
    assert not bool(stop(torch.tensor([[1,1,2]]), None)[0])
    assert not bool(stop(torch.tensor([[1,1,3]]), None)[0])
    assert bool(stop(torch.tensor([[1,1,3,2]]), None)[0])


def test_empty_and_special_decodes_do_not_reach_budget():
    stop = CharacterBudget(TokenizerStub(), prompt_tokens=1, limit=1)
    assert not bool(stop(torch.tensor([[1]]), None)[0])
    assert not bool(stop(torch.tensor([[1,4]]), None)[0])
    assert bool(stop(torch.tensor([[1,3]]), None)[0])
