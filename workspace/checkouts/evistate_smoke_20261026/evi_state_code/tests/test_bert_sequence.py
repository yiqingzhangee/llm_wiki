"""Sequence reference tests use random small weights, not research results."""

import torch
from transformers import BertModel

from evi_state.training.bert_sequence import BehaviorEncoder


def test_event_mask_and_padding_are_distinct_and_cannot_leak_the_target():
    model = BehaviorEncoder(3, 16, 2).eval()
    assert isinstance(model.model, BertModel)
    observed = []
    model.model.register_forward_pre_hook(
        lambda module, args, kwargs: observed.append(kwargs["input_ids"].clone()),
        with_kwargs=True,
    )
    values = torch.tensor([[[1., 0., 1.], [0., 0., 2.], [0., 1., 3.]]])
    valid = torch.tensor([[True, True, False]])
    output = model(values, valid)
    assert observed[0].tolist() == [[2, 1, 0]]
    assert torch.equal(output.tokens[0, 2], torch.zeros(16))
    output.pooled.square().sum().backward()
    assert model.model.embeddings.word_embeddings.weight.grad.abs().sum() > 0


def test_reference_adapter_is_bidirectional_within_the_supplied_window():
    torch.manual_seed(42)
    model = BehaviorEncoder(3, 16, 2).eval()
    values = torch.tensor([[[1., 0., 1.], [1., 0., 2.]]])
    mask = torch.ones(1, 2, dtype=torch.bool)
    first = model(values, mask).tokens
    values[0, 1, :2] = torch.tensor([0., 1.])
    second = model(values, mask).tokens
    assert not torch.equal(first[0, 0], second[0, 0])
    values[..., -1] = 99
    assert torch.equal(second, model(values, mask).tokens)
