"""Verify official per-field embeddings, observation masks and gradients."""

import torch
from rtdl_revisiting_models import FTTransformer

from evi_state.training.ft_statistics import StatisticsEncoder


def test_official_field_tokens_and_cls_are_used():
    model = StatisticsEncoder(4, 16, 2).eval()
    assert isinstance(model.model, FTTransformer)
    assert len(model.model.backbone.blocks) == 6
    values = torch.tensor([[[1., 2., 3., 4.], [4., 3., 2., 1.]]])
    mask = torch.tensor([[True, False]])
    assert model.model.cont_embeddings(values[mask]).shape == (1, 4, 16)
    output = model(values, mask)
    assert torch.equal(output.tokens[mask], model.model(values[mask], None))
    assert torch.equal(output.tokens[~mask], torch.zeros(1, 16))
    assert torch.equal(output.pooled, output.tokens[:, 0])
    output.pooled.square().sum().backward()
    assert model.model.cont_embeddings.weight.grad.abs().sum() > 0


def test_empty_observations_do_not_read_padding():
    model = StatisticsEncoder(4, 16, 2)
    values = torch.full((1, 2, 4), float("nan"))
    output = model(values, torch.zeros(1, 2, dtype=torch.bool))
    assert torch.equal(output.tokens, torch.zeros(1, 2, 16))
    assert torch.equal(output.pooled, torch.zeros(1, 16))
