"""Check source cutoffs, user isolation, optimizer updates and frozen artifacts."""

import copy

import pytest
import torch

from evi_state.training import external_repr as r


def sample(user_id="synthetic-0", count=3):
    day = r.midnight("20261004")
    common = {"user_id": user_id, "date": "20261004", "business_type": "COMMENT",
              "as_of_time": day + 3600, "data_version": r.VERSION}
    return [
        dict(common, modality="behavior", events=[
            {"evidence_id": f"{user_id}-{i}", "event_name": name,
             "event_time": day - 100 + i, "available_time": day - 99 + i,
             "request_count": 1, "locator": f"synthetic://behavior/{user_id}/{i}"}
            for i, name in enumerate(("view", "like"))
        ]),
        dict(common, modality="statistics", feature_names=list(r.FIELDS),
             values=[count, 0, 1, 2], coverage_start_time=day - 86400,
             coverage_end_time=day, available_time=day + 1,
             evidence_id=f"{user_id}-stats", locator=f"hive://synthetic/{user_id}",
             origin="synthetic", provenance="synthetic fixture; not source release"),
    ]


def test_split_ignores_business_and_date():
    rows = sample()
    duplicate = copy.deepcopy(rows[0])
    duplicate.update(date="20261005", business_type="FEED")
    assert r.user_split(rows[0]["user_id"]) == r.user_split(duplicate["user_id"])
    assert {r.user_split(f"user-{i}") for i in range(100)} == {"train", "validation"}


@pytest.mark.parametrize("modality", ["behavior", "statistics"])
def test_train_reload_preserves_vectors_and_citations(tmp_path, modality):
    torch.set_num_threads(1)
    rows = [row for i in range(10) for row in sample(f"synthetic-{i}", i + 1)]
    result = r.train(rows, modality, tmp_path / "model", steps=1, batch_size=8,
                     device="cpu", seed=7)
    assert result["updated_parameters"] > 0
    assert result["train_samples"] + result["validation_samples"] == 10
    outputs = r.encode(rows, tmp_path / "model", device="cpu")
    assert len(outputs) == 10
    assert outputs == r.encode(rows, tmp_path / "model", device="cpu")
    assert outputs[0]["evidence_ids"]
    assert all(torch.isfinite(torch.tensor(row["vector"])).all() for row in outputs)
    checkpoint = tmp_path / "model" / "model.pt"
    checkpoint.write_bytes(checkpoint.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="digest"):
        r.encode(rows, tmp_path / "model", device="cpu")


@pytest.mark.parametrize("modality", ["behavior", "statistics"])
def test_rejects_future_and_oot(tmp_path, modality):
    row = next(row for row in sample() if row["modality"] == modality)
    if modality == "behavior":
        row["events"][0]["available_time"] = row["as_of_time"] + 1
    else:
        row["available_time"] = row["as_of_time"] + 1
    with pytest.raises(ValueError):
        r.validate([row])
    row = next(row for row in sample() if row["modality"] == modality)
    offset = r.midnight("20261023") - r.midnight(row["date"])
    row["date"] = "20261023"
    row["as_of_time"] += offset
    if modality == "behavior":
        for event in row["events"]:
            event["event_time"] += offset
            event["available_time"] += offset
    else:
        for field in ("coverage_start_time", "coverage_end_time", "available_time"):
            row[field] += offset
    r.validate([row])
    with pytest.raises(ValueError, match="OOT excluded"):
        r.train([row], modality, tmp_path / "model", steps=1, batch_size=8,
                device="cpu", seed=7)


def test_vime_change_mask_and_train_only_bounds():
    x = torch.tensor([[0., 0.], [0., 1.]])
    corrupted, mask = r.vime_corrupt(x, 1., torch.Generator().manual_seed(3))
    assert torch.equal(mask, x != corrupted)
    assert not mask[:, 0].any()
    with pytest.raises(ValueError):
        r.vime_corrupt(torch.zeros(2, 2), .3, torch.Generator())
    bounds = r.fit_bounds(torch.tensor([[1., 5.], [3., 5.]]))
    assert torch.equal(r.scale(torch.tensor([[100., 6.]]), bounds), torch.ones(1, 2))


def test_heldout_does_not_fit_bounds(tmp_path):
    rows = []
    for i in range(100):
        uid = f"synthetic-{i}"
        rows.append(sample(uid, 10000 if r.user_split(uid) == "validation" else i + 1)[1])
    torch.set_num_threads(1)
    result = r.train(rows, "statistics", tmp_path / "model", steps=1, batch_size=8,
                     device="cpu", seed=7)
    assert result["config"]["bounds"]["maximum"][0] < 10000


def test_existing_attempt_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="already exists"):
        r.train([], "behavior", tmp_path, steps=1, batch_size=8, device="cpu", seed=7)


def test_integer_inputs_do_not_truncate_fractional_bounds():
    bounds = {"minimum": [0.5], "maximum": [2.5]}
    assert torch.equal(r.scale(torch.tensor([[1]]), bounds), torch.tensor([[0.25]]))


def test_statistics_batch_preserves_diversity():
    data = torch.tensor([[0.], [0.], [0.], [1.]])
    for seed in range(10):
        batch = r.statistics_batch(data, 2, torch.Generator().manual_seed(seed))
        assert batch.shape == (2, 1)
        assert batch.max() > batch.min()
