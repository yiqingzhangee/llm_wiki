import pytest

from evi_state.training.representation_smoke import fixture, run


def test_fixture_has_exact_anchor_count_and_both_modalities():
    rows = fixture(10)
    assert len(rows) == 20
    assert len({row["user_id"] for row in rows}) == 10
    assert {row["modality"] for row in rows} == {"behavior", "statistics"}


def test_smoke_trains_and_reloads_both_models(tmp_path):
    summary = run(records=10, output_dir=tmp_path / "attempt", device="cpu", steps=1,
                  seed=7, input_path=None)
    assert summary["status"] == "passed"
    assert summary["data_kind"] == "synthetic"
    assert summary["anchors"] == 10
    assert all(item["encoded_records"] == 10 for item in summary["models"].values())


def test_real_limit_rejects_incomplete_anchor(tmp_path):
    from evi_state.training.external_repr import write_jsonl

    path = tmp_path / "input.jsonl"
    write_jsonl(path, fixture(10)[:-1])
    with pytest.raises(ValueError, match="both modalities"):
        run(records=10, output_dir=tmp_path / "attempt", device="cpu", steps=1,
            seed=7, input_path=path)
