"""Independent BERT4Rec-style and FT+VIME baselines. User-run; no platform calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from rtdl_revisiting_models import FTTransformer
from torch import nn
from transformers import BertConfig, BertModel

VERSION = "evistate_timefix_v1"
FIELDS = ("vv_1d", "comment_cnt_1d", "publish_cnt_1d", "like_cnt_click_1d")
loads = json.loads


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(dumps(value).encode()).hexdigest()


def text(row, field):
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field}: nonempty string required")
    return value


def integer(row, field):
    value = row.get(field)
    if type(value) is not int:
        raise ValueError(f"{field}: explicit integer required")
    return value


def midnight(date):
    dt = datetime.strptime(date, "%Y%m%d").replace(tzinfo=UTC)
    if dt.strftime("%Y%m%d") != date:
        raise ValueError("zero-padded YYYYMMDD date required")
    return int(dt.timestamp())


def key(row):
    return tuple(text(row, field) for field in ("user_id", "business_type", "date")) + (
        integer(row, "as_of_time"), text(row, "data_version"))


def check_anchor(row):
    identity = key(row)
    start = midnight(identity[2])
    if identity[1] not in ("COMMENT", "FEED") or identity[4] != VERSION:
        raise ValueError("unsupported business_type/data_version")
    if not start <= identity[3] < start + 86400:
        raise ValueError("cutoff outside decision UTC day")
    return start


def prepare(raw, provenance):
    """Normalize complete anchor/sequence/statistics exports, retaining citations."""
    grouped, sources = {}, {}
    for source in provenance:
        identity = key(source)
        if identity in sources or source.get("modality") != "statistics":
            raise ValueError("duplicate or invalid statistics provenance")
        sources[identity] = source
    for row in raw:
        check_anchor(row)
        identity, feature = key(row), row.get("feature")
        if feature not in ("ANCHOR", "BEHAVIOR_SEQUENCE", "STATISTICS"):
            raise ValueError("only independent anchor/sequence/statistics supplies accepted")
        group = grouped.setdefault(identity, {})
        if feature in group:
            raise ValueError("duplicate supply")
        group[feature] = loads(text(row, "payload_json"))
    if not grouped:
        raise ValueError("empty export")
    results, used_sources = [], set()
    for identity, group in sorted(grouped.items()):
        if set(group) != {"ANCHOR", "BEHAVIOR_SEQUENCE", "STATISTICS"}:
            raise ValueError("each exported anchor requires all three supply rows")
        if group["ANCHOR"] != {"anchor": True}:
            raise ValueError("invalid anchor payload")
        common = dict(zip(
            ("user_id", "business_type", "date", "as_of_time", "data_version"),
            identity, strict=True))
        day = midnight(common["date"])
        sequence = group["BEHAVIOR_SEQUENCE"]
        names = ("event_ids", "event_names", "event_times", "available_times", "request_counts")
        arrays = [sequence.get(name) for name in names]
        if any(not isinstance(value, list) for value in arrays):
            raise ValueError("aligned explicit behavior arrays required")
        count = integer(sequence, "selected_event_count")
        raw_count = integer(sequence, "raw_event_count")
        if count != min(raw_count, 512) or count < 1 or raw_count < count:
            raise ValueError("empty or inconsistent behavior counts")
        if (type(sequence.get("is_truncated")) is not bool
                or sequence["is_truncated"] != (raw_count > 512)
                or any(len(array) != count for array in arrays)):
            raise ValueError("behavior truncation/array mismatch")
        events = []
        for eid, name, event_time, available, requests in zip(*arrays, strict=True):
            event = {
                "evidence_id": eid, "event_name": name, "event_time": event_time,
                "available_time": available, "request_count": requests,
                "locator": f"hive://security_dm.dws_evistate_mvp_user_sequence_di_v2/"
                           f"{identity[2]}/{identity[1]}/{identity[0]}",
            }
            events.append(event)
        events.sort(key=lambda event: (event["event_time"], event["evidence_id"]))
        results.append(dict(common, modality="behavior", events=events,
                            raw_event_count=raw_count, is_truncated=sequence["is_truncated"]))
        stats = group["STATISTICS"]
        previous = datetime.fromtimestamp(day - 86400, UTC).strftime("%Y%m%d")
        if (stats.get("feature_snapshot_date") != previous
                or type(stats.get("behavior_missing_flag")) is not int
                or stats["behavior_missing_flag"] != 0):
            raise ValueError("statistics require present D-1 source")
        if identity not in sources:
            raise ValueError("statistics require verified release provenance; do not impute it")
        source = sources[identity]
        used_sources.add(identity)
        results.append(dict(
            common, modality="statistics", feature_names=list(FIELDS),
            values=[stats.get(name) for name in FIELDS], coverage_start_time=day - 86400,
            coverage_end_time=day, available_time=integer(source, "available_time"),
            evidence_id=text(source, "evidence_id"), locator=text(source, "locator"),
            origin=text(source, "origin"), provenance=text(source, "provenance")))
    if used_sources != set(sources):
        raise ValueError("unmatched statistics provenance")
    validate(results)
    return results


def validate(rows):
    seen = set()
    for row in rows:
        day = check_anchor(row)
        identity = (*key(row), row.get("modality"))
        if identity in seen:
            raise ValueError("duplicate prepared sample")
        seen.add(identity)
        if row["modality"] == "behavior":
            events = row["events"]
            if not 1 <= len(events) <= 512:
                raise ValueError("behavior length outside 1..512")
            evidence = set()
            previous = None
            for event in events:
                eid = text(event, "evidence_id")
                text(event, "event_name")
                text(event, "locator")
                timestamp = integer(event, "event_time")
                available = integer(event, "available_time")
                if (eid in evidence or integer(event, "request_count") < 1
                        or not day - 6 * 86400 <= timestamp <= available <= row["as_of_time"]):
                    raise ValueError("duplicate, invalid or unavailable behavior")
                order = (timestamp, eid)
                if previous is not None and order < previous:
                    raise ValueError("behavior must be chronological")
                previous = order
                evidence.add(eid)
        elif row["modality"] == "statistics":
            values = row["values"]
            if row.get("feature_names") != list(FIELDS) or len(values) != len(FIELDS):
                raise ValueError("statistics field order mismatch")
            if any(type(v) not in (float, int) or not math.isfinite(v)
                   or not 0 <= v <= torch.finfo(torch.float32).max for v in values):
                raise ValueError("finite nonnegative float32 statistics required")
            if (integer(row, "coverage_start_time") != day - 86400
                    or integer(row, "coverage_end_time") != day
                    or not day <= integer(row, "available_time") <= row["as_of_time"]):
                raise ValueError("statistics D-1 coverage/release violates cutoff")
            for field in ("evidence_id", "locator", "origin", "provenance"):
                text(row, field)
            if not row["locator"].startswith("hive://") or any(
                token in row["locator"] for token in ("?", "#")
            ):
                raise ValueError("stable Hive statistics locator required")
        else:
            raise ValueError("unsupported modality")


def fit_bounds(x):
    if x.ndim != 2 or x.shape[0] < 2 or not torch.isfinite(x).all():
        raise ValueError("at least two finite training observations required")
    return {"minimum": x.min(0).values.tolist(), "maximum": x.max(0).values.tolist()}


def scale(x, bounds):
    x = x.to(dtype=torch.float32)
    minimum = x.new_tensor(bounds["minimum"])
    maximum = x.new_tensor(bounds["maximum"])
    span = maximum - minimum
    # Same affine transform as MinMaxScaler; clip held-out values to [0,1].
    return ((x - minimum) / span.masked_fill(span == 0, 1)).clamp(0, 1)


def vime_corrupt(x, probability, generator):
    """Author VIME: column permutations, Bernoulli requests, actual-change labels."""
    if x.ndim != 2 or x.shape[0] < 2 or not (x.max(0).values > x.min(0).values).any():
        raise ValueError("VIME requires at least two nonidentical observations per batch")
    requested = torch.rand(x.shape, generator=generator) < probability
    shuffled = torch.stack([
        x[torch.randperm(len(x), generator=generator), column]
        for column in range(x.shape[1])
    ], dim=1)
    corrupted = torch.where(requested, shuffled, x)
    return corrupted, x != corrupted


def statistics_batch(data, batch_size, generator):
    indices = torch.randperm(len(data), generator=generator)[:batch_size]
    batch = data[indices]
    if not (batch.max(0).values > batch.min(0).values).any():
        different = torch.where((data != batch[0]).any(1))[0]
        if not len(different):
            raise ValueError("VIME requires a nonconstant training cohort")
        indices[-1] = different[0]
        batch = data[indices]
    return batch


class SequenceModel(nn.Module):
    def __init__(self, vocabulary):
        super().__init__()
        self.vocabulary = vocabulary
        self.encoder = BertModel(BertConfig(
            vocab_size=len(vocabulary) + 2, hidden_size=64, num_hidden_layers=2,
            num_attention_heads=2, intermediate_size=256, max_position_embeddings=512,
            pad_token_id=0), add_pooling_layer=False)
        self.head = nn.Linear(64, len(vocabulary))

    def forward(self, ids):
        return self.encoder(input_ids=ids, attention_mask=ids != 0).last_hidden_state


class StatisticsModel(nn.Module):
    def __init__(self):
        super().__init__()
        kwargs = FTTransformer.get_default_kwargs()
        self.encoder = FTTransformer(n_cont_features=4, cat_cardinalities=[],
                                     d_out=None, **kwargs)
        self.mask_head = nn.Linear(kwargs["d_block"], 4)
        self.feature_head = nn.Linear(kwargs["d_block"], 4)

    def forward(self, x):
        return self.encoder(x, None)


def sequence_batch(rows, vocabulary):
    length = max(len(row["events"]) for row in rows)
    ids = torch.zeros(len(rows), length, dtype=torch.long)
    for i, row in enumerate(rows):
        names = [event["event_name"] for event in row["events"]]
        if any(name not in vocabulary for name in names):
            raise ValueError("unseen event name: frozen vocabulary requires a source mapping")
        ids[i, :len(names)] = torch.tensor([vocabulary[name] + 2 for name in names])
    return ids


def objective(model, batch, modality, generator, device):
    if modality == "behavior":
        selected = (torch.rand(batch.shape, generator=generator) < .2) & (batch != 0)
        # Ensure each nonempty sequence supplies a Cloze target in small batches.
        for i in range(len(batch)):
            if not selected[i].any():
                valid = torch.where(batch[i] != 0)[0]
                selected[i, valid[torch.randint(len(valid), (1,), generator=generator)]] = True
        hidden = model(batch.masked_fill(selected, 1).to(device))
        return F.cross_entropy(model.head(hidden)[selected.to(device)],
                               batch[selected].to(device) - 2)
    corrupted, changed = vime_corrupt(batch, .3, generator)
    hidden = model(corrupted.to(device))
    return (F.binary_cross_entropy_with_logits(
        model.mask_head(hidden), changed.float().to(device))
        + 2.0 * F.mse_loss(model.feature_head(hidden).sigmoid(), batch.to(device)))


def user_split(user_id):
    """Stable 90/10 hash partition; dates and business domains never affect membership."""
    return "validation" if int(hashlib.sha256(user_id.encode()).hexdigest(), 16) % 10 == 0 \
        else "train"


def train(rows, modality, output_dir, *, steps, batch_size, device, seed):
    if steps < 1 or batch_size < 2 or modality not in ("behavior", "statistics"):
        raise ValueError("steps>=1, batch_size>=2 and supported modality required")
    if Path(output_dir).exists():
        raise ValueError("output directory already exists; use a fresh attempt")
    rows = [row for row in rows if row["modality"] == modality]
    validate(rows)
    if any(not "20260923" <= row["date"] <= "20261022" for row in rows):
        raise ValueError("pretraining input must be within 20260923..20261022; OOT excluded")
    training = [row for row in rows if user_split(row["user_id"]) == "train"]
    validation = [row for row in rows if user_split(row["user_id"]) == "validation"]
    if len(training) < 2:
        raise ValueError("at least two training samples required")
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    if modality == "behavior":
        vocabulary = {name: i for i, name in enumerate(sorted({
            event["event_name"] for row in training for event in row["events"]
        }))}
        if len(vocabulary) < 2:
            raise ValueError("at least two training event classes required")
        config = {"vocabulary": vocabulary}
        model = SequenceModel(vocabulary)
        data = sequence_batch(training, vocabulary)
        heldout = sequence_batch(validation, vocabulary) if validation else None
    else:
        x = torch.tensor([row["values"] for row in training], dtype=torch.float32)
        config = {"bounds": fit_bounds(x)}
        model = StatisticsModel()
        data = scale(x, config["bounds"])
        heldout = scale(torch.tensor([row["values"] for row in validation], dtype=torch.float32),
                        config["bounds"]) if validation else None
        vime_corrupt(data, .3, generator)  # Reject degenerate whole cohorts before writing.
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    before = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
    losses = []
    for step in range(steps):
        if modality == "statistics":
            batch = statistics_batch(data, batch_size, generator)
        else:
            indices = torch.randperm(len(data), generator=generator)[:batch_size]
            batch = data[indices]
        optimizer.zero_grad()
        loss = objective(model, batch, modality, generator, device)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        if (not gradients or any(not torch.isfinite(g).all() for g in gradients)
                or not any(torch.count_nonzero(g).item() for g in gradients)):
            raise ValueError("missing, zero or nonfinite gradients")
        optimizer.step()
        losses.append(float(loss.detach()))
        print(dumps({"step": step + 1, "loss": losses[-1]}), flush=True)
    updated = sum(not torch.equal(before[name], p.detach().cpu())
                  for name, p in model.named_parameters())
    if not updated:
        raise ValueError("optimizer did not update parameters")
    model.eval()
    validation_loss = None
    validation_status = "no_validation_samples"
    if heldout is not None:
        validation_batch = heldout[:batch_size]
        if modality == "statistics" and (
            len(validation_batch) < 2
            or not (validation_batch.max(0).values > validation_batch.min(0).values).any()
        ):
            validation_status = "insufficient_distinct_validation_samples"
        else:
            with torch.no_grad():
                validation_loss = float(objective(
                    model, validation_batch, modality, torch.Generator().manual_seed(seed),
                    device))
            if not math.isfinite(validation_loss):
                raise ValueError("nonfinite validation loss")
            validation_status = "measured"
    summary = {
        "modality": modality, "config": config, "seed": seed, "steps": steps,
        "split": "sha256_utf8_user_id_mod10_zero_validation",
        "train_samples": len(training), "batch_size": batch_size, "learning_rate": 1e-4,
        "sampling": "random_without_replacement_repair_last_for_statistics_diversity",
        "validation_samples": len(validation), "validation_loss": validation_loss,
        "validation_status": validation_status,
        "updated_parameters": updated, "losses": losses, "input_digest": digest(rows),
        "train_digest": digest(training), "data_version": VERSION,
        "objective": "event_cloze_ce" if modality == "behavior" else "vime_bce+2*mse",
        "adaptation": "BertModel event-ID adaptation" if modality == "behavior"
                      else "official default FT replaces VIME Dense encoder; four D-1 counts",
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    torch.save({"modality": modality, "config": config, "state_dict": model.cpu().state_dict()},
               output / "model.pt")
    summary["model_digest"] = hashlib.sha256((output / "model.pt").read_bytes()).hexdigest()
    (output / "manifest.json").write_text(dumps(summary) + "\n")
    return summary


def encode(rows, model_dir, *, device):
    path = Path(model_dir)
    manifest = loads((path / "manifest.json").read_text())
    if hashlib.sha256((path / "model.pt").read_bytes()).hexdigest() != manifest["model_digest"]:
        raise ValueError("checkpoint digest mismatch")
    checkpoint = torch.load(path / "model.pt", map_location="cpu", weights_only=True)
    modality, config = checkpoint["modality"], checkpoint["config"]
    rows = [row for row in rows if row["modality"] == modality]
    if not rows:
        raise ValueError("no matching encode samples")
    validate(rows)
    model = SequenceModel(config["vocabulary"]) if modality == "behavior" else StatisticsModel()
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    outputs = []
    with torch.no_grad():
        for row in rows:
            if modality == "behavior":
                tokens = model(sequence_batch([row], config["vocabulary"]).to(device))[0]
                vector = tokens.mean(0)
                evidence = row["events"]
            else:
                x = scale(torch.tensor([row["values"]], dtype=torch.float32), config["bounds"])
                vector = model(x.to(device))[0]
                tokens = vector.unsqueeze(0)
                evidence = [row]
            if not torch.isfinite(vector).all():
                raise ValueError("nonfinite encoding")
            outputs.append(dict(
                row, vector=vector.cpu().tolist(), token_vectors=tokens.cpu().tolist(),
                evidence_ids=[item["evidence_id"] for item in evidence],
                locators=[item["locator"] for item in evidence],
                input_digest=digest(row), model_digest=manifest["model_digest"],
                representation_version=manifest["objective"] + "_v1"))
    return outputs


def read_jsonl(path, maximum=30000):
    rows = []
    with Path(path).open() as file:
        for line in file:
            if line.strip():
                rows.append(loads(line))
            if len(rows) > maximum:
                raise ValueError(f"input exceeds {maximum} rows; split export first")
    return rows


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as file:
        for row in rows:
            file.write(dumps(row) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--raw", required=True)
    prep.add_argument("--statistics-provenance", required=True)
    prep.add_argument("--output", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--input", required=True)
    fit.add_argument("--modality", choices=("behavior", "statistics"), required=True)
    fit.add_argument("--output-dir", required=True)
    fit.add_argument("--steps", type=int, default=1)
    fit.add_argument("--batch-size", type=int, default=8)
    fit.add_argument("--seed", type=int, default=20261026)
    fit.add_argument("--device", default="cpu")
    frozen = commands.add_parser("encode")
    frozen.add_argument("--input", required=True)
    frozen.add_argument("--model-dir", required=True)
    frozen.add_argument("--output", required=True)
    frozen.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.command == "prepare":
        raw = read_jsonl(args.raw)
        if any("export_row_count" in row for row in raw) and any(
            integer(row, "export_row_count") != len(raw) for row in raw
        ):
            raise ValueError("export result was clipped")
        write_jsonl(args.output, prepare(raw, read_jsonl(args.statistics_provenance)))
    elif args.command == "train":
        result = train(read_jsonl(args.input), args.modality, args.output_dir, steps=args.steps,
                       batch_size=args.batch_size, device=args.device, seed=args.seed)
        print(dumps(result))
    else:
        write_jsonl(args.output, encode(read_jsonl(args.input), args.model_dir, device=args.device))


if __name__ == "__main__":
    main()
