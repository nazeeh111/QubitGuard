"""Bind FrameNet inference to a snapshot of its checkpoint and training summary."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import pickle
import re

import numpy as np

from .provenance import ALGORITHM_VERSION, dataset_fingerprint, source_fingerprint, validate_config
from .simulation import Setting, make_circuit
from .training import load_model


def _identity(summary):
    suffix = "_single" if summary["single_noise"] else ""
    return f'd{summary["distance"]}_{summary["variant"]}_s{summary["seed"]}{suffix}'


def _training_evidence(summary):
    """Rebuild the v1 source/config identity using the recorded training runtime."""
    config = summary["training_config"]
    distance = summary["distance"]
    source = dataset_fingerprint()
    versions = None
    for split, noises in (("train", summary["train_noise"]), ("validation", config["train_noise"])):
        records = summary[split + "_provenance"]
        per_setting = config[split + "_shots_per_setting"]
        if split == "train" and summary["single_noise"]:
            per_setting *= len(config["train_noise"])
        if (not isinstance(records, list) or not noises or len(records) != len(noises)
                or summary[split + "_shots"] != per_setting * len(noises)):
            raise ValueError(f"Incomplete {split} evidence")
        for noise, record in zip(noises, records, strict=True):
            setting = Setting(distance, noise)
            stream = sha256(f"{setting.key}:{split}".encode()).digest()[:8]
            seed = (int.from_bytes(stream, "little") & ((1 << 62)-1)) | ((split == "validation") << 62)
            expected = dict(schema_version=1, generator_sha256=source, setting=vars(setting),
                            split=split, seed=seed, shots=per_setting,
                            circuit_sha256=sha256(str(make_circuit(setting)).encode()).hexdigest(),
                            file=f"{split}_{setting.key}_n{per_setting}.npz")
            actual = {key: record[key] for key in expected}
            runtime = record["stim_version"], record["pymatching_version"]
            if (json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True)
                    or not re.fullmatch("[0-9a-f]{64}", record["sha256"])
                    or (versions and runtime != versions)):
                raise ValueError(f"Inconsistent {split} evidence at {setting.key}")
            versions = runtime

    # v1 includes NumPy in the digest but did not save it as a separate field.
    # Accept the release lock or the local training environment. Torch CPU wheel
    # suffixes can differ at inference, so hash the recorded value, not today's.
    identity = dict(config=config, distance=distance, variant=summary["variant"],
                    seed=summary["seed"], single_noise=summary["single_noise"],
                    algorithm=ALGORITHM_VERSION, source_sha256=source_fingerprint(),
                    torch=summary["torch_version"], stim=versions[0], pymatching=versions[1])
    for version in {np.__version__, "2.5.4"}:
        encoded = json.dumps(dict(identity, numpy=version), sort_keys=True).encode()
        if sha256(encoded).hexdigest() == summary.get("experiment_signature"):
            return
    raise ValueError("Missing or inconsistent training experiment signature")


@lru_cache(maxsize=16)
def model_for(name, checkpoint, metadata):
    """Content keys cover replacements, including edits with unchanged mtimes."""
    s = json.loads(metadata)
    config = s["training_config"]
    validate_config(config)
    digest = sha256(checkpoint).hexdigest()
    if (s["name"] != name or _identity(s) != name or type(s["single_noise"]) is not bool
            or type(s["distance"]) is not int or type(s["seed"]) is not int
            or s["distance"] not in (3, 5, 7) or s["variant"] not in config["models"]
            or s["train_noise"] != ([.007] if s["single_noise"] else config["train_noise"])
            or s["checkpoint_sha256"] != digest or s["checkpoint_bytes"] != len(checkpoint)):
        raise ValueError("Checkpoint identity differs from its filename or training summary")
    threshold = s["threshold"]
    if type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid validation threshold")
    _training_evidence(s)
    model, bundle = load_model(BytesIO(checkpoint))
    expected = dict(schema_version=1, distance=s["distance"], variant=s["variant"], seed=s["seed"],
                    width=config.get("width", 12), threshold=threshold, epoch=s["best_epoch"],
                    train_noise=s["train_noise"], training_profiles=["uniform"], basis="x")
    actual = {key: bundle[key] for key in expected}
    if (json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True)
            or model.parameters_count != s["parameters"]):
        raise ValueError("Checkpoint bundle disagrees with its training summary")
    return model, bundle, s


def checked_checkpoint(path: Path):
    """Open trusted local artifacts only. A published pair must match its manifest."""
    try:
        checkpoint, metadata = path.read_bytes(), path.with_suffix(".json").read_bytes()
        manifest = path.parents[1] / "SHA256SUMS"
        if manifest.is_file():
            lines = manifest.read_text().splitlines()
            for filename, content in ((path.name, checkpoint), (path.with_suffix(".json").name, metadata)):
                suffix = "  artifacts/" + filename
                if [line for line in lines if line.endswith(suffix)] != [sha256(content).hexdigest() + suffix]:
                    raise ValueError(f"{filename} differs from the release manifest")
        model, bundle, summary = model_for(path.stem, checkpoint, metadata)
        return model, bundle, summary, sha256(metadata).hexdigest()
    except (OSError, KeyError, ValueError, TypeError, AttributeError, RuntimeError, OverflowError,
            EOFError, pickle.UnpicklingError) as exc:
        detail = exc.strerror if isinstance(exc, OSError) else str(exc)
        raise ValueError(f"Cannot verify {path.stem}. Restore its original .pt and .json together. {detail}") from exc
