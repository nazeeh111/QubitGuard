"""Bind FrameNet inference to a snapshot of its checkpoint and training summary."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import pickle

from .provenance import validate_config
from .training import load_model


def _identity(summary):
    suffix = "_single" if summary["single_noise"] else ""
    return f'd{summary["distance"]}_{summary["variant"]}_s{summary["seed"]}{suffix}'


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
