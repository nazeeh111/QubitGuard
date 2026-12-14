"""Read-only checks of the evidence inside a v1 teaching shot. Standard library only."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re

LIMIT = 4 * 1024 * 1024
SETTINGS = ("distance", "noise", "seed", "profile", "basis")
DECODERS = ("standard", "correlated", "neural")
RUNTIME_FIELDS = {"pymatching_version", "numpy_version", "torch_version",
                  "checkpoint_sha256", "summary_sha256"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, limit, field):
    _require(type(value) is int and 0 <= value < limit, f"Invalid {field}")
    return value


def _number(value, low, high, field):
    _require(type(value) in (int, float) and low <= value <= high, f"Invalid {field}")
    return value


def _reject_token(token):
    raise ValueError(f"Non-finite JSON number {token}")


def _unique(pairs):
    result = dict(pairs)
    _require(len(result) == len(pairs), "Duplicate JSON member")
    return result


def _rows(value, field):
    _require(isinstance(value, list), f"Expected an array of {field}")
    return value


def _mechanisms(rows, n):
    events, seen, truth = set(), set(), 0
    for row in _rows(rows, "sampled mechanisms"):
        index = _integer(row["mechanism"], 2**31, "mechanism index")
        _require(index not in seen, "Duplicate sampled mechanism")
        seen.add(index)
        hits = _rows(row["detectors"], "mechanism detector IDs")
        ids = {_integer(i, n, "mechanism detector") for i in hits}
        _require(len(ids) == len(hits), "Repeated detector in mechanism")
        events ^= ids
        truth ^= _integer(row["logical"], 2, "mechanism logical flip")
    return events, truth


def _recovery(rows, n, events, name):
    parity, logical, edges = set(), 0, {}
    for edge in _rows(rows, name + " edges"):
        a = _integer(edge["a"], n, "edge detector")
        b = -1 if edge["b"] is None else _integer(edge["b"], n, "edge detector")
        pair = tuple(sorted((a, b)))
        _require(a != b and pair not in edges, f"Repeated or degenerate {name} edge")
        parity ^= {a} if b < 0 else {a, b}
        edges[pair] = _integer(edge["logical"], 2, "edge logical flip")
        logical ^= edges[pair]
    _require(parity == events, f"{name} correction has the wrong detector parity")
    return edges, logical


def inspect_shot(record):
    """Recover the recorded syndrome and logical classes without trusting verdicts."""
    _require(record["schema"] == "qubitguard.shot/v1", "Expected a qubitguard.shot/v1 record")
    _require(isinstance(record["software_version"], str) and record["software_version"], "Missing software version")
    shot = record["shot"]
    settings = {key: shot[key] for key in SETTINGS}
    d = shot["distance"]
    _require(type(d) is int and d in (3, 5, 7) and type(shot["rounds"]) is int and shot["rounds"] == d,
             "Invalid surface memory dimensions")
    _require(shot["basis"] in ("x", "z") and shot["profile"] in ("uniform", "biased"), "Unknown circuit")
    _integer(shot["seed"], 2**53, "seed")
    _number(shot["noise"], .0001, .03, "noise")
    detectors = _rows(shot["detectors"], "detectors")
    n = d * (d*d - 1)
    _require(len(detectors) == n, "Wrong detector count")
    events = set()
    for i, detector in enumerate(detectors):
        _require(_integer(detector["id"], n, "detector ID") == i and type(detector["event"]) is bool,
                 "Detector IDs or event flags are inconsistent")
        if detector["event"]:
            events.add(i)
    injected, truth = _mechanisms(shot["injected_errors"], n)
    pred, model = shot["predictions"], shot["model"]
    _require(injected == events and truth == _integer(pred["actual"], 2, "truth"),
             "Sampled mechanisms disagree with detector events or logical truth")
    supported = model["supported"]
    _require(type(supported) is bool and (not supported or shot["basis"] == "x"), "Wrong neural scope")
    provenance = shot["provenance"]
    _require(re.fullmatch("[0-9a-f]{64}", provenance["circuit_sha256"]), "Invalid circuit digest")
    if RUNTIME_FIELDS.intersection(provenance):
        _require(RUNTIME_FIELDS <= provenance.keys(), "Incomplete runtime identity")
        for key in ("checkpoint_sha256", "summary_sha256"):
            value = provenance[key]
            _require(re.fullmatch("[0-9a-f]{64}", value or "") if supported else value is None,
                     f"Invalid {key}")

    results, known = {}, {}
    for name in DECODERS:
        edges = shot["corrections"][name]
        success, certificate = shot["success"][name], shot["certificate"][name]
        if name == "neural" and not supported:
            _require(edges == [] and all(v is None for v in (success, certificate, pred[name],
                     pred["neural_probability"], pred["logical_toggle"])), "Unexpected neural evidence")
            results[name] = None
            continue
        edge_map, flip = _recovery(edges, n, events, name)
        for pair, bit in edge_map.items():
            _require(known.setdefault(pair, bit) == bit, "Conflicting logical tags for one edge")
        _require(_integer(pred[name], 2, name + " prediction") == flip and certificate is True
                 and success is (flip == truth), f"{name} logical class or verdict disagrees with its edges")
        if name == "standard":
            standard = edge_map
        changes = len(edge_map.keys() ^ standard.keys())
        results[name] = {"logical_flip": flip, "matches_truth": flip == truth, "edges": len(edges),
                         "changes_from_standard": changes, "logical_xor": flip ^ pred["standard"]}
        if name == "neural":
            score = _number(pred["neural_probability"], 0, 1, "neural score")
            threshold = _number(model["threshold"], 0, 1, "decision threshold")
            toggle = _integer(pred["logical_toggle"], 2, "logical toggle")
            _require(toggle == int(score > threshold) == (flip ^ pred["standard"])
                     and (toggle or not changes), "Inconsistent residual threshold, toggle or recovery")
    return {"parity_checked": True, "settings": settings, "detectors": n,
            "active_detectors": sorted(events), "simulated_truth": truth, "recoveries": results,
            "reported_checkpoint_sha256": provenance.get("checkpoint_sha256"), "replayed": False,
            "scope": "Internal XOR and verdict checks only. Graph membership, simulator and model identity "
                     "require a fresh replay. A wrong logical prediction can satisfy all detector bits."}


def read_shot(path: Path):
    with path.open("rb") as stream:
        data = stream.read(LIMIT + 1)
    _require(len(data) <= LIMIT, "Expected a shot file up to 4 MiB")
    try:
        record = json.loads(data, object_pairs_hook=_unique, parse_constant=_reject_token)
        result = inspect_shot(record)
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError, RecursionError) as exc:
        raise ValueError(f"Malformed or incomplete shot data ({exc})") from exc
    return record, {**result, "file_sha256": sha256(data).hexdigest()}


def compare_replay(saved, fresh):
    """Compare exactly except timings. Browser JSON can emit 1 instead of 1.0."""
    def same(a, b):
        if isinstance(b, float):
            return type(a) in (float, int) and math.isfinite(b) and a == b
        if type(a) is not type(b):
            return False
        if isinstance(b, dict):
            return a.keys() == b.keys() and all(same(a[k], v) for k, v in b.items())
        if isinstance(b, list):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
        return a == b

    fields = {key: value for key, value in fresh.items() if key != "latency_us"}
    legacy = not RUNTIME_FIELDS.intersection(saved["provenance"])
    if legacy:
        fields["provenance"] = {k: v for k, v in fresh["provenance"].items() if k not in RUNTIME_FIELDS}
    for key, value in fields.items():
        _require(same(saved.get(key), value), f"Replay differs at {key}. Check the original runtime and checkpoint.")
    return {"replayed": True, "runtime": fresh["provenance"],
            "scope": "Fresh simulation agrees on recorded scientific fields, excluding timing. " +
                     ("Legacy record lacks a model digest and complete runtime identity." if legacy else
                      "Recorded runtime and available model digests match.")}
