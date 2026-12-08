"""Load balancer placement: bucket assignment against rule bytes.

Every case builds the model, serializes it, restores it from those bytes and
only then scores the queries, so both objectives are measured on the shipped
snapshot and never on in-process state.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import placement as mod

QUALITY_MIN = 0.95
SIZE_MAX = 48


def _number(key):
    return int(str(key).split("_")[-1])


def _bucket(key, buckets, offset):
    return (_number(key) + offset) % buckets


def make_workload(seed=1, keys=200, buckets=6, offset=7, prefix="user", empty=False):
    rnd = random.Random(seed)
    seen = []
    for index in range(max(keys, buckets * 4)):
        key = "%s_%05d" % (prefix, index)
        seen.append({"key": key, "bucket": _bucket(key, buckets, offset)})
    rows = [] if empty else seen
    order = list(range(len(rows)))
    rnd.shuffle(order)
    rows = [rows[index] for index in order]
    asked = ["%s_%05d" % (prefix, index + keys + 11) for index in range(keys // 2)]
    truth = [_bucket(key, buckets, offset) for key in asked]
    return {"samples": rows, "queries": asked, "truth": truth}


def quality_of(preds, truth):
    hits = sum(1 for pred, want in zip(preds, truth) if pred == want)
    return hits / float(len(truth)) if truth else 0.0


CASES = [
    dict(seed=2201, keys=200, buckets=6, offset=7),
    dict(seed=2202, keys=240, buckets=12, offset=33),
    dict(seed=2203, keys=160, buckets=4, offset=0),
    dict(seed=2204, keys=180, buckets=8, offset=101),
    dict(seed=2205, keys=220, buckets=10, offset=55, prefix="sess"),
]


def check_preds(preds, workload):
    for pred in preds:
        assert isinstance(pred, int) and 0 <= pred < 256

def measure(**options):
    workload = make_workload(**options)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    assert len(preds) == len(workload["queries"]), "score must answer every query"
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(**options):
    quality, size = measure(**options)
    assert quality >= QUALITY_MIN, "quality %.4f below %.4f" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %d above %d" % (size, SIZE_MAX)


def accepted(quality, size):
    return quality >= QUALITY_MIN and size <= SIZE_MAX


def test_baseline_placement():
    assert_balanced(**CASES[0])


def test_many_buckets():
    assert_balanced(**CASES[1])


def test_zero_offset():
    assert_balanced(**CASES[2])


def test_large_offset():
    assert_balanced(**CASES[3])


def test_roundtrip_is_deterministic():
    workload = make_workload(**CASES[4])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    assert data == mod.serialize(mod.fit(workload["samples"]))
    restored = mod.deserialize(data)
    assert mod.score(restored, workload["queries"]) == mod.score(model, workload["queries"])
    quality = quality_of(mod.score(restored, workload["queries"]), workload["truth"])
    assert quality >= QUALITY_MIN
    assert len(data) <= SIZE_MAX
