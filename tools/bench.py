"""Benchmark for the load balancer placement rule."""

import argparse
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


def build(scale):
    if scale == "small":
        seed, keys, buckets, offset = 995, 140, 5, 3
    else:
        seed, keys, buckets, offset = 996, 320, 9, 11
    rnd = random.Random(seed)
    rows = []
    for index in range(max(keys, buckets * 6)):
        key = "sess_%06d" % index
        rows.append({"key": key, "bucket": _bucket(key, buckets, offset)})
    rnd.shuffle(rows)
    asked = ["sess_%06d" % (index + keys + 29) for index in range(keys // 2)]
    truth = [_bucket(key, buckets, offset) for key in asked]
    return rows, asked, truth


def quality_of(preds, truth):
    hits = sum(1 for pred, want in zip(preds, truth) if pred == want)
    return hits / float(len(truth)) if truth else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    args = parser.parse_args()
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    for scale in scales:
        samples, queries, truth = build(scale)
        model = mod.fit(samples)
        data = mod.serialize(model)
        restored = mod.deserialize(data)
        preds = mod.score(restored, queries)
        quality = quality_of(preds, truth)
        status = "PASS" if quality >= QUALITY_MIN and len(data) <= SIZE_MAX else "FAIL"
        print("scale=%-5s samples=%-4d queries=%-3d quality=%.4f size=%d "
              "quality_min=%.2f size_max=%d -> %s"
              % (scale, len(samples), len(queries), quality, len(data),
                 QUALITY_MIN, SIZE_MAX, status))


if __name__ == "__main__":
    main()
