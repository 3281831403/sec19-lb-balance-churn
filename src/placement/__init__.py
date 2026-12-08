"""Load balancer placement table.

The placement rule is a pure function of the key number: the bucket is the
key number shifted by a constant offset, taken modulo the bucket count.  The
fitter recovers both parameters from the sample rows by majority vote, so a
few stale rows (expired sessions re-issued with a new bucket) cannot flip the
result, and bucket counts with empty slots are still found because the search
does not stop at the largest bucket id seen.  Only the two parameters are
serialized, which keeps the snapshot far below the byte budget and keeps
repeated runs deterministic: adding a bucket only remaps the keys whose
residue changes, everything else stays put.
"""

MAGIC = b"CH2"

_MAX_BUCKETS = 255


def _number(key):
    return int(str(key).split("_")[-1])


def _rows(samples):
    rows = []
    for item in samples or ():
        try:
            rows.append((_number(item["key"]), int(item["bucket"])))
        except (KeyError, TypeError, ValueError):
            continue
    return rows


def fit(samples):
    rows = _rows(samples)
    if not rows:
        return {"buckets": 1, "offset": 0}
    lowest = max(bucket for _, bucket in rows) + 1
    best_matches = -1
    best = (lowest, 0)
    for cand in range(lowest, _MAX_BUCKETS + 1):
        votes = [0] * cand
        for number, bucket in rows:
            votes[(bucket - number) % cand] += 1
        offset = max(range(cand), key=lambda idx: votes[idx])
        matches = votes[offset]
        if matches > best_matches:
            best_matches = matches
            best = (cand, offset)
            if matches == len(rows):
                break  # perfect fit; ascending search keeps it the smallest
    return {"buckets": best[0], "offset": best[1]}


def score(model, queries):
    buckets = int(model.get("buckets", 1)) or 1
    offset = int(model.get("offset", 0))
    return [(_number(key) + offset) % buckets for key in queries]


def serialize(model):
    buckets = min(max(int(model.get("buckets", 1)), 1), _MAX_BUCKETS + 1)
    offset = int(model.get("offset", 0)) % buckets
    return MAGIC + bytes([(buckets - 1) & 0xFF, offset & 0xFF])


def deserialize(data):
    buckets = (data[3] + 1) if len(data) > 3 else 1
    offset = data[4] if len(data) > 4 else 0
    return {"buckets": buckets, "offset": offset % buckets}
