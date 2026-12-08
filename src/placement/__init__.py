"""Load balancer placement table (initial implementation).

The balancer derives the bucket from the decimal digits of the key number: the
digits are summed and the sum is shifted by a small constant before the bucket
count is applied.  A digit sum is cheap to recompute on every node and spreads
consecutive keys over different buckets, so only the bucket count has to be
remembered.
"""

MAGIC = b"CH2"


def _number(key):
    return int(str(key).split("_")[-1])


def _spread(key):
    return sum(int(char) for char in str(_number(key)))


def fit(samples):
    rows = [(str(item["key"]), int(item["bucket"])) for item in samples]
    buckets = max([bucket for _, bucket in rows] or [0]) + 1
    return {"buckets": buckets}


def score(model, queries):
    buckets = int(model.get("buckets", 1)) or 1
    return [(_spread(key) + 3) % buckets for key in queries]


def serialize(model):
    return MAGIC + bytes([int(model.get("buckets", 1)) & 0xFF])


def deserialize(data):
    return {"buckets": data[3]}
