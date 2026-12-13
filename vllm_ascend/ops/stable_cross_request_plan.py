# SPDX-License-Identifier: Apache-2.0
"""Pure host plan for whole short tree requests sharing one own-KV bucket.

Only requests whose complete query fits a single partial B16 packet are pooled.
Wide requests and bucket-crossing requests retain the original implementation.
Consequently pooling never re-gathers a request merely to recover its tail.
"""


def tail_groups(requests):
    buckets = {}
    seen_requests = set()
    seen_rows = set()
    for request in requests:
        req = request["request"]
        rows = request["rows"]
        assert type(req) is int and req >= 0 and req not in seen_requests
        seen_requests.add(req)
        assert rows and len(rows) == request["end"] - request["begin"]
        own_buckets = set()
        for row, visible in rows:
            assert type(row) is int and row not in seen_rows and request["begin"] <= row < request["end"]
            seen_rows.add(row)
            assert visible and all(type(x) is int and 0 <= x < request["kv_length"] for x in visible)
            own_buckets.add(((len(visible) + 127) // 128) * 128)
        if not 1 < len(rows) < 16 or len(own_buckets) != 1:
            continue
        bucket = next(iter(own_buckets))
        assert 128 <= bucket <= 2176
        buckets.setdefault(bucket, []).append(request)
    result = []
    for bucket, members in buckets.items():
        real = sum(len(x["rows"]) for x in members)
        calls = (real + 15) // 16
        if len(members) > 1 and calls < len(members):
            result.append(
                dict(bucket=bucket, requests=members, real_rows=real, old_SDK_calls=len(members), new_SDK_calls=calls)
            )
    return result


def packet_map(group):
    """Exact CPU reference for source ownership, lane order and real scatter."""
    rows = [
        (request["request"], row, tuple(visible)) for request in group["requests"] for row, visible in request["rows"]
    ]
    packets = [rows[start : start + 16] for start in range(0, len(rows), 16)]
    assert len(packets) == group["new_SDK_calls"]
    assert len({row for packet in packets for _, row, _ in packet}) == len(rows)
    return packets
