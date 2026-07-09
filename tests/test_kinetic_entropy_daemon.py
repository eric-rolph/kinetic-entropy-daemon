import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_pack_rand_pool_info_uses_kernel_layout():
    import kinetic_entropy_daemon as ked

    payload = bytes(range(32))

    packed = ked.pack_rand_pool_info(payload, entropy_bits=64)

    assert len(packed) == 8 + len(payload)
    assert packed[:8] == struct.pack("ii", 64, 32)
    assert packed[8:] == payload


def test_pack_rand_pool_info_rejects_entropy_claim_larger_than_payload():
    import kinetic_entropy_daemon as ked

    with pytest.raises(ValueError, match="entropy_bits"):
        ked.pack_rand_pool_info(b"\x00" * 32, entropy_bits=257)


def test_hash_motion_bytes_is_deterministic_and_domain_separated():
    import kinetic_entropy_daemon as ked

    digest = ked.hash_motion_bytes(b"motion", frame_counter=7, monotonic_ns=123)
    same_digest = ked.hash_motion_bytes(b"motion", frame_counter=7, monotonic_ns=123)
    changed_digest = ked.hash_motion_bytes(b"motion!", frame_counter=7, monotonic_ns=123)

    assert len(digest) == 32
    assert digest == same_digest
    assert digest != changed_digest


def test_extract_thresholded_flow_bytes_filters_small_motion():
    np = pytest.importorskip("numpy")
    import kinetic_entropy_daemon as ked

    flow = np.array(
        [
            [[0.1, 0.0], [3.0, 4.0]],
            [[0.6, 0.0], [0.0, 0.0]],
        ],
        dtype=np.float32,
    )

    raw, vector_count = ked.extract_thresholded_flow_bytes(flow, min_magnitude=1.0)

    expected = np.array([[3.0, 4.0]], dtype=np.float32).tobytes()
    assert vector_count == 1
    assert raw == expected


def test_inject_entropy_fd_calls_ioctl_with_packed_payload():
    import kinetic_entropy_daemon as ked

    calls = []

    def fake_ioctl(fd, request, arg):
        calls.append((fd, request, arg))
        return 0

    payload = b"\xaa" * 32

    ked.inject_entropy_fd(9, payload, entropy_bits=64, ioctl_func=fake_ioctl)

    assert len(calls) == 1
    fd, request, arg = calls[0]
    assert fd == 9
    assert request == ked.RNDADDENTROPY
    assert arg == ked.pack_rand_pool_info(payload, entropy_bits=64)
