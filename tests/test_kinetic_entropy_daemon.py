import configparser
import logging
import shlex
import struct
import sys
import threading
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _make_textured_bgr_frame(np, seed: int, size: tuple[int, int] = (8, 8)):
    rng = np.random.default_rng(seed)
    gray = rng.integers(0, 256, size=size, dtype=np.uint8)
    return np.repeat(gray[..., None], 3, axis=2)


def _make_diverse_flow(np, seed: int, shape: tuple[int, int] = (8, 8), base: float = 3.5):
    rng = np.random.default_rng(seed)
    return rng.normal(loc=base, scale=1.2, size=(shape[0], shape[1], 2)).astype(np.float32)


def _make_fake_cv2(capture_factory, flow_calc):
    class FakeDIS:
        def calc(self, prev, curr, out):
            return flow_calc(prev, curr, out)

    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.CAP_V4L2 = 200  # type: ignore[attr-defined]
    fake_cv2.CAP_PROP_FRAME_WIDTH = 3  # type: ignore[attr-defined]
    fake_cv2.CAP_PROP_FRAME_HEIGHT = 4  # type: ignore[attr-defined]
    fake_cv2.CAP_PROP_FPS = 5  # type: ignore[attr-defined]
    fake_cv2.COLOR_BGR2GRAY = 6  # type: ignore[attr-defined]
    fake_cv2.DISOPTICAL_FLOW_PRESET_FAST = 1  # type: ignore[attr-defined]
    fake_cv2.VideoCapture = capture_factory  # type: ignore[attr-defined]
    fake_cv2.cvtColor = lambda frame, _code: frame[..., 0]  # type: ignore[attr-defined]
    fake_cv2.DISOpticalFlow_create = lambda _preset: FakeDIS()  # type: ignore[attr-defined]
    return fake_cv2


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


def test_pack_rand_pool_info_validation_edge_cases():
    import kinetic_entropy_daemon as ked

    with pytest.raises(TypeError, match="bytes-like"):
        ked.pack_rand_pool_info("not-bytes", entropy_bits=8)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="empty"):
        ked.pack_rand_pool_info(b"", entropy_bits=0)

    with pytest.raises(ValueError, match="non-negative"):
        ked.pack_rand_pool_info(b"\x01" * 32, entropy_bits=-1)

    packed = ked.pack_rand_pool_info(bytearray(b"\xff" * 32), entropy_bits=256)
    assert packed[:8] == struct.pack("ii", 256, 32)


def test_hash_motion_bytes_is_deterministic_and_domain_separated():
    import kinetic_entropy_daemon as ked

    digest = ked.hash_motion_bytes(b"motion", frame_counter=7, monotonic_ns=123)
    same_digest = ked.hash_motion_bytes(b"motion", frame_counter=7, monotonic_ns=123)
    changed_digest = ked.hash_motion_bytes(b"motion!", frame_counter=7, monotonic_ns=123)
    next_frame_digest = ked.hash_motion_bytes(b"motion", frame_counter=8, monotonic_ns=123)
    later_ts_digest = ked.hash_motion_bytes(b"motion", frame_counter=7, monotonic_ns=124)

    assert len(digest) == 32
    assert digest == same_digest
    assert digest != changed_digest
    assert digest != next_frame_digest
    assert digest != later_ts_digest


def test_hash_motion_bytes_rejects_empty():
    import kinetic_entropy_daemon as ked

    with pytest.raises(ValueError, match="empty"):
        ked.hash_motion_bytes(b"", frame_counter=1, monotonic_ns=1)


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


def test_extract_thresholded_flow_bytes_edge_cases():
    np = pytest.importorskip("numpy")
    import kinetic_entropy_daemon as ked

    still_flow = np.zeros((2, 2, 2), dtype=np.float32)
    assert ked.extract_thresholded_flow_bytes(still_flow, min_magnitude=0.5) == (b"", 0)

    with pytest.raises(ValueError, match="non-negative"):
        ked.extract_thresholded_flow_bytes(still_flow, min_magnitude=-0.1)

    with pytest.raises(ValueError, match="shape"):
        ked.extract_thresholded_flow_bytes(np.zeros((2, 2), dtype=np.float32), min_magnitude=0.5)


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


def test_inject_entropy_fd_uses_mocked_fcntl_when_ioctl_omitted(monkeypatch):
    import kinetic_entropy_daemon as ked

    calls = []
    fake_fcntl = types.ModuleType("fcntl")

    def fake_ioctl(fd, request, arg):
        calls.append((fd, request, arg))
        return 0

    fake_fcntl.ioctl = fake_ioctl  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fcntl", fake_fcntl)

    payload = b"\x55" * 32
    ked.inject_entropy_fd(11, payload, entropy_bits=32)

    assert calls == [(11, ked.RNDADDENTROPY, ked.pack_rand_pool_info(payload, entropy_bits=32))]


def test_create_optical_flow_engine_selection_and_calc():
    import kinetic_entropy_daemon as ked

    class FakeDIS:
        def calc(self, prev, curr, out):
            return ("dis", prev, curr, out)

    cv2_with_dis = types.SimpleNamespace(
        DISOPTICAL_FLOW_PRESET_FAST=1,
        DISOpticalFlow_create=lambda preset: FakeDIS(),
        calcOpticalFlowFarneback=lambda *args: ("farneback", args[0], args[1]),
    )
    cv2_without_dis = types.SimpleNamespace(
        calcOpticalFlowFarneback=lambda *args: ("farneback", args[0], args[1]),
    )

    engine_auto = ked.create_optical_flow_engine(cv2_with_dis, "auto")
    assert engine_auto.algorithm == "dis"
    assert engine_auto.calc("p", "c") == ("dis", "p", "c", None)

    engine_fallback = ked.create_optical_flow_engine(cv2_without_dis, "auto")
    assert engine_fallback.algorithm == "farneback"
    assert engine_fallback.calc("p", "c") == ("farneback", "p", "c")

    with pytest.raises(RuntimeError, match="DISOpticalFlow_create"):
        ked.create_optical_flow_engine(cv2_without_dis, "dis")

    with pytest.raises(ValueError, match="algorithm"):
        ked.create_optical_flow_engine(cv2_with_dis, "unknown")


def test_open_camera_and_frame_to_gray():
    import kinetic_entropy_daemon as ked

    class FakeCapture:
        def __init__(self, opened):
            self._opened = opened
            self.props = {}
            self.released = False

        def isOpened(self):
            return self._opened

        def set(self, prop, value):
            self.props[prop] = value

        def release(self):
            self.released = True

    closed_cap = FakeCapture(False)
    cv2_closed = types.SimpleNamespace(
        CAP_V4L2=200,
        VideoCapture=lambda dev, backend: closed_cap,
    )
    with pytest.raises(ked.CameraError, match="unable to open"):
        ked.open_camera(cv2_closed, "/dev/video0", 640, 480, 15.0)
    assert closed_cap.released

    open_cap = FakeCapture(True)
    cv2_open = types.SimpleNamespace(
        CAP_V4L2=200,
        CAP_PROP_FRAME_WIDTH=3,
        CAP_PROP_FRAME_HEIGHT=4,
        CAP_PROP_FPS=5,
        COLOR_BGR2GRAY=6,
        VideoCapture=lambda dev, backend: open_cap,
        cvtColor=lambda frame, code: ("gray", frame, code),
    )
    cap = ked.open_camera(cv2_open, "/dev/video0", 320, 240, 10.0)
    assert cap is open_cap
    assert open_cap.props == {3: 320.0, 4: 240.0, 5: 10.0}
    assert ked.frame_to_gray(cv2_open, "bgr") == ("gray", "bgr", 6)

    with pytest.raises(ked.CameraError, match="empty"):
        ked.frame_to_gray(cv2_open, None)


def test_validate_args_defaults_and_rejections():
    import kinetic_entropy_daemon as ked

    parser = ked.build_arg_parser()
    defaults = parser.parse_args([])
    ked.validate_args(defaults)

    bad_cases = [
        ["--width", "0"],
        ["--height", "-1"],
        ["--fps", "-5"],
        ["--min-vectors", "0"],
        ["--motion-threshold", "-0.1"],
        ["--inject-interval", "-1"],
        ["--reconnect-delay", "-1"],
        ["--entropy-bits", "257"],
        ["--entropy-bits", "-1"],
    ]
    for argv in bad_cases:
        with pytest.raises(ValueError):
            ked.validate_args(parser.parse_args(argv))


def test_process_camera_stream_injects_via_mocked_cv2_and_fcntl(monkeypatch):
    np = pytest.importorskip("numpy")
    import kinetic_entropy_daemon as ked

    stop_event = threading.Event()
    frames = [_make_textured_bgr_frame(np, seed=1), _make_textured_bgr_frame(np, seed=2)]
    read_idx = 0
    released = False

    class FakeCapture:
        def isOpened(self):
            return True

        def set(self, _prop, _value):
            pass

        def read(self):
            nonlocal read_idx
            if read_idx < len(frames):
                frame = frames[read_idx]
                read_idx += 1
                return True, frame
            stop_event.set()
            return False, None

        def release(self):
            nonlocal released
            released = True

    diverse_flow = _make_diverse_flow(np, seed=10, shape=(8, 8))
    fake_cv2 = _make_fake_cv2(
        lambda _dev, _backend: FakeCapture(),
        lambda _prev, _curr, _out: diverse_flow,
    )

    ioctl_calls = []
    fake_fcntl = types.ModuleType("fcntl")
    fake_fcntl.ioctl = lambda fd, req, arg: ioctl_calls.append((fd, req, arg))  # type: ignore[attr-defined]

    opened_paths = []
    closed_fds = []
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setitem(sys.modules, "fcntl", fake_fcntl)
    monkeypatch.setattr(ked, "open_random_device", lambda path: (opened_paths.append(path), 42)[1])
    monkeypatch.setattr(ked.os, "close", lambda fd: closed_fds.append(fd))

    args = ked.build_arg_parser().parse_args(
        ["--min-vectors", "2", "--entropy-bits", "64", "--reconnect-delay", "0"]
    )
    rc = ked.process_camera_stream(args, stop_event)

    assert rc == 0
    assert opened_paths == ["/dev/random"]
    assert closed_fds == [42]
    assert released is True
    assert len(ioctl_calls) == 1
    fd, req, packet = ioctl_calls[0]
    assert fd == 42
    assert req == ked.RNDADDENTROPY
    assert packet[:8] == struct.pack("ii", 64, 32)
    assert len(packet) == 40


def test_process_camera_stream_dry_run_skips_random_device(monkeypatch):
    np = pytest.importorskip("numpy")
    import kinetic_entropy_daemon as ked

    stop_event = threading.Event()
    frames = [_make_textured_bgr_frame(np, seed=3), _make_textured_bgr_frame(np, seed=4)]
    calls = 0

    class FakeCapture:
        def isOpened(self):
            return True

        def set(self, _prop, _value):
            pass

        def read(self):
            nonlocal calls
            if calls < len(frames):
                frame = frames[calls]
                calls += 1
                return True, frame
            stop_event.set()
            return False, None

        def release(self):
            pass

    diverse_flow = _make_diverse_flow(np, seed=11, shape=(8, 8))
    fake_cv2 = _make_fake_cv2(
        lambda _dev, _backend: FakeCapture(),
        lambda _prev, _curr, _out: diverse_flow,
    )

    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setattr(
        ked,
        "open_random_device",
        lambda _path: (_ for _ in ()).throw(AssertionError("should not open /dev/random")),
    )

    args = ked.build_arg_parser().parse_args(
        ["--dry-run", "--min-vectors", "2", "--reconnect-delay", "0"]
    )
    assert ked.process_camera_stream(args, stop_event) == 0


def test_frame_digest_and_pixel_std():
    np = pytest.importorskip("numpy")
    import kinetic_entropy_daemon as ked

    frame_a = np.arange(16, dtype=np.uint8).reshape(4, 4)
    frame_b = frame_a.copy()
    frame_c = frame_a.copy()
    frame_c[0, 0] = 255
    frame_reshaped = frame_a.reshape(2, 8)

    assert ked.frame_digest(frame_a) == ked.frame_digest(frame_b)
    assert ked.frame_digest(frame_a) != ked.frame_digest(frame_c)
    assert ked.frame_digest(frame_a) != ked.frame_digest(frame_reshaped)
    assert ked.frame_digest(b"abc") == ked.frame_digest(bytearray(b"abc"))
    assert ked.frame_digest(b"abc") != ked.frame_digest(b"abd")

    assert ked.frame_pixel_std(np.zeros((8, 8), dtype=np.uint8)) == 0.0
    assert ked.frame_pixel_std(np.full((8, 8), 255, dtype=np.uint8)) == 0.0
    assert ked.frame_pixel_std(frame_a) > 2.0

    with pytest.raises(ked.CameraError, match="empty"):
        ked.frame_pixel_std(np.empty((0, 0), dtype=np.uint8))


def test_estimate_motion_entropy_rejects_degenerate_and_accepts_diverse():
    np = pytest.importorskip("numpy")
    import kinetic_entropy_daemon as ked

    zeros = ked.estimate_motion_entropy(b"\x00" * 512)
    assert zeros.bits_per_byte == 0.0
    assert zeros.estimated_bits == 0
    assert ked.credit_entropy_bits(64, zeros, min_motion_entropy=1.5) is None

    constant_flow = np.full((64, 2), 3.0, dtype=np.float32).tobytes()
    const_est = ked.estimate_motion_entropy(constant_flow)
    assert const_est.bits_per_byte < 1.5
    assert ked.credit_entropy_bits(64, const_est, min_motion_entropy=1.5) is None

    repeated_4b = b"\xde\xad\xbe\xef" * 64
    rep4_est = ked.estimate_motion_entropy(repeated_4b)
    assert rep4_est.bits_per_byte < 1.5
    assert ked.credit_entropy_bits(64, rep4_est, min_motion_entropy=1.5) is None

    repeated_8b = b"\xa1\x3f\x7c\x09\xe4\x55\x18\xd2" * 64
    rep8_est = ked.estimate_motion_entropy(repeated_8b)
    assert rep8_est.bits_per_byte < 1.5
    assert ked.credit_entropy_bits(64, rep8_est, min_motion_entropy=1.5) is None

    linear_ramp = bytes(range(256)) * 4
    ramp_est = ked.estimate_motion_entropy(linear_ramp)
    assert ramp_est.diff_min_entropy == 0.0
    assert ramp_est.bits_per_byte == 0.0
    assert ked.credit_entropy_bits(64, ramp_est, min_motion_entropy=1.5) is None

    tiny = ked.estimate_motion_entropy(b"\x42")
    assert tiny.estimated_bits == 0
    assert ked.credit_entropy_bits(64, tiny, min_motion_entropy=0.0) is None

    with pytest.raises(TypeError, match="bytes-like"):
        ked.estimate_motion_entropy("not-bytes")  # type: ignore[arg-type]

    rng = np.random.default_rng(123)
    diverse_flow = rng.normal(loc=2.5, scale=0.9, size=(128, 2)).astype(np.float32).tobytes()
    diverse_est = ked.estimate_motion_entropy(diverse_flow)
    assert diverse_est.bits_per_byte >= 1.5
    assert diverse_est.estimated_bits >= 64
    assert ked.credit_entropy_bits(64, diverse_est, min_motion_entropy=1.5) == 64


def test_credit_entropy_bits_caps_conservatively_and_validates():
    np = pytest.importorskip("numpy")
    import kinetic_entropy_daemon as ked

    # Small genuine diverse sample (32 bytes = 4 float32 vectors): must cap below 64 bits
    rng = np.random.default_rng(42)
    small_diverse = rng.normal(loc=3.0, scale=1.0, size=(4, 2)).astype(np.float32).tobytes()
    est = ked.estimate_motion_entropy(small_diverse)
    assert est.bits_per_byte >= 1.5
    assert 0 < est.estimated_bits < 64

    credited = ked.credit_entropy_bits(64, est, min_motion_entropy=1.5)
    assert credited == est.estimated_bits
    assert credited is not None and 0 < credited < 64

    # Zero-credit mixing is allowed only if the diversity floor is met
    assert ked.credit_entropy_bits(0, est, min_motion_entropy=1.5) == 0
    assert ked.credit_entropy_bits(0, est, min_motion_entropy=7.5) is None

    # Even if min_motion_entropy=0 disables the threshold, all-zeros cannot credit positive bits
    zeros = ked.estimate_motion_entropy(b"\x00" * 128)
    assert ked.credit_entropy_bits(32, zeros, min_motion_entropy=0.0) is None

    with pytest.raises(ValueError, match="requested_bits"):
        ked.credit_entropy_bits(-1, est, min_motion_entropy=1.5)
    with pytest.raises(ValueError, match="requested_bits"):
        ked.credit_entropy_bits(257, est, min_motion_entropy=1.5)
    with pytest.raises(ValueError, match="min_motion_entropy"):
        ked.credit_entropy_bits(64, est, min_motion_entropy=-0.1)
    with pytest.raises(ValueError, match="min_motion_entropy"):
        ked.credit_entropy_bits(64, est, min_motion_entropy=8.1)
    with pytest.raises(ValueError, match="min_motion_entropy"):
        ked.credit_entropy_bits(64, est, min_motion_entropy=float("nan"))


def test_validate_args_health_guard_defaults_and_bounds():
    import kinetic_entropy_daemon as ked

    parser = ked.build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.min_frame_std == ked.DEFAULT_MIN_FRAME_STD
    assert defaults.max_stalled_frames == ked.DEFAULT_MAX_STALLED_FRAMES
    assert defaults.min_motion_entropy == ked.DEFAULT_MIN_MOTION_ENTROPY
    ked.validate_args(defaults)

    # Valid boundary overrides (including 0 to disable optional guards)
    for argv in [
        ["--min-frame-std", "0"],
        ["--max-stalled-frames", "0"],
        ["--min-motion-entropy", "0"],
        ["--min-motion-entropy", "8"],
    ]:
        ked.validate_args(parser.parse_args(argv))

    # Out-of-bounds and non-finite rejections
    for argv in [
        ["--min-frame-std", "-0.1"],
        ["--min-frame-std", "nan"],
        ["--min-frame-std", "inf"],
        ["--max-stalled-frames", "-1"],
        ["--min-motion-entropy", "-0.1"],
        ["--min-motion-entropy", "8.1"],
        ["--min-motion-entropy", "nan"],
        ["--fps", "nan"],
        ["--motion-threshold", "inf"],
    ]:
        with pytest.raises(ValueError):
            ked.validate_args(parser.parse_args(argv))


def test_process_camera_stream_rejects_stalled_frames_and_reconnects(monkeypatch, caplog):
    np = pytest.importorskip("numpy")
    import kinetic_entropy_daemon as ked

    stop_event = threading.Event()
    frozen = _make_textured_bgr_frame(np, seed=20)
    recovered_a = _make_textured_bgr_frame(np, seed=21)
    recovered_b = _make_textured_bgr_frame(np, seed=22)

    # First open: 1 baseline + 3 identical frozen frames -> triggers reconnect at max_stalled_frames=3
    # Second open: 2 distinct healthy frames -> 1 injection, then stop
    sessions = [
        [frozen, frozen.copy(), frozen.copy(), frozen.copy()],
        [recovered_a, recovered_b],
    ]
    open_count = 0
    released_sessions = []

    class FakeCapture:
        def __init__(self, idx, session_frames):
            self._idx = idx
            self._frames = session_frames
            self._pos = 0

        def isOpened(self):
            return True

        def set(self, _prop, _value):
            pass

        def read(self):
            if self._pos < len(self._frames):
                frame = self._frames[self._pos]
                self._pos += 1
                return True, frame
            stop_event.set()
            return False, None

        def release(self):
            released_sessions.append(self._idx)

    def open_capture(_dev, _backend):
        nonlocal open_count
        idx = open_count
        open_count += 1
        return FakeCapture(idx, sessions[idx])

    diverse_flow = _make_diverse_flow(np, seed=23, shape=(8, 8))
    fake_cv2 = _make_fake_cv2(open_capture, lambda _p, _c, _o: diverse_flow)

    ioctl_calls = []
    fake_fcntl = types.ModuleType("fcntl")
    fake_fcntl.ioctl = lambda fd, req, arg: ioctl_calls.append((fd, req, arg))  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setitem(sys.modules, "fcntl", fake_fcntl)
    monkeypatch.setattr(ked, "open_random_device", lambda _path: 55)
    monkeypatch.setattr(ked.os, "close", lambda _fd: None)

    args = ked.build_arg_parser().parse_args(
        [
            "--min-vectors",
            "2",
            "--entropy-bits",
            "64",
            "--max-stalled-frames",
            "3",
            "--reconnect-delay",
            "0",
        ]
    )

    with caplog.at_level(logging.WARNING):
        rc = ked.process_camera_stream(args, stop_event)

    assert rc == 0
    assert open_count == 2
    assert released_sessions == [0, 1]
    assert len(ioctl_calls) == 1
    assert any("stalled" in rec.message for rec in caplog.records)
    assert any("reconnecting" in rec.message for rec in caplog.records)


def test_process_camera_stream_stalled_frames_skip_without_reconnect_when_zero(monkeypatch, caplog):
    np = pytest.importorskip("numpy")
    import kinetic_entropy_daemon as ked

    stop_event = threading.Event()
    frozen = _make_textured_bgr_frame(np, seed=30)
    frames = [frozen] + [frozen.copy() for _ in range(5)]
    pos = 0
    open_count = 0

    class FakeCapture:
        def isOpened(self):
            return True

        def set(self, _prop, _value):
            pass

        def read(self):
            nonlocal pos
            if pos < len(frames):
                frame = frames[pos]
                pos += 1
                return True, frame
            stop_event.set()
            return False, None

        def release(self):
            pass

    def open_capture(_dev, _backend):
        nonlocal open_count
        open_count += 1
        return FakeCapture()

    diverse_flow = _make_diverse_flow(np, seed=31, shape=(8, 8))
    fake_cv2 = _make_fake_cv2(open_capture, lambda _p, _c, _o: diverse_flow)

    ioctl_calls = []
    fake_fcntl = types.ModuleType("fcntl")
    fake_fcntl.ioctl = lambda fd, req, arg: ioctl_calls.append((fd, req, arg))  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setitem(sys.modules, "fcntl", fake_fcntl)
    monkeypatch.setattr(ked, "open_random_device", lambda _path: 56)
    monkeypatch.setattr(ked.os, "close", lambda _fd: None)

    args = ked.build_arg_parser().parse_args(
        [
            "--min-vectors",
            "2",
            "--max-stalled-frames",
            "0",
            "--reconnect-delay",
            "0",
        ]
    )

    with caplog.at_level(logging.WARNING):
        rc = ked.process_camera_stream(args, stop_event)

    assert rc == 0
    assert open_count == 1
    assert ioctl_calls == []
    stall_warnings = [rec for rec in caplog.records if "camera frame stalled" in rec.message]
    assert len(stall_warnings) == 1  # throttled across consecutive identical frames


def test_process_camera_stream_throttles_intermittent_stall_warnings(monkeypatch, caplog):
    np = pytest.importorskip("numpy")
    import kinetic_entropy_daemon as ked

    stop_event = threading.Event()
    frame_a = _make_textured_bgr_frame(np, seed=32)
    frame_b = _make_textured_bgr_frame(np, seed=33)
    frame_c = _make_textured_bgr_frame(np, seed=34)
    frames = [frame_a, frame_a.copy(), frame_b, frame_b.copy(), frame_c, frame_c.copy()]
    pos = 0
    open_count = 0

    class FakeCapture:
        def isOpened(self):
            return True

        def set(self, _prop, _value):
            pass

        def read(self):
            nonlocal pos
            if pos < len(frames):
                frame = frames[pos]
                pos += 1
                return True, frame
            stop_event.set()
            return False, None

        def release(self):
            pass

    def open_capture(_dev, _backend):
        nonlocal open_count
        open_count += 1
        return FakeCapture()

    diverse_flow = _make_diverse_flow(np, seed=35, shape=(8, 8))
    fake_cv2 = _make_fake_cv2(open_capture, lambda _p, _c, _o: diverse_flow)

    ioctl_calls = []
    fake_fcntl = types.ModuleType("fcntl")
    fake_fcntl.ioctl = lambda fd, req, arg: ioctl_calls.append((fd, req, arg))  # type: ignore[attr-defined]

    # Advance monotonic clock in small steps strictly within HEALTH_WARN_INTERVAL_SECONDS
    clock = 100.0

    def fake_monotonic():
        nonlocal clock
        clock += 0.1
        return clock

    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setitem(sys.modules, "fcntl", fake_fcntl)
    monkeypatch.setattr(ked, "open_random_device", lambda _path: 59)
    monkeypatch.setattr(ked.os, "close", lambda _fd: None)
    monkeypatch.setattr(ked.time, "monotonic", fake_monotonic)

    # max_stalled_frames=2 proves stalled_frames resets on each distinct frame
    # (3 total duplicate frames across A, B, C must not trigger a stall reconnect)
    args = ked.build_arg_parser().parse_args(
        [
            "--min-vectors",
            "2",
            "--max-stalled-frames",
            "2",
            "--inject-interval",
            "0",
            "--reconnect-delay",
            "0",
        ]
    )

    with caplog.at_level(logging.WARNING):
        rc = ked.process_camera_stream(args, stop_event)

    assert rc == 0
    assert open_count == 1
    assert len(ioctl_calls) == 2
    stall_warnings = [rec for rec in caplog.records if "camera frame stalled" in rec.message]
    assert len(stall_warnings) == 1
    assert not any("camera stream stalled" in rec.message for rec in caplog.records)


def test_process_camera_stream_rejects_covered_dark_and_saturated_frames(monkeypatch, caplog):
    np = pytest.importorskip("numpy")
    import kinetic_entropy_daemon as ked

    dark = np.zeros((8, 8, 3), dtype=np.uint8)
    dark_noise = np.zeros((8, 8, 3), dtype=np.uint8)
    dark_noise[::2, ::2, :] = 1  # tiny dark-current noise: std ~= 0.43 < 2.0
    saturated = np.full((8, 8, 3), 255, dtype=np.uint8)

    def run_stream(extra_args):
        stop_event = threading.Event()
        frames = [dark, dark_noise, saturated]
        pos = 0

        class FakeCapture:
            def isOpened(self):
                return True

            def set(self, _prop, _value):
                pass

            def read(self):
                nonlocal pos
                if pos < len(frames):
                    frame = frames[pos]
                    pos += 1
                    return True, frame
                stop_event.set()
                return False, None

            def release(self):
                pass

        diverse_flow = _make_diverse_flow(np, seed=40, shape=(8, 8))
        fake_cv2 = _make_fake_cv2(
            lambda _dev, _backend: FakeCapture(),
            lambda _p, _c, _o: diverse_flow,
        )

        ioctl_calls = []
        fake_fcntl = types.ModuleType("fcntl")
        fake_fcntl.ioctl = lambda fd, req, arg: ioctl_calls.append((fd, req, arg))  # type: ignore[attr-defined]

        monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
        monkeypatch.setitem(sys.modules, "fcntl", fake_fcntl)
        monkeypatch.setattr(ked, "open_random_device", lambda _path: 57)
        monkeypatch.setattr(ked.os, "close", lambda _fd: None)

        args = ked.build_arg_parser().parse_args(
            ["--min-vectors", "2", "--inject-interval", "0", "--reconnect-delay", "0", *extra_args]
        )
        rc = ked.process_camera_stream(args, stop_event)
        return rc, ioctl_calls

    with caplog.at_level(logging.WARNING):
        rc_default, calls_default = run_stream([])

    assert rc_default == 0
    assert calls_default == []
    assert any("low-variance frame" in rec.message for rec in caplog.records)

    # Disabling --min-frame-std 0 allows processing even on uniform frames
    rc_disabled, calls_disabled = run_stream(["--min-frame-std", "0"])
    assert rc_disabled == 0
    assert len(calls_disabled) >= 1


def test_process_camera_stream_rejects_degenerate_flow_and_caps_small_diverse_flow(
    monkeypatch, caplog
):
    np = pytest.importorskip("numpy")
    import kinetic_entropy_daemon as ked

    def run_with_flow(flow_array, extra_args):
        stop_event = threading.Event()
        frames = [_make_textured_bgr_frame(np, seed=50), _make_textured_bgr_frame(np, seed=51)]
        pos = 0

        class FakeCapture:
            def isOpened(self):
                return True

            def set(self, _prop, _value):
                pass

            def read(self):
                nonlocal pos
                if pos < len(frames):
                    frame = frames[pos]
                    pos += 1
                    return True, frame
                stop_event.set()
                return False, None

            def release(self):
                pass

        fake_cv2 = _make_fake_cv2(
            lambda _dev, _backend: FakeCapture(),
            lambda _p, _c, _o: flow_array,
        )

        ioctl_calls = []
        fake_fcntl = types.ModuleType("fcntl")
        fake_fcntl.ioctl = lambda fd, req, arg: ioctl_calls.append((fd, req, arg))  # type: ignore[attr-defined]

        monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
        monkeypatch.setitem(sys.modules, "fcntl", fake_fcntl)
        monkeypatch.setattr(ked, "open_random_device", lambda _path: 58)
        monkeypatch.setattr(ked.os, "close", lambda _fd: None)

        args = ked.build_arg_parser().parse_args(
            ["--min-vectors", "2", "--entropy-bits", "64", "--reconnect-delay", "0", *extra_args]
        )
        rc = ked.process_camera_stream(args, stop_event)
        return rc, ioctl_calls

    # Constant degenerate optical flow must be rejected
    constant_flow = np.full((8, 8, 2), 3.0, dtype=np.float32)
    with caplog.at_level(logging.WARNING):
        rc_const, calls_const = run_with_flow(constant_flow, [])
    assert rc_const == 0
    assert calls_const == []
    assert any("low-entropy motion payload" in rec.message for rec in caplog.records)

    # Small genuine diverse flow (2x2 = 4 vectors = 32 bytes) must be accepted
    # with credited entropy conservatively capped below the requested 64 bits
    small_diverse_flow = _make_diverse_flow(np, seed=42, shape=(2, 2))
    rc_small, calls_small = run_with_flow(small_diverse_flow, [])
    assert rc_small == 0
    assert len(calls_small) == 1
    _fd, req, packet = calls_small[0]
    assert req == ked.RNDADDENTROPY
    credited_bits, buf_size = struct.unpack("ii", packet[:8])
    assert buf_size == 32
    assert 0 < credited_bits < 64


def test_systemd_service_unit_hardening_and_structure():
    import kinetic_entropy_daemon as ked

    unit_path = ROOT / "systemd" / "kinetic-entropy-daemon.service"
    assert unit_path.is_file(), "systemd/kinetic-entropy-daemon.service must exist"
    raw_text = unit_path.read_text(encoding="utf-8")

    # Verify clean INI/unit structure via configparser
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    parser.optionxform = str  # preserve systemd directive casing
    parser.read_string(raw_text)
    assert set(parser.sections()) == {"Unit", "Service", "Install"}

    # Preserve multi-value keys (e.g., multiple DeviceAllow= / SystemCallFilter= lines)
    multi: dict[str, dict[str, list[str]]] = {}
    current_section: str | None = None
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", ";")):
            continue
        if line.startswith("[") and line.endswith("]"):
            current_section = line[1:-1]
            multi.setdefault(current_section, {})
            continue
        assert current_section is not None
        assert "=" in line, f"malformed systemd directive line: {line}"
        key, value = line.split("=", 1)
        multi[current_section].setdefault(key.strip(), []).append(value.strip())

    unit = multi["Unit"]
    wants_tokens = [tok for val in unit.get("Wants", []) for tok in val.split()]
    after_tokens = [tok for val in unit.get("After", []) for tok in val.split()]
    assert "modprobe@videodev.service" in wants_tokens
    assert "modprobe@videodev.service" in after_tokens
    assert "local-fs.target" in after_tokens
    assert "systemd-udevd.service" in after_tokens

    service = multi["Service"]
    assert service["Type"] == ["simple"]
    assert service["Restart"] == ["on-failure"]
    assert service["RestartSec"] == ["5"]
    assert "User" not in service  # must use DynamicUser, never User=root
    assert service["DynamicUser"] == ["yes"]
    assert service["SupplementaryGroups"] == ["video"]
    assert service["CapabilityBoundingSet"] == ["CAP_SYS_ADMIN"]
    assert service["AmbientCapabilities"] == ["CAP_SYS_ADMIN"]
    assert service["NoNewPrivileges"] == ["yes"]
    assert service["ProtectSystem"] == ["strict"]
    assert service["ProtectHome"] == ["yes"]
    assert service["PrivateTmp"] == ["yes"]
    assert service["PrivateNetwork"] == ["yes"]
    assert service["ProtectKernelModules"] == ["yes"]
    assert service["ProtectKernelTunables"] == ["yes"]
    assert service["ProtectControlGroups"] == ["yes"]
    assert service["RestrictAddressFamilies"] in (["AF_UNIX"], ["none"])
    assert service["PrivateDevices"] == ["no"]
    assert service["DevicePolicy"] == ["closed"]
    assert service["MemoryDenyWriteExecute"] == ["no"]

    device_allows = service.get("DeviceAllow", [])
    assert "char-video4linux rw" in device_allows
    assert "/dev/random rw" in device_allows
    assert not any(entry.startswith("/dev/video") for entry in device_allows)

    exec_start = service["ExecStart"][0]
    tokens = shlex.split(exec_start)
    assert "--daemonize" not in tokens
    assert "--daemon" not in tokens
    script_idx = next(i for i, tok in enumerate(tokens) if tok.endswith("kinetic_entropy_daemon.py"))
    cli_args = ked.build_arg_parser().parse_args(tokens[script_idx + 1 :])
    ked.validate_args(cli_args)

    assert multi["Install"]["WantedBy"] == ["multi-user.target"]
