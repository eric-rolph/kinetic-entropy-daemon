import struct
import sys
import threading
import types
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
    frames = [np.zeros((2, 2, 3), dtype=np.uint8), np.ones((2, 2, 3), dtype=np.uint8)]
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
                if read_idx == len(frames):
                    # Allow this frame to finish processing, then stop on next loop check
                    pass
                return True, frame
            stop_event.set()
            return False, None

        def release(self):
            nonlocal released
            released = True

    class FakeDIS:
        def calc(self, _prev, _curr, _out):
            return np.full((2, 2, 2), 3.0, dtype=np.float32)

    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.CAP_V4L2 = 200  # type: ignore[attr-defined]
    fake_cv2.CAP_PROP_FRAME_WIDTH = 3  # type: ignore[attr-defined]
    fake_cv2.CAP_PROP_FRAME_HEIGHT = 4  # type: ignore[attr-defined]
    fake_cv2.CAP_PROP_FPS = 5  # type: ignore[attr-defined]
    fake_cv2.COLOR_BGR2GRAY = 6  # type: ignore[attr-defined]
    fake_cv2.DISOPTICAL_FLOW_PRESET_FAST = 1  # type: ignore[attr-defined]
    fake_cv2.VideoCapture = lambda _dev, _backend: FakeCapture()  # type: ignore[attr-defined]
    fake_cv2.cvtColor = lambda frame, _code: frame[..., 0]  # type: ignore[attr-defined]
    fake_cv2.DISOpticalFlow_create = lambda _preset: FakeDIS()  # type: ignore[attr-defined]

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
    calls = 0

    class FakeCapture:
        def isOpened(self):
            return True

        def set(self, _prop, _value):
            pass

        def read(self):
            nonlocal calls
            calls += 1
            if calls <= 2:
                return True, np.ones((2, 2, 3), dtype=np.uint8)
            stop_event.set()
            return False, None

        def release(self):
            pass

    class FakeDIS:
        def calc(self, _prev, _curr, _out):
            return np.full((2, 2, 2), 5.0, dtype=np.float32)

    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.CAP_V4L2 = 200  # type: ignore[attr-defined]
    fake_cv2.CAP_PROP_FRAME_WIDTH = 3  # type: ignore[attr-defined]
    fake_cv2.CAP_PROP_FRAME_HEIGHT = 4  # type: ignore[attr-defined]
    fake_cv2.CAP_PROP_FPS = 5  # type: ignore[attr-defined]
    fake_cv2.COLOR_BGR2GRAY = 6  # type: ignore[attr-defined]
    fake_cv2.DISOPTICAL_FLOW_PRESET_FAST = 1  # type: ignore[attr-defined]
    fake_cv2.VideoCapture = lambda _dev, _backend: FakeCapture()  # type: ignore[attr-defined]
    fake_cv2.cvtColor = lambda frame, _code: frame[..., 0]  # type: ignore[attr-defined]
    fake_cv2.DISOpticalFlow_create = lambda _preset: FakeDIS()  # type: ignore[attr-defined]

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
