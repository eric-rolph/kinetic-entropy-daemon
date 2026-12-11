#!/usr/bin/env python3
"""
Kinetic Entropy Daemon.

Collects environmental motion from a Linux V4L2 webcam, hashes thresholded
optical-flow vectors, and conservatively injects the digest into the kernel
random pool with the RNDADDENTROPY ioctl.

Run as root, or with equivalent permission to issue RNDADDENTROPY:

    sudo python3 kinetic_entropy_daemon.py --device /dev/video0

Use --dry-run first to tune the motion threshold without touching /dev/random.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import signal
import struct
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional


RNDADDENTROPY = 0x40085203
HASH_DOMAIN = b"kinetic-entropy-daemon/v1\0"
SHA256_BYTES = 32


class CameraError(RuntimeError):
    """Raised when the camera cannot produce frames."""


@dataclass(frozen=True)
class MotionSample:
    raw_bytes: bytes
    vector_count: int


def pack_rand_pool_info(payload: bytes, entropy_bits: int) -> bytes:
    """Pack Linux struct rand_pool_info for RNDADDENTROPY.

    Linux defines the ioctl payload as:

        struct rand_pool_info {
            int entropy_count;
            int buf_size;
            __u32 buf[0];
        };

    The first native C int is entropy_count, measured in bits. The second
    native C int is buf_size, measured in bytes. The flexible array member
    buf[0] is not a pointer; the raw bytes follow immediately in the same
    memory buffer passed to ioctl.

    Python's default struct format uses native byte order and native C int
    size, which is the correct ABI layout for the running Linux process:

        "ii"       -> entropy_count, buf_size
        + payload  -> the 32-byte SHA-256 digest

    The RNDADDENTROPY request code itself encodes an 8-byte fixed header size,
    but the kernel copies the variable-length data after reading buf_size.
    """

    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("payload must be bytes-like")
    payload = bytes(payload)
    if not payload:
        raise ValueError("payload must not be empty")
    if entropy_bits < 0:
        raise ValueError("entropy_bits must be non-negative")
    if entropy_bits > len(payload) * 8:
        raise ValueError("entropy_bits cannot exceed payload bit length")

    header = struct.pack("ii", int(entropy_bits), len(payload))
    return header + payload


def inject_entropy_fd(
    random_fd: int,
    payload: bytes,
    entropy_bits: int,
    ioctl_func: Optional[Callable[[int, int, bytes], object]] = None,
) -> object:
    """Inject entropy into an already-open /dev/random file descriptor."""

    packet = pack_rand_pool_info(payload, entropy_bits)
    if ioctl_func is None:
        import fcntl  # Linux-only; imported lazily so tests run elsewhere.

        ioctl_func = fcntl.ioctl
    return ioctl_func(random_fd, RNDADDENTROPY, packet)


def hash_motion_bytes(motion_bytes: bytes, frame_counter: int, monotonic_ns: int) -> bytes:
    """Compress thresholded motion-vector bytes into a 32-byte SHA-256 digest.

    The frame counter and monotonic timestamp are domain-separated metadata.
    They prevent identical motion matrices in different frames from producing
    identical injected payloads, but they are not counted as entropy.
    """

    if not motion_bytes:
        raise ValueError("motion_bytes must not be empty")

    counter = frame_counter & ((1 << 64) - 1)
    timestamp = monotonic_ns & ((1 << 64) - 1)
    length = len(motion_bytes) & ((1 << 64) - 1)

    digest = hashlib.sha256()
    digest.update(HASH_DOMAIN)
    digest.update(struct.pack("!QQQ", counter, timestamp, length))
    digest.update(motion_bytes)
    return digest.digest()


def extract_thresholded_flow_bytes(flow, min_magnitude: float) -> tuple[bytes, int]:
    """Return raw float32 optical-flow vectors whose magnitude crosses threshold."""

    if min_magnitude < 0:
        raise ValueError("min_magnitude must be non-negative")

    import numpy as np

    flow_array = np.asarray(flow, dtype=np.float32)
    if flow_array.ndim != 3 or flow_array.shape[2] != 2:
        raise ValueError("flow must have shape (height, width, 2)")

    magnitude = np.sqrt(
        flow_array[..., 0] * flow_array[..., 0]
        + flow_array[..., 1] * flow_array[..., 1]
    )
    mask = magnitude >= float(min_magnitude)
    if not bool(mask.any()):
        return b"", 0

    valid_vectors = np.ascontiguousarray(flow_array[mask], dtype=np.float32)
    return valid_vectors.tobytes(), int(valid_vectors.shape[0])


class OpticalFlowEngine:
    """Small wrapper around DIS or Farneback dense optical flow."""

    def __init__(self, cv2_module, algorithm: str) -> None:
        self._cv2 = cv2_module
        self.algorithm = algorithm
        self._dis = None

        if algorithm == "dis":
            preset = getattr(cv2_module, "DISOPTICAL_FLOW_PRESET_FAST", 1)
            self._dis = cv2_module.DISOpticalFlow_create(preset)

    def calc(self, previous_gray, current_gray):
        if self.algorithm == "dis":
            return self._dis.calc(previous_gray, current_gray, None)

        return self._cv2.calcOpticalFlowFarneback(
            previous_gray,
            current_gray,
            None,
            0.5,  # pyr_scale
            3,  # levels
            15,  # winsize
            2,  # iterations
            5,  # poly_n
            1.2,  # poly_sigma
            0,  # flags
        )


def create_optical_flow_engine(cv2_module, requested_algorithm: str) -> OpticalFlowEngine:
    """Create DIS optical flow when available, otherwise Farneback."""

    if requested_algorithm not in {"auto", "dis", "farneback"}:
        raise ValueError("algorithm must be auto, dis, or farneback")

    has_dis = hasattr(cv2_module, "DISOpticalFlow_create")
    if requested_algorithm == "dis" and not has_dis:
        raise RuntimeError("cv2.DISOpticalFlow_create is unavailable in this OpenCV build")

    if requested_algorithm in {"auto", "dis"} and has_dis:
        logging.info("using DIS dense optical flow")
        return OpticalFlowEngine(cv2_module, "dis")

    logging.info("using Farneback dense optical flow")
    return OpticalFlowEngine(cv2_module, "farneback")


def open_camera(cv2_module, device: str, width: int, height: int, fps: float):
    """Open the V4L2 camera and set a low processing resolution."""

    backend = getattr(cv2_module, "CAP_V4L2", 0)
    capture = cv2_module.VideoCapture(device, backend)
    if not capture.isOpened():
        capture.release()
        raise CameraError(f"unable to open camera {device}")

    capture.set(cv2_module.CAP_PROP_FRAME_WIDTH, float(width))
    capture.set(cv2_module.CAP_PROP_FRAME_HEIGHT, float(height))
    if fps > 0:
        capture.set(cv2_module.CAP_PROP_FPS, float(fps))

    return capture


def frame_to_gray(cv2_module, frame):
    """Convert a captured BGR frame to grayscale for lower optical-flow cost."""

    if frame is None:
        raise CameraError("empty camera frame")
    return cv2_module.cvtColor(frame, cv2_module.COLOR_BGR2GRAY)


def daemonize(log_file: Optional[str], pid_file: Optional[str]) -> None:
    """Detach with the standard POSIX double-fork daemon pattern."""

    if os.name != "posix":
        raise RuntimeError("--daemonize is only supported on POSIX systems")

    if os.fork() > 0:
        os._exit(0)
    os.setsid()
    if os.fork() > 0:
        os._exit(0)

    os.chdir("/")
    os.umask(0o027)

    with open("/dev/null", "rb", buffering=0) as stdin:
        os.dup2(stdin.fileno(), sys.stdin.fileno())

    output_path = log_file or "/dev/null"
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    output_fd = os.open(output_path, flags, 0o640)
    try:
        os.dup2(output_fd, sys.stdout.fileno())
        os.dup2(output_fd, sys.stderr.fileno())
    finally:
        os.close(output_fd)

    if pid_file:
        with open(pid_file, "w", encoding="ascii") as handle:
            handle.write(f"{os.getpid()}\n")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inject webcam optical-flow entropy into Linux /dev/random."
    )
    parser.add_argument("--device", default="/dev/video0", help="V4L2 camera device")
    parser.add_argument("--random-device", default="/dev/random", help="kernel random device")
    parser.add_argument("--width", type=int, default=640, help="capture width")
    parser.add_argument("--height", type=int, default=480, help="capture height")
    parser.add_argument("--fps", type=float, default=15.0, help="requested capture FPS")
    parser.add_argument(
        "--algorithm",
        choices=("auto", "dis", "farneback"),
        default="auto",
        help="dense optical-flow backend",
    )
    parser.add_argument(
        "--motion-threshold",
        type=float,
        default=1.5,
        help="minimum optical-flow vector magnitude to keep",
    )
    parser.add_argument(
        "--min-vectors",
        type=int,
        default=256,
        help="minimum thresholded vector count required before injection",
    )
    parser.add_argument(
        "--entropy-bits",
        type=int,
        default=64,
        help="conservative entropy claim for each 32-byte digest",
    )
    parser.add_argument(
        "--inject-interval",
        type=float,
        default=0.25,
        help="minimum seconds between entropy injections",
    )
    parser.add_argument(
        "--reconnect-delay",
        type=float,
        default=2.0,
        help="seconds to wait before reopening a failed camera",
    )
    parser.add_argument("--dry-run", action="store_true", help="log samples but do not ioctl")
    parser.add_argument("--daemonize", action="store_true", help="double-fork into background")
    parser.add_argument("--pid-file", help="write daemon PID to this path after daemonizing")
    parser.add_argument("--log-file", help="append logs to this path")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="logging verbosity",
    )
    return parser


def configure_logging(level_name: str, log_file: Optional[str]) -> None:
    handlers: list[logging.Handler] = []
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    else:
        handlers.append(logging.StreamHandler())

    logging.basicConfig(
        level=getattr(logging, level_name),
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=handlers,
    )


def install_signal_handlers(stop_event: threading.Event) -> None:
    def request_stop(signum, _frame) -> None:
        logging.info("received signal %s; shutting down", signum)
        stop_event.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)


def open_random_device(path: str) -> int:
    flags = os.O_WRONLY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    return os.open(path, flags)


def process_camera_stream(args: argparse.Namespace, stop_event: threading.Event) -> int:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV Python bindings are required: install opencv-python") from exc

    random_fd = -1
    if not args.dry_run:
        random_fd = open_random_device(args.random_device)
        logging.info("opened %s for RNDADDENTROPY injection", args.random_device)
    else:
        logging.info("dry run enabled; no entropy will be injected")

    flow_engine = create_optical_flow_engine(cv2, args.algorithm)
    frame_counter = 0
    last_injection: Optional[float] = None
    injections = 0

    try:
        while not stop_event.is_set():
            capture = None
            previous_gray = None

            try:
                capture = open_camera(cv2, args.device, args.width, args.height, args.fps)
                logging.info(
                    "capturing %sx%s grayscale frames from %s",
                    args.width,
                    args.height,
                    args.device,
                )

                while not stop_event.is_set():
                    ok, frame = capture.read()
                    if not ok:
                        raise CameraError("camera frame read failed")

                    current_gray = frame_to_gray(cv2, frame)
                    if previous_gray is None:
                        previous_gray = current_gray
                        continue

                    frame_counter += 1
                    flow = flow_engine.calc(previous_gray, current_gray)
                    previous_gray = current_gray

                    motion_bytes, vector_count = extract_thresholded_flow_bytes(
                        flow, args.motion_threshold
                    )
                    if vector_count < args.min_vectors:
                        logging.debug(
                            "motion below threshold: vectors=%s min=%s",
                            vector_count,
                            args.min_vectors,
                        )
                        continue

                    now = time.monotonic()
                    if last_injection is not None and now - last_injection < args.inject_interval:
                        continue

                    digest = hash_motion_bytes(
                        motion_bytes,
                        frame_counter=frame_counter,
                        monotonic_ns=time.monotonic_ns(),
                    )

                    if args.dry_run:
                        logging.info(
                            "dry-run sample: vectors=%s bytes=%s digest=%s entropy_bits=%s",
                            vector_count,
                            len(motion_bytes),
                            digest.hex(),
                            args.entropy_bits,
                        )
                    else:
                        inject_entropy_fd(random_fd, digest, args.entropy_bits)
                        injections += 1
                        logging.info(
                            "injected digest: vectors=%s bytes=%s entropy_bits=%s total=%s",
                            vector_count,
                            len(motion_bytes),
                            args.entropy_bits,
                            injections,
                        )

                    last_injection = now

            except CameraError as exc:
                logging.warning("%s; reconnecting in %.1fs", exc, args.reconnect_delay)
                stop_event.wait(args.reconnect_delay)
            finally:
                if capture is not None:
                    capture.release()

    finally:
        if random_fd >= 0:
            os.close(random_fd)

    logging.info("stopped after %s injections", injections)
    return 0


def validate_args(args: argparse.Namespace) -> None:
    if args.width <= 0 or args.height <= 0:
        raise ValueError("width and height must be positive")
    if args.fps < 0:
        raise ValueError("fps must be non-negative")
    if args.min_vectors < 1:
        raise ValueError("min-vectors must be at least 1")
    if args.motion_threshold < 0:
        raise ValueError("motion-threshold must be non-negative")
    if args.inject_interval < 0:
        raise ValueError("inject-interval must be non-negative")
    if args.reconnect_delay < 0:
        raise ValueError("reconnect-delay must be non-negative")
    if args.entropy_bits < 0 or args.entropy_bits > SHA256_BYTES * 8:
        raise ValueError("entropy-bits must be between 0 and 256")


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        validate_args(args)
        if args.daemonize:
            daemonize(args.log_file, args.pid_file)
        configure_logging(args.log_level, args.log_file if not args.daemonize else None)

        stop_event = threading.Event()
        install_signal_handlers(stop_event)
        return process_camera_stream(args, stop_event)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(message)s")
        logging.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
