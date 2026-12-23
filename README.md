# Kinetic Entropy Daemon

A single-file Linux daemon that turns movement seen by a webcam into input for
the kernel's random number pool.

It samples webcam motion, extracts dense optical-flow vectors (how far each part
of the picture moved between two frames), hashes the ones above a threshold with
SHA-256, and injects the digest into the Linux kernel random pool via
`RNDADDENTROPY`.

> [!IMPORTANT]
> This is an entropy conditioner and injector, not a proof that any specific
> camera scene has a fixed amount of entropy. SHA-256 conditions and compresses
> input; it does not create entropy that is absent from the physical scene.
>
> Run `--dry-run` first, tune the thresholds for your environment, and keep the
> entropy claim conservative. The default claims 64 bits for each 256-bit
> digest.

## Requirements

- Linux with `/dev/video0` or another V4L2 camera device
- Permission to issue `RNDADDENTROPY` against `/dev/random`, normally root or
  equivalent capability (a dry run doesn't need it)
- Python 3.10+
- OpenCV 5 Python bindings and NumPy

```bash
git clone https://github.com/eric-rolph/kinetic-entropy-daemon.git
cd kinetic-entropy-daemon
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

## Tune without injecting

```bash
python kinetic_entropy_daemon.py \
  --device /dev/video0 \
  --dry-run \
  --log-level DEBUG
```

Move in front of the camera. Each accepted sample is logged as a `dry-run sample`
line with its vector count, digest and the `entropy_bits` it would claim.

- Raise `--motion-threshold` if stationary sensor noise produces samples.
- Raise `--min-vectors` if tiny movements should be ignored.

## Run

```bash
sudo .venv/bin/python kinetic_entropy_daemon.py \
  --device /dev/video0 \
  --random-device /dev/random \
  --algorithm auto \
  --motion-threshold 1.5 \
  --min-vectors 256 \
  --entropy-bits 64 \
  --min-frame-std 2.0 \
  --max-stalled-frames 30 \
  --min-motion-entropy 1.5
```

These are the default values. `python kinetic_entropy_daemon.py --help` lists
every option.

## Health guards

Before crediting entropy to `/dev/random`, every frame passes three built-in
health guards. A frame that fails is skipped with a throttled warning.

| Catches | What is checked | Option and default |
| --- | --- | --- |
| **A stalled or frozen camera** | Consecutive frames with identical BLAKE2b digests are skipped, so stale driver buffers never credit entropy. After this many in a row, the daemon closes and reopens the camera (`0` disables reconnect). | `--max-stalled-frames` `30` |
| **A covered, uniform or dark picture** | Grayscale frames whose pixel standard deviation falls below this value (such as a lens-capped, dark, or saturated whiteout frame) are skipped, so dark-current sensor noise never credits entropy (`0` disables the check). | `--min-frame-std` `2.0` |
| **Motion data with too little variety** | Degenerate payloads (all-zeros, constant vectors, repeated short patterns, linear ramps) are rejected. | `--min-motion-entropy` `1.5` |

The motion check is a conservative estimator combining byte Most Common Value
(MCV) min-entropy, first-order byte-difference min-entropy, and raw DEFLATE
compressibility. Credited `entropy_bits` is conservatively capped to the measured
motion diversity (never exceeding `--entropy-bits`).

## Hardened systemd service

A least-privilege unit file is provided at
[`systemd/kinetic-entropy-daemon.service`](systemd/kinetic-entropy-daemon.service).
It expects the project in `/opt/kinetic-entropy-daemon`, with its virtual
environment in `.venv` there.

Install, verify, and start the service:

```bash
sudo cp systemd/kinetic-entropy-daemon.service /etc/systemd/system/
sudo systemd-analyze verify /etc/systemd/system/kinetic-entropy-daemon.service
sudo systemctl daemon-reload
sudo systemctl enable --now kinetic-entropy-daemon.service
sudo systemctl status kinetic-entropy-daemon.service
journalctl -u kinetic-entropy-daemon.service -f
```

### Use another camera

Because `DeviceAllow=char-video4linux rw` already covers all V4L2 camera nodes,
switching to another camera node (e.g. `/dev/video2`) only requires overriding
`ExecStart` via `sudo systemctl edit kinetic-entropy-daemon.service` (include
the mandatory empty `ExecStart=` line first to clear the base unit's command):

```ini
[Service]
ExecStart=
ExecStart=/opt/kinetic-entropy-daemon/.venv/bin/python /opt/kinetic-entropy-daemon/kinetic_entropy_daemon.py --device /dev/video2 --random-device /dev/random --algorithm auto --motion-threshold 1.5 --min-vectors 256 --entropy-bits 64 --min-frame-std 2.0 --max-stalled-frames 30 --min-motion-entropy 1.5
```

If you prefer to pin device access to a single static `/dev/videoN` node instead
of `char-video4linux rw`, you can also clear and narrow `DeviceAllow` in the
same drop-in (`DeviceAllow=`, followed by `DeviceAllow=/dev/video2 rw` and
`DeviceAllow=/dev/random rw`), noting that pinning assumes the node exists at
startup and does not renumber across USB hotplugs.

### What the unit restricts

- It runs in foreground `Type=simple` mode (never pass `--daemonize`) as an
  ephemeral `DynamicUser=yes` in the `video` group with only `CAP_SYS_ADMIN`
  (required by the kernel for `RNDADDENTROPY`).
- It applies strict filesystem, network and kernel sandboxing.
- `PrivateDevices=no` combined with `DevicePolicy=closed` restricts device access
  to `DeviceAllow=char-video4linux rw` (all V4L2 camera nodes, supporting
  boot-time USB enumeration and hotplug reconnects) and
  `DeviceAllow=/dev/random rw`.
- `MemoryDenyWriteExecute=no` is set explicitly for OpenCV/NumPy/libffi
  compatibility (you may override it to `yes` via `systemctl edit` if your
  OpenCV/NumPy build supports it).

## Notes

- DIS optical flow is used when `cv2.DISOpticalFlow_create` is present.
- Farneback dense optical flow is the fallback.
- The ioctl payload is packed as native `int entropy_count`, native
  `int buf_size`, followed immediately by the 32-byte SHA-256 digest.

## License

MIT. See [LICENSE](LICENSE).
