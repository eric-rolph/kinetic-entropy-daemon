# Kinetic Entropy Daemon

Single-file Linux daemon that samples webcam motion, extracts dense optical-flow
vectors, hashes thresholded motion data with SHA-256, and injects the digest into
the Linux kernel random pool via `RNDADDENTROPY`.

This is an entropy conditioner and injector, not a proof that any specific
camera scene has a fixed amount of entropy. Run `--dry-run` first, tune the
thresholds for your environment, and keep the entropy claim conservative. The
default claims 64 bits for each 256-bit digest.

## Requirements

- Linux with `/dev/video0` or another V4L2 camera device
- Permission to issue `RNDADDENTROPY` against `/dev/random`, normally root or
  equivalent capability
- Python 3.10+
- OpenCV 5 Python bindings and NumPy

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

## Tune Without Injecting

```bash
python kinetic_entropy_daemon.py \
  --device /dev/video0 \
  --dry-run \
  --log-level DEBUG
```

Raise `--motion-threshold` if stationary sensor noise produces samples. Raise
`--min-vectors` if tiny movements should be ignored.

## Run

```bash
sudo .venv/bin/python kinetic_entropy_daemon.py \
  --device /dev/video0 \
  --random-device /dev/random \
  --algorithm auto \
  --motion-threshold 1.5 \
  --min-vectors 256 \
  --entropy-bits 64
```

## Systemd Example

Use systemd foreground mode rather than `--daemonize`:

```ini
[Unit]
Description=Kinetic Entropy Daemon
After=multi-user.target

[Service]
Type=simple
WorkingDirectory=/opt/kinetic-entropy-daemon
ExecStart=/opt/kinetic-entropy-daemon/.venv/bin/python /opt/kinetic-entropy-daemon/kinetic_entropy_daemon.py --device /dev/video0 --entropy-bits 64
Restart=always
RestartSec=5
User=root

[Install]
WantedBy=multi-user.target
```

## Notes

- DIS optical flow is used when `cv2.DISOpticalFlow_create` is present.
- Farneback dense optical flow is the fallback.
- The ioctl payload is packed as native `int entropy_count`, native
  `int buf_size`, followed immediately by the 32-byte SHA-256 digest.
- SHA-256 conditions and compresses input; it does not create entropy that is
  absent from the physical scene.
