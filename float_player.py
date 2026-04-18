#!/home/vagrant/projects/float_player/.venv/bin/python3
"""Play a continuous tone from a stream of floats on stdin."""
import argparse
import math
import sys
import threading

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 44100
BLOCK_SIZE = 128  # ~2.9ms per block — low latency, still efficient

_lock = threading.Lock()
_target_freq = 440.0
_prev_freq = 440.0
_phase = 0.0


def get_and_advance_freq(target):
    """Return (prev, target) and update _prev_freq for next call."""
    global _prev_freq
    prev = _prev_freq
    _prev_freq = target
    return prev, target


def audio_callback(outdata, frames, time_info, status):
    global _phase, _prev_freq
    with _lock:
        target = _target_freq
    prev, cur = get_and_advance_freq(target)

    # Interpolate frequency across the block to avoid clicks on sudden jumps.
    freqs = np.linspace(prev, cur, frames, endpoint=False)
    phase_increments = (2 * math.pi / SAMPLE_RATE) * freqs
    phases = _phase + np.cumsum(phase_increments)
    outdata[:, 0] = (0.5 * np.sin(phases)).astype(np.float32)
    # Keep phase bounded to avoid float drift over long runs.
    _phase = phases[-1] % (2 * math.pi)


def map_frequency(value, fmin, fmax, tmin, tmax, log_scale, clamp):
    if clamp:
        value = max(fmin, min(fmax, value))

    t = (value - fmin) / (fmax - fmin) if fmax != fmin else 0.5

    if log_scale:
        return tmin * (tmax / tmin) ** t
    else:
        return tmin + t * (tmax - tmin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fmin", type=float, required=True, help="Min expected input value")
    parser.add_argument("--fmax", type=float, required=True, help="Max expected input value")
    parser.add_argument("--tmin", type=float, default=220.0, help="Min tone frequency in Hz (default: 220)")
    parser.add_argument("--tmax", type=float, default=880.0, help="Max tone frequency in Hz (default: 880)")

    scale_group = parser.add_mutually_exclusive_group()
    scale_group.add_argument("--log", dest="log_scale", action="store_true", default=True,
                             help="Logarithmic frequency mapping (default)")
    scale_group.add_argument("--linear", dest="log_scale", action="store_false",
                             help="Linear frequency mapping")

    bounds_group = parser.add_mutually_exclusive_group()
    bounds_group.add_argument("--clamp", dest="clamp", action="store_true", default=False,
                              help="Clamp input to [fmin, fmax]")
    bounds_group.add_argument("--overflow", dest="clamp", action="store_false",
                              help="Allow extrapolation past bounds (default)")

    args = parser.parse_args()

    global _target_freq, _prev_freq
    initial = map_frequency(args.fmin, args.fmin, args.fmax, args.tmin, args.tmax,
                            args.log_scale, args.clamp)
    _target_freq = initial
    _prev_freq = initial

    with sd.OutputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=BLOCK_SIZE,
        callback=audio_callback,
    ):
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                value = float(line)
            except ValueError:
                print(f"warning: could not parse {line!r}", file=sys.stderr)
                continue
            freq = map_frequency(value, args.fmin, args.fmax, args.tmin, args.tmax,
                                 args.log_scale, args.clamp)
            with _lock:
                _target_freq = freq


if __name__ == "__main__":
    main()
