"""Step 3a: split footstep recordings into single step sounds.

    python preprocessing/split_footsteps.py --input assets/audio/raw_footsteps --output assets/audio/footsteps

Every recording becomes a folder of step sounds, named by their peak amplitude so that sorting the file names orders
them from soft to loud.
"""

import argparse
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
MIN_PEAK_HEIGHT = 0.025
MIN_PEAK_DISTANCE = 10000  # samples


def split_steps(signal):
    """Return one segment around every amplitude peak, except the first one."""
    peaks = find_peaks(np.abs(signal), distance=MIN_PEAK_DISTANCE, height=MIN_PEAK_HEIGHT)[0]
    segments = []
    for i in range(1, len(peaks)):
        gap_before = peaks[i] - peaks[i - 1]
        gap_after = peaks[i + 1] - peaks[i] if i + 1 < len(peaks) else gap_before
        segments.append(signal[peaks[i] - gap_before // 5 : peaks[i] + gap_after // 2])
    return segments


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=ROOT / "assets/audio/raw_footsteps", help="footstep recordings")
    parser.add_argument("--output", type=Path, default=ROOT / "assets/audio/footsteps")
    args = parser.parse_args()

    files = sorted(args.input.glob("*.mp3"))
    if not files:
        raise FileNotFoundError(f"No .mp3 files in {args.input}")

    for path in files:
        signal, sample_rate = librosa.load(path)
        segments = split_steps(signal)
        if not segments:
            print(f"{path.name}: no steps found, skipped")
            continue
        folder = args.output / path.stem
        folder.mkdir(parents=True, exist_ok=True)
        for segment in segments:
            name = f"step_{int(np.abs(segment).max() * 100000):06d}.mp3"
            sf.write(str(folder / name), segment, sample_rate, format="mp3")
        print(f"{path.name}: {len(segments)} steps")


if __name__ == "__main__":
    main()
