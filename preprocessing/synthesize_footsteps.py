"""Step 3b: synthesize the footstep audio of every clip from its simulated foot contacts.

    python preprocessing/synthesize_footsteps.py --motion_dir assets/motions/Lafan1Locomotion_v1/train

Reads local_ee_contacts.npy and writes contact_info.npy and audio_files/audio_w_noise/%04d.mp3 to the same folder
(audio_files/audio_wo_noise with --no_noise).
"""

import argparse
from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
FEET = (2, 3)  # right and left foot in local_ee_contacts.npy
MIN_STEP_FORCE = 50.0  # N
NOISE_PEAK = 0.1
SAMPLE_RATE = 22050


@lru_cache(maxsize=None)
def load_sound(path):
    return librosa.load(path, sr=SAMPLE_RATE)[0]


def detect_steps(vertical_force):
    """Force of every step onset, zero elsewhere. A step starts when a foot in the air lands with enough force."""
    steps = np.zeros_like(vertical_force)
    for frame in range(1, len(vertical_force)):
        if vertical_force[frame - 1] == 0 and vertical_force[frame] > MIN_STEP_FORCE:
            steps[frame] = vertical_force[frame : frame + 3].max()
    return steps


def synthesize(steps, step_sounds, fps):
    """Place one step sound at every onset of a (T, 2) step array, with louder sounds for stronger steps."""
    audio = np.zeros(int(len(steps) / fps * SAMPLE_RATE))
    onsets = [(frame, steps[frame, foot]) for foot in range(steps.shape[1]) for frame in np.flatnonzero(steps[:, foot])]
    if not onsets:
        return audio
    ranks = np.argsort(np.argsort([force for _, force in onsets]))
    for (frame, _), rank in zip(onsets, ranks):
        start = int((frame - 1) / fps * SAMPLE_RATE)
        sound = load_sound(step_sounds[int(rank / len(ranks) * len(step_sounds))])[: len(audio) - start]
        audio[start : start + len(sound)] += sound
    return audio


def background_noise(path, length):
    noise = load_sound(path)
    noise = noise / np.abs(noise).max() * NOISE_PEAK
    if len(noise) < length:
        noise = np.tile(noise, int(np.ceil(length / len(noise))))
    start = len(noise) // 2 - length // 2
    return noise[start : start + length]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--motion_dir", type=Path, required=True, help="folder with local_ee_contacts.npy")
    parser.add_argument("--step_dir", type=Path, default=ROOT / "assets/audio/footsteps")
    parser.add_argument("--noise_dir", type=Path, default=ROOT / "assets/audio/raw_noise")
    parser.add_argument("--no_noise", action="store_true", help="do not add background noise")
    parser.add_argument("--fps", type=int, default=30, help="frame rate of the motions")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    np.random.seed(args.seed)

    recordings = [sorted(map(str, d.glob("*.mp3"))) for d in sorted(args.step_dir.glob("*")) if d.is_dir()]
    recordings = [r for r in recordings if r]
    noises = sorted(map(str, args.noise_dir.glob("*.mp3")))
    if not recordings:
        raise FileNotFoundError(f"No step sounds in {args.step_dir}, run split_footsteps.py first")
    if not noises and not args.no_noise:
        raise FileNotFoundError(f"No .mp3 files in {args.noise_dir}")

    contacts = np.load(args.motion_dir / "local_ee_contacts.npy")[:, :, FEET, -1]
    output = args.motion_dir / "audio_files" / ("audio_wo_noise" if args.no_noise else "audio_w_noise")
    if output.exists():
        raise FileExistsError(f"{output} already exists")
    output.mkdir(parents=True)

    contact_info = np.zeros_like(contacts)
    for clip in tqdm(range(len(contacts))):
        contact_info[clip] = np.stack([detect_steps(contacts[clip, :, foot]) for foot in range(len(FEET))], axis=-1)
        audio = synthesize(contact_info[clip], recordings[np.random.randint(len(recordings))], args.fps)
        if not args.no_noise:
            audio += background_noise(noises[np.random.randint(len(noises))], len(audio))
        sf.write(str(output / f"{clip:04d}.mp3"), audio, SAMPLE_RATE, format="mp3")
    np.save(args.motion_dir / "contact_info.npy", contact_info)


if __name__ == "__main__":
    main()
