"""Prepare aligned face crops, log-mel features and actor-disjoint splits."""

import argparse
import csv
import subprocess
from itertools import combinations
from pathlib import Path

import cv2
import librosa
import numpy as np
import resampy

SAMPLE_RATE = 16000
HALF_WINDOW = int(SAMPLE_RATE * 0.49)
RAVDESS_FOLDS = (
    {2, 5, 14, 15, 16},
    {3, 6, 7, 13, 18},
    {10, 11, 12, 19, 20},
    {8, 17, 21, 23, 24},
    {1, 4, 9, 22},
)
CREMA_EMOTIONS = {"ANG": 0, "DIS": 1, "FEA": 2, "HAP": 3, "NEU": 4, "SAD": 5}


def clips(root, dataset):
    if dataset == "ravdess":
        for video in sorted(root.rglob("01-01-*.mp4")):
            # Full audiovisual speech. The third field is emotion, the last is actor.
            fields = video.stem.split("-")
            actor = int(fields[-1])
            yield video, None, actor, int(fields[2]), actor % 2
    else:
        with (root / "VideoDemographics.csv").open(newline="", encoding="utf-8-sig") as f:
            gender = {
                int(row["ActorID"]): {"female": 0, "male": 1}[row["Sex"].strip().lower()]
                for row in csv.DictReader(f)
            }
        for wav in sorted((root / "AudioWAV").glob("*.wav")):
            video = root / "VideoFlash" / f"{wav.stem}.flv"
            fields = wav.stem.split("_")
            actor = int(fields[0])
            if video.is_file():
                yield video, wav, actor, CREMA_EMOTIONS[fields[2]], gender[actor]


def audio_windows(video, wav):
    if wav is None:
        rate = 44100
        pcm = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(video),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(rate),
                "-f",
                "s16le",
                "pipe:1",
            ]
        )
        signal = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
    else:
        signal, rate = librosa.load(wav, sr=None, mono=True, dtype=np.float64)
    peak = np.abs(signal).max(initial=0)
    if not peak:
        return {}
    signal = signal / peak

    # The original energy gate uses 1,000-sample peaks and the first second as noise.
    size = (len(signal) - 1) // 1000 * 1000
    envelope = np.abs(signal[:size]).reshape(-1, 1000).max(1).repeat(1000)
    if not len(envelope):
        return {}
    noise = envelope[:rate].mean()
    # Equivalent to 20 * ln(envelope / noise) >= 20 for positive values.
    active = np.flatnonzero((envelope > 0) & (envelope >= np.e * noise))
    if rate != SAMPLE_RATE:
        signal = resampy.resample(signal, rate, SAMPLE_RATE)
    windows = {}
    next_frame = 0
    for frame in active:
        if frame < next_frame:
            continue
        next_frame = frame + int(0.1 * rate)
        center = int(frame * SAMPLE_RATE / rate)
        if HALF_WINDOW <= center <= len(signal) - HALF_WINDOW:
            windows[center / SAMPLE_RATE] = signal[center - HALF_WINDOW : center + HALF_WINDOW]
    return windows


def spectrogram(window):
    mel = librosa.feature.melspectrogram(
        y=window, sr=SAMPLE_RATE, n_mels=64, n_fft=1200, hop_length=240
    )
    log_mel = librosa.power_to_db(mel)
    log_mel = (log_mel - log_mel.mean()) / max(log_mel.std(), 1e-8)
    first = log_mel[:, 2:] - log_mel[:, :-2]
    second = (log_mel[:, 2:] + log_mel[:, :-2] - 2 * log_mel[:, 1:-1]) / 2
    return np.stack([log_mel[:, 1:-1], first, second], axis=2).astype(np.float32)


def center(rect):
    x, y, w, h = rect
    return np.round([x + w / 2, y + h / 2]).astype(int)


def extract_faces(video, windows, detectors):
    """Track the nearest face across neighboring frames and yield aligned crops."""
    face_detector, eye_detector = detectors
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"Could not open {video}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    times = {round(t * fps): t for t in windows}
    wanted = {i + offset for i in times for offset in range(-10, 11, 2)}
    previous = np.array([160, 120])
    scale = 1.0
    try:
        for index in range(max(times) + 1):
            ok, frame = capture.read()
            if not ok:
                break
            if index not in wanted:
                continue
            frame = cv2.resize(frame, (320, 240))
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(gray, scaleFactor=1.01, minNeighbors=5)
            if not len(faces):
                continue
            face = min(faces, key=lambda rect: np.linalg.norm(center(rect) - previous))
            if np.linalg.norm(center(face) - previous) < 200:
                previous = center(face)
            x, y, w, h = face
            eyes = eye_detector.detectMultiScale(gray[y : y + h // 2, x : x + w], 1.01, 5)
            best = np.array([20, 20])
            for left, right in combinations(map(center, eyes), 2):
                delta = np.abs(np.round((left + right) / 2) - [55, 75])
                if np.all(delta < best) and abs(left[0] - right[0]) > 20:
                    best = delta
                    distance = round(np.linalg.norm(left - right))
                    if distance > 40:
                        scale = 55 / distance
            if index not in times:
                continue
            image = cv2.resize(frame, None, fx=scale, fy=scale)
            x, y = np.round(previous * scale).astype(int) - [55, 75]
            if x >= 0 and y >= 0 and x + 110 <= image.shape[1] and y + 150 <= image.shape[0]:
                yield times[index], image[y : y + 150, x : x + 110]
    finally:
        capture.release()


def write_splits(rows, output, dataset):
    if dataset == "ravdess":
        folds = RAVDESS_FOLDS
    else:
        actors = sorted({row[-1] for row in rows})
        n_eval = max(1, round(len(actors) * 0.2))
        folds = [set(actors[-n_eval:])]

    core = output / "Core"
    core.mkdir(parents=True, exist_ok=True)
    for fold, held_out in enumerate(folds):
        for split, prefix in (("training", "train"), ("evaluation", "eval")):
            path = core / f"{split}_data_{fold}.csv"
            with path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [f"{prefix}_{name}" for name in ("faces", "spectrograms", "emotion", "gender")]
                )
                for face, spec, emotion, gender, actor in rows:
                    if (actor in held_out) == (split == "evaluation"):
                        writer.writerow([face, spec, emotion, gender])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["ravdess", "cremad"], default="ravdess")
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    detectors = (
        cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml"),
        cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml"),
    )
    rows = []
    for video, wav, actor, emotion, gender in clips(args.raw, args.dataset):
        windows = audio_windows(video, wav)
        if not windows:
            continue
        faces = Path("InputFaces") / video.stem
        specs = Path("InputSpectrograms") / video.stem
        (args.output / faces).mkdir(parents=True, exist_ok=True)
        (args.output / specs).mkdir(parents=True, exist_ok=True)
        for t, crop in extract_faces(video, windows, detectors):
            face = faces / f"t_{t}.jpg"
            spec = specs / f"t_{t}.npy"
            if not cv2.imwrite(str(args.output / face), crop):
                raise OSError(f"Could not write {face}")
            np.save(args.output / spec, spectrogram(windows[t]))
            rows.append((Path("..") / face, Path("..") / spec, emotion, gender, actor))

    if not rows:
        parser.error("No matching face/audio pairs. Check --raw and the selected dataset.")
    write_splits(rows, args.output, args.dataset)
    print(f"Prepared {len(rows)} pairs in {args.output}")


if __name__ == "__main__":
    main()
