"""Build four-class motion windows using the official UCF101 recognition split."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from pose_data import HEIGHT_CORRECTION, SEQ_LENGTH, STRIDE, create_sequences, load_pose
from ucf101 import CLASSES, RAW, ROOT, SMOOTHED, video_splits

OUTPUT_DIR = ROOT / "data" / "dataset"
TARGET_FPS = 25.0


def build_dataset(fold=1, include_extra=False, *, seq_length=SEQ_LENGTH, output_dir=OUTPUT_DIR):
    labels = {label: index for index, label in enumerate(CLASSES)}
    inputs = {split: [] for split in ("train", "val", "test")}
    targets = {split: [] for split in inputs}
    manifest = []
    sigma = None
    jobs = [(SMOOTHED / "ucf101" / path.parent / f"{path.stem}_smoothed.npz",
             path.parent.name, split, path.as_posix())
            for path, split in video_splits(fold).items()]
    for label in (CLASSES if include_extra else ()):
        jobs.extend((path, label, "train", f"extra/{label}/{path.name}")
                    for path in sorted((SMOOTHED / label).glob("*_smoothed.npz")))

    for path, label, split, source in jobs:
        record = dict(source=source, label=label, split=split, windows=0)
        manifest.append(record)
        if not source.startswith("extra/"):
            raw = RAW / Path(source).with_suffix(".npz")
            marker = raw.with_suffix(".no_pose")
            if marker.is_file() and (not raw.exists() or marker.stat().st_mtime_ns >= raw.stat().st_mtime_ns):
                record["status"] = "no_pose"
                continue
        if not path.exists():
            raise FileNotFoundError(f"Missing smoothed pose: {path}. Run extraction and p2 first.")
        with np.load(path, allow_pickle=False) as archive:
            clip_sigma = float(archive["smoothing_sigma_ms"])
        if not np.isfinite(clip_sigma) or clip_sigma <= 0:
            raise ValueError(f"Invalid smoothing strength: {path}")
        if sigma is None:
            sigma = clip_sigma
        if clip_sigma != sigma:
            raise ValueError(f"Inconsistent smoothing strength: {path}")

        motion, ids, _, fps = load_pose(path)
        windows = create_sequences(motion, ids, fps, TARGET_FPS, seq_length)
        record["windows"] = len(windows)
        record["status"] = "used" if len(windows) else "too_short_or_gapped"
        if len(windows):
            inputs[split].append(windows)
            targets[split].extend([labels[label]] * len(windows))

    for split in inputs:
        videos = Counter(r["label"] for r in manifest if r["split"] == split and r["windows"])
        if any(videos[label] < (5 if split == "train" else 1) for label in labels):
            raise ValueError(f"Insufficient usable videos in {split}: {videos}")
        print(split, dict(videos), "windows:", len(targets[split]))
    output_dir.mkdir(parents=True, exist_ok=True)
    for split in inputs:
        np.save(output_dir / f"x_{split}.npy", np.concatenate(inputs[split]))
        np.save(output_dir / f"y_{split}.npy", np.asarray(targets[split], dtype=np.int64))
    metadata = dict(fold=fold, fps=TARGET_FPS, seq_length=seq_length, stride=STRIDE,
                    height_correction=HEIGHT_CORRECTION, smoothing_sigma_ms=sigma)
    for name, value in (("labels", labels), ("metadata", metadata), ("clips", manifest)):
        (output_dir / f"{name}.json").write_text(json.dumps(value, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--include-extra", action="store_true", help="Add smoothed local/YouTube clips to training")
    args = parser.parse_args()
    build_dataset(args.fold, args.include_extra)
