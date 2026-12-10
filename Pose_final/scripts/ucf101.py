"""Read the local UCF101 recognition split and keep source groups together."""
from collections import defaultdict
from pathlib import Path
import random
import re
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("BodyWeightSquats", "JumpingJack", "PullUps", "PushUps")
VIDEOS = ROOT / "data" / "UCF-101"
RAW = ROOT / "data" / "raw_keypoints" / "ucf101"
SMOOTHED = ROOT / "data" / "processed_smoothed"
SPLITS = ROOT / "UCF101TrainTestSplits-RecognitionTask.zip"


def video_splits(fold=1):
    """Hold out 20% of the official training groups per class for validation."""
    if fold not in (1, 2, 3):
        raise ValueError("Expected UCF101 fold 1, 2 or 3")
    splits = {}
    missing = 0
    groups = defaultdict(set)
    with ZipFile(SPLITS) as archive:
        for partition in ("train", "test"):
            filename = f"ucfTrainTestlist/{partition}list{fold:02d}.txt"
            for line in archive.read(filename).decode("utf-8-sig").splitlines():
                path = Path(line.split()[0])
                label = path.parent.name
                if label not in CLASSES:
                    continue
                match = re.fullmatch(rf"v_{label}_g(\d+)_c\d+", path.stem)
                if not match or path in splits:
                    raise ValueError(f"Duplicate or invalid clip: {path}")
                if not (VIDEOS / path).is_file():
                    missing += 1
                    continue
                splits[path] = partition
                groups[label, partition].add(match[1])
    for label in CLASSES:
        train, test = groups[label, "train"], groups[label, "test"]
        if len(train) < 2 or not test or train & test:
            raise ValueError(f"Invalid official groups for {label}")
        val = random.Random(f"42-{label}").sample(sorted(train), max(1, round(.2 * len(train))))
        for path in splits:
            if path.parent.name == label and path.stem.split("_")[-2][1:] in val:
                splits[path] = "val"
    if missing:
        print(f"Using {len(splits)} local UCF101 clips; {missing} listed clips are absent.")
    return splits
