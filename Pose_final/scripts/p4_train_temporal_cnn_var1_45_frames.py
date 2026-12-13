"""Compare longer windows on the same source split using window validation."""
import argparse
import json

from p3_create_dataset import build_dataset
from p4_train_temporal_cnn import ExpandedTemporalCNN
from pose_training import DATA_DIR, ROOT, train_classifier


def source_splits(directory):
    records = json.loads((directory / "clips.json").read_text(encoding="utf-8"))
    return {(r["source"], r["label"], r["split"]) for r in records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, choices=(45, 60), default=45)
    args = parser.parse_args()
    frames = args.frames
    directory = ROOT / "results" / f"cnn_{frames}_window"
    data_dir = directory / "dataset"
    metadata = json.loads((DATA_DIR / "metadata.json").read_text(encoding="utf-8"))
    build_dataset(fold=metadata["fold"], seq_length=frames, output_dir=data_dir)
    if source_splits(DATA_DIR) != source_splits(data_dir):
        raise ValueError("Source clips or splits differ from the 30-frame baseline")
    directory = ROOT / "results" / f"cnn_{frames}_window_3conv_small_head"
    model = ExpandedTemporalCNN
    train_classifier(model, f"temporal_cnn_expanded_3conv", data_dir=data_dir,
                     seq_length=frames, checkpoint_path=directory / "best.pth",
                     report_path=directory / "evaluation.json")
