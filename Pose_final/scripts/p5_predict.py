"""Predict actions in bounded batches using the training preprocessing contract."""

from pathlib import Path
import sys
import json

import numpy as np
import torch
import argparse

ROOT = Path(__file__).resolve().parent.parent

# Support both direct execution and python -m, including the optional viewer.
for import_dir in (ROOT, ROOT / "scripts"):
    if str(import_dir) not in sys.path:
        sys.path.insert(0, str(import_dir))
from pose_data import (
    HEIGHT_CORRECTION, SEQ_LENGTH, create_height_corrected_target,
    load_pose, create_sequences, validate_labels, validate_metadata,
)
from p2_post_processing import export_unity_csv
from p2_smooth_motion import smooth_motion

# Import the same model used during training
from p4_train_mlp import ActionMLP
from p4_train_temporal_cnn import ExpandedTemporalCNN, TemporalCNN

MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"

BATCH_SIZE = 256


def predict_probabilities(
    model: torch.nn.Module,
    sequences: np.ndarray,
    device: torch.device,
    batch_size: int = BATCH_SIZE,
) -> torch.Tensor:
    """Average each window equally, including the final partial batch."""
    if batch_size < 1 or len(sequences) == 0:
        raise ValueError("Prediction needs a positive batch size and nonempty sequences")
    model.eval()
    probability_sum = None
    with torch.inference_mode():
        for start in range(0, len(sequences), batch_size):
            inputs = torch.from_numpy(sequences[start:start + batch_size]).to(device)
            logits = model(inputs)
            if not torch.isfinite(logits).all().item():
                raise ValueError("Model produced non-finite prediction logits")
            batch_sum = torch.softmax(logits, dim=1).to(device="cpu", dtype=torch.float64).sum(dim=0)
            probability_sum = batch_sum if probability_sum is None else probability_sum + batch_sum
    if probability_sum is None:
        raise ValueError("No prediction batches were produced")
    return probability_sum / len(sequences)


def main():
    parser = argparse.ArgumentParser(description="Predict action from pose NPZ")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=MODEL_PATH, help="Model checkpoint from p4")
    parser.add_argument("--no-vis", action="store_true", help="Predict/export without starting viewer")
    args = parser.parse_args()
    input_path = args.input
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load class labels
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    validate_labels(labels)

    id_to_label = {v: k for k, v in labels.items()}

    # Load trained model
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if "state_dict" in checkpoint:
        if checkpoint["labels"] != labels:
            raise ValueError("Checkpoint labels differ from dataset; retrain or restore matching labels.json")
        metadata = checkpoint.get("metadata", {})
        state_dict = checkpoint["state_dict"]
    else:
        metadata, state_dict = {}, checkpoint
    validate_metadata(metadata)
    architecture = metadata.get("architecture", "mlp")
    models = {"mlp": ActionMLP, "temporal_cnn": TemporalCNN, "temporal_cnn_expanded": ExpandedTemporalCNN}
    if architecture not in models:
        raise ValueError(f"Unknown checkpoint architecture: {architecture}")
    model = models[architecture](num_classes=len(labels)).to(device)
    model.load_state_dict(
        state_dict
    )
    model.eval()

    # Load and prepare input
    motion, frame_ids, visibility, fps = load_pose(input_path)
    model_motion = motion
    sigma = metadata.get("smoothing_sigma_ms")
    with np.load(input_path, allow_pickle=False) as archive:
        applied_sigma = float(archive["smoothing_sigma_ms"]) if "smoothing_sigma_ms" in archive else None
    if sigma is not None:
        if applied_sigma is None:
            model_motion = smooth_motion(motion, frame_ids, fps, sigma)
        elif applied_sigma != sigma:
            raise ValueError("Input smoothing differs from checkpoint. Supply the raw keypoints.")
    if metadata.get("height_correction") == HEIGHT_CORRECTION:
        model_motion = create_height_corrected_target(model_motion)
    sequences = create_sequences(model_motion, frame_ids, fps, metadata.get("fps", fps))
    if len(sequences) == 0:
        raise ValueError(f"No continuous {SEQ_LENGTH}-frame pose sequence found")

    avg_probabilities = predict_probabilities(model, sequences, device)

    predicted_id = int(avg_probabilities.argmax().item())
    predicted_label = id_to_label[predicted_id]

    print(f"\nInput: {input_path.name}")
    print(f"Frames: {len(motion)}")
    print(f"Sequences: {len(sequences)}")

    print("\nPrediction probabilities:")
    for i, probability in enumerate(avg_probabilities):
        print(f"  {id_to_label[i]}: {probability.item():.4f}")

    print(f"\nPredicted action: {predicted_label}")

    # Export keypoints for Unity
    output_dir = ROOT / "data" / "output"
    output_path = output_dir / f"{input_path.stem}_{predicted_label}.csv"
    if output_path.resolve().parent != output_dir.resolve():
        raise ValueError("Predicted label must be a filename component")

    export_unity_csv(motion, output_path, frame_ids, visibility)

    if args.no_vis:
        return
    from utils.viser_test import PoseViser
    # Insert blanks for missed frames so playback retains the source timeline.
    timeline = np.full((int(frame_ids[-1]) + 1, 33, 3), np.nan, dtype=np.float32)
    timeline[frame_ids] = motion
    vis = PoseViser(fps=fps)

    vis.server.gui.add_text(
        "Predicted Action",
        initial_value=predicted_label,
        disabled=True
    )

    vis.server.gui.add_number(
        "Confidence",
        initial_value=float(avg_probabilities[predicted_id].item()),
        disabled=True
    )

    vis.play_sequence(timeline)


if __name__ == "__main__":
    main()
