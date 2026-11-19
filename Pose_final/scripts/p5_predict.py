
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import torch
import argparse

ROOT = Path(__file__).resolve().parent.parent

# 프로젝트 루트와 scripts 폴더 등록
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from pose_data import HEIGHT_CORRECTION, create_height_corrected_target, load_pose, create_sequences

# Import the same model used during training
from p4_train_mlp import ActionMLP

MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"

# Change this to the keypoint file you want to test
INPUT_PATH = ROOT / "data" / "test_keypoints" / "forehand" / "Fonseca_side_view_practice_session.npz"

SEQ_LENGTH = 30
STRIDE = 15


def export_unity_csv(motion, output_path, frame_ids=None, visibility=None):
    """
    motion: (t_mp, 33, 3)
    output: Unity-compatible CSV
    """
    rows = []

    t_mp, n_bones, _ = motion.shape

    for t in range(t_mp):
        for b in range(n_bones):
            x, y, z = motion[t, b]
            rows.append([t if frame_ids is None else frame_ids[t], b, x, y, z,
                         1.0 if visibility is None else visibility[t, b]])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame", "landmark",
            "x", "y", "z", "visibility"
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Unity CSV saved: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Predict action from pose NPZ")
    parser.add_argument("--input", type=Path, default=INPUT_PATH)
    parser.add_argument("--no-vis", action="store_true", help="Predict/export without starting viewer")
    args = parser.parse_args()
    input_path = args.input
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load class labels
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)

    id_to_label = {v: k for k, v in labels.items()}

    # Load trained model
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    if "state_dict" in checkpoint:
        if checkpoint["labels"] != labels:
            raise ValueError("Checkpoint labels differ from dataset; retrain or restore matching labels.json")
        metadata = checkpoint.get("metadata", {})
        state_dict = checkpoint["state_dict"]
    else:
        metadata, state_dict = {}, checkpoint
    model = ActionMLP(num_classes=len(labels)).to(device)
    model.load_state_dict(
        state_dict
    )
    model.eval()

    # Load and prepare input
    motion, frame_ids, visibility, fps = load_pose(input_path)
    if "fps" in metadata and not np.isclose(fps, metadata["fps"], atol=0.1):
        raise ValueError(f"Input FPS {fps} differs from training FPS {metadata['fps']}")
    model_motion = motion
    if metadata.get("height_correction") == HEIGHT_CORRECTION:
        model_motion = create_height_corrected_target(motion)
    sequences = create_sequences(model_motion, frame_ids)
    if len(sequences) == 0:
        raise ValueError("No continuous 30-frame pose sequence found")

    x_pre = torch.from_numpy(sequences).to(device)

    # Predict
    with torch.no_grad():
        logits = model(x_pre)
        probabilities = torch.softmax(logits, dim=1)

    # Average probabilities across all windows
    avg_probabilities = probabilities.mean(dim=0)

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
    output_path = (
        ROOT / "data" / "output" /
        f"{input_path.stem}_{predicted_label}.csv"
    )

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

