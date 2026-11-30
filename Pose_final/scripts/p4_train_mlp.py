"""Train an action MLP after validating dataset and preprocessing metadata."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from pose_data import FEATURE_COUNT, SEQ_LENGTH, validate_labels, validate_metadata

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"


BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001


class ActionMLP(nn.Module):
    def __init__(self, input_size=SEQ_LENGTH * FEATURE_COUNT, num_classes=2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


def load_training_data(data_dir: Path):
    """Validate arrays and preprocessing before allocating tensors or a model."""
    labels = json.loads((data_dir / "labels.json").read_text(encoding="utf-8"))
    validate_labels(labels)
    metadata_path = data_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    validate_metadata(metadata)
    splits = []
    for split in ("train", "val"):
        inputs = np.load(data_dir / f"x_{split}.npy", allow_pickle=False)
        targets = np.load(data_dir / f"y_{split}.npy", allow_pickle=False)
        if (inputs.ndim != 3 or inputs.shape[1:] != (SEQ_LENGTH, FEATURE_COUNT)
                or not len(inputs) or not np.issubdtype(inputs.dtype, np.number)
                or np.iscomplexobj(inputs) or not np.isfinite(inputs).all()):
            raise ValueError(f"{split}: expected nonempty finite (N, {SEQ_LENGTH}, {FEATURE_COUNT}) inputs")
        inputs = inputs.astype(np.float32, copy=False)
        if not np.isfinite(inputs).all():
            raise ValueError(f"{split}: inputs exceed float32 range")
        if (targets.shape != (len(inputs),) or not np.issubdtype(targets.dtype, np.integer)
                or not np.isin(targets, list(labels.values())).all()):
            raise ValueError(f"{split}: invalid labels")
        if set(targets.tolist()) != set(labels.values()):
            raise ValueError(f"{split}: every class needs valid sequences")
        splits.append((inputs, targets.astype(np.int64, copy=False)))
    return splits, labels, metadata


def save_checkpoint(path: Path, model, labels, metadata):
    """Preserve the previous checkpoint if writing the new one fails."""
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".pth", delete=False) as output:
            temporary = Path(output.name)
            torch.save({"state_dict": model.state_dict(), "labels": labels, "metadata": metadata}, output)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run_epoch(model, loader, criterion, device, optimizer=None):
    """Run a training or evaluation pass and return sample-weighted metrics."""
    model.train(optimizer is not None)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            if not torch.isfinite(loss).item():
                raise ValueError("Non-finite loss; check input scale and learning rate")
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(targets)
            correct += (logits.argmax(dim=1) == targets).sum().item()
            count += len(targets)
    if count == 0:
        raise ValueError("Cannot run an epoch with an empty dataset")
    return total_loss / count, correct / count


def main():
    if EPOCHS < 1 or BATCH_SIZE < 1 or not np.isfinite(LEARNING_RATE) or LEARNING_RATE <= 0:
        raise ValueError("Epochs, batch size and learning rate must be positive")
    torch.manual_seed(42)
    splits, labels, metadata = load_training_data(DATA_DIR)
    (x_train, y_train), (x_val, y_val) = splits

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    train_dataset = TensorDataset(
        torch.from_numpy(x_train), torch.from_numpy(y_train)
    )
    val_dataset = TensorDataset(
        torch.from_numpy(x_val), torch.from_numpy(y_val)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model = ActionMLP(num_classes=len(labels)).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0

    for epoch in range(EPOCHS):

        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc

            save_checkpoint(MODEL_DIR / "best_mlp.pth", model, labels, metadata)

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f}")


if __name__ == "__main__":
    main()
