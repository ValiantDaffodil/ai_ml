"""Dataset loading, optimization and clip evaluation for pose classifiers."""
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
EPOCHS = 50
LEARNING_RATE = 0.001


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


def predict_probabilities(
    model: torch.nn.Module,
    sequences: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> torch.Tensor:
    """Average each window equally, including the final partial batch."""
    if batch_size < 1 or len(sequences) == 0:
        raise ValueError("Prediction needs a positive batch size and nonempty sequences")
    model.eval()
    forward_logits = getattr(model, "forward_logits", model)
    probability_sum = None
    with torch.inference_mode():
        for start in range(0, len(sequences), batch_size):
            inputs = torch.from_numpy(sequences[start:start + batch_size].copy()).to(device)
            probabilities = forward_logits(inputs).softmax(dim=1)
            if not torch.isfinite(probabilities).all().item():
                raise ValueError("Model produced non-finite probabilities")
            batch_sum = probabilities.to(device="cpu", dtype=torch.float64).sum(dim=0)
            probability_sum = batch_sum if probability_sum is None else probability_sum + batch_sum
    return probability_sum / len(sequences)


def run_epoch(model, loader, criterion, device, optimizer=None):
    """Run a training or evaluation pass and return sample-weighted metrics."""
    forward_logits = getattr(model, "forward_logits", model)
    model.train(optimizer is not None)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = forward_logits(inputs)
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


def train_classifier(model_class, architecture):
    if EPOCHS < 1 or BATCH_SIZE < 1 or not np.isfinite(LEARNING_RATE) or LEARNING_RATE <= 0:
        raise ValueError("Epochs, batch size and learning rate must be positive")
    torch.manual_seed(42)
    splits, labels, metadata = load_training_data(DATA_DIR)
    metadata = {**metadata, "architecture": architecture}
    checkpoint_path = MODEL_DIR / f"best_{architecture}.pth"
    (x_train, y_train), (x_val, y_val) = splits

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_dataset = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    val_dataset = TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val))
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model = model_class(num_classes=len(labels)).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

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
            save_checkpoint(checkpoint_path, model, labels, metadata)

    # Select the checkpoint using validation, then evaluate the held-out clips.
    if "fold" in metadata:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])
        x_test = np.load(DATA_DIR / "x_test.npy", mmap_mode="r")
        y_test = np.load(DATA_DIR / "y_test.npy")
        records = json.loads((DATA_DIR / "clips.json").read_text(encoding="utf-8"))
        if y_test.shape != (len(x_test),):
            raise ValueError("Test inputs and labels must have matching lengths")
        offset = 0
        confusion = np.zeros((len(labels), len(labels)), dtype=int)
        for record in records:
            count = record["windows"]
            if record["split"] != "test":
                continue
            if type(count) is not int or count < 0:
                raise ValueError("Invalid test window count in clip manifest")
            if not count:
                continue
            truth = labels[record["label"]]
            stop = offset + count
            if stop > len(x_test) or not np.all(y_test[offset:stop] == truth):
                raise ValueError("Test windows disagree with clip manifest")
            probabilities = predict_probabilities(model, x_test[offset:stop], device)
            predicted = probabilities.argmax().item()
            confusion[truth, predicted] += 1
            offset = stop
        if offset != len(x_test) or not offset:
            raise ValueError("Incomplete test clip manifest")
        print("Test video confusion matrix (rows=true, columns=predicted):", sorted(labels, key=labels.get))
        print(confusion)
        print(f"Test video accuracy: {confusion.trace()}/{confusion.sum()} = {confusion.trace()/confusion.sum():.3f}")

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f}")
