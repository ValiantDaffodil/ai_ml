
from pathlib import Path

import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"


BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001


class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=2):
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


def main():
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # Load dataset
    x_train = np.load(DATA_DIR / "x_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    x_val = np.load(DATA_DIR / "x_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    train_dataset = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(x_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    # Create MLP model
    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    if len(labels) < 2 or sorted(labels.values()) != list(range(len(labels))):
        raise ValueError("Need at least two classes with contiguous label IDs")
    for x_tl, y_tl in ((x_train, y_train), (x_val, y_val)):
        if x_tl.ndim != 3 or x_tl.shape[1:] != (30, 99) or not len(x_tl) or not np.isfinite(x_tl).all():
            raise ValueError("Expected nonempty, finite (N, 30, 99) inputs")
        if y_tl.shape != (len(x_tl),) or not np.issubdtype(y_tl.dtype, np.integer) or not np.isin(y_tl, list(labels.values())).all():
            raise ValueError("Invalid labels")
        if set(y_tl.tolist()) != set(labels.values()):
            raise ValueError("Every class needs valid sequences in both splits")
    metadata_path = DATA_DIR / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model = ActionMLP(num_classes=len(labels)).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for x_tl, y_tl in train_loader:
            x_tl, y_tl = x_tl.to(device), y_tl.to(device)

            optimizer.zero_grad()

            logits = model(x_tl)
            loss = criterion(logits, y_tl)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y_tl)
            train_correct += (
                    logits.argmax(dim=1) == y_tl
            ).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for x_tl, y_tl in val_loader:
                x_tl, y_tl = x_tl.to(device), y_tl.to(device)

                logits = model(x_tl)
                loss = criterion(logits, y_tl)

                val_loss += loss.item() * len(y_tl)
                val_correct += (
                        logits.argmax(dim=1) == y_tl
                ).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc

            torch.save(
                {"state_dict": model.state_dict(), "labels": labels, "metadata": metadata},
                MODEL_DIR / "best_mlp.pth"
            )

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f}")


if __name__ == "__main__":
    main()

