import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from time import perf_counter
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import (
    ConcatDataset, DataLoader, WeightedRandomSampler, random_split,
)
from torchvision import datasets, transforms
import matplotlib.pyplot as plt


def correct_emnist_orientation(image):
    # EMNIST stores images with the height and width axes swapped.
    return image.transpose(1, 2).contiguous()


def show_handwriting_predictions(model, device):
    # The supplied sheet is split into three MNIST-style PNGs per digit.
    handwriting_dir = Path(__file__).resolve().parents[2] / "data" / "handwriting"
    handwriting_dataset = datasets.ImageFolder(
        root=str(handwriting_dir),
        transform=transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
        ]),
    )
    handwriting_loader = DataLoader(
        handwriting_dataset, batch_size=30, shuffle=False
    )
    model.eval()
    all_images, all_labels, all_predictions = [], [], []
    with torch.no_grad():
        for images, class_indices in handwriting_loader:
            # Folder names are the actual digits, independent of class indices.
            labels = torch.tensor([
                int(handwriting_dataset.classes[index])
                for index in class_indices.tolist()
            ])
            predicted = model(images.to(device)).argmax(dim=1).cpu()
            all_images.append(images)
            all_labels.append(labels)
            all_predictions.append(predicted)

    images = torch.cat(all_images)
    labels = torch.cat(all_labels)
    predicted = torch.cat(all_predictions)
    correct_count = (predicted == labels).sum().item()
    accuracy = 100 * correct_count / len(labels)
    print(
        f"Handwriting Accuracy: {accuracy:.2f}% "
        f"({correct_count}/{len(labels)})"
    )

    # Each column shows one actual digit; its three samples run down the rows.
    sample_counts: list[int] = [
        handwriting_dataset.targets.count(index)
        for index in range(len(handwriting_dataset.classes))
    ]
    rows = max(sample_counts)
    fig, axes = plt.subplots(
        rows, len(handwriting_dataset.classes),
        figsize=(20, 3 * rows), squeeze=False,
    )
    for axis in axes.flat:
        axis.axis("off")
    for column, digit in enumerate(handwriting_dataset.classes):
        indices = (labels == int(digit)).nonzero(as_tuple=True)[0].tolist()
        for row, index in enumerate(indices):
            axis = axes[row, column]
            axis.imshow(images[index].squeeze(0), cmap="gray", vmin=0, vmax=1)
            axis.set_title(
                f"Predicted: {predicted[index].item()}\n"
                f"Actual: {labels[index].item()}",
                color="blue" if predicted[index] == labels[index] else "red",
            )
    fig.suptitle(f"Handwriting | Accuracy: {accuracy:.2f}% ({correct_count}/{len(labels)})")
    fig.tight_layout()


def main():
    torch.manual_seed(42)
    mnist_transform = transforms.ToTensor()
    emnist_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Lambda(correct_emnist_orientation),
        ]
    )
    mnist_dataset = datasets.MNIST(
        root="./data", train=True, download=True, transform=mnist_transform
    )
    emnist_dataset = datasets.EMNIST(
        root="./data", split="digits", train=True, download=True,
        transform=emnist_transform,
    )
    test_dataset = datasets.MNIST(
        root="./data", train=False, download=True, transform=mnist_transform
    )

    # Reserve 6,000 of the 60,000 MNIST training images before mixing datasets.
    val_size = int(len(mnist_dataset) * 0.1)
    mnist_train_dataset, val_dataset = random_split(
        mnist_dataset,
        [len(mnist_dataset) - val_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )
    train_dataset = ConcatDataset([mnist_train_dataset, emnist_dataset])

    # Each dataset receives half the sampling probability, regardless of its size.
    # Sampling is with replacement: the ratio is approximate, and an epoch need
    # not visit every unique image. One epoch draws 294,000 images by default.
    sample_weights = torch.cat(
        [
            torch.full((len(mnist_train_dataset),), 1.0 / len(mnist_train_dataset),
                       dtype=torch.double),
            torch.full((len(emnist_dataset),), 1.0 / len(emnist_dataset),
                       dtype=torch.double),
        ]
    )
    train_sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_dataset),
        replacement=True,
        generator=torch.Generator().manual_seed(43),
    )
    train_loader = DataLoader(train_dataset, batch_size=64, sampler=train_sampler)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Train: MNIST + EMNIST Digits | Validation/Test: MNIST")
    print(f"Device: {device}")
    print(
        f"Available train images: MNIST={len(mnist_train_dataset)}, "
        f"EMNIST Digits={len(emnist_dataset)} | "
        f"MNIST validation={len(val_dataset)}, MNIST test={len(test_dataset)}"
    )
    print(
        f"Samples per epoch: {len(train_sampler)} | "
        "Expected MNIST:EMNIST ratio = 1:1 (with replacement)"
    )

    # Shape: (N, 1, 28, 28) -> (N, 32, 14, 14)
    #        -> (N, 64, 7, 7) -> (N, 10)
    model = nn.Sequential(
        nn.Conv2d(1, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, 128),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(128, 10),
    ).to(device)

    # CrossEntropyLoss takes logits and integer labels; no Softmax is needed.
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0008)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=5, gamma=0.5
    )
    epochs = 15
    patience = 3
    min_delta = 0.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_model_state = None
    stopping_reference_loss = float("inf")
    epochs_without_improvement = 0
    print(f"Early stopping: patience={patience}, min_delta={min_delta}")
    train_losses = []
    val_losses = []
    val_accuracies = []
    epoch_times = []

    # Timing includes training, validation, early stopping, and weight restoration.
    if device.type == "cuda":
        torch.cuda.synchronize()
    training_start = perf_counter()

    for epoch in range(epochs):
        epoch_start = perf_counter()
        model.train()
        current_lr = optimizer.param_groups[0]["lr"]
        total_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)

        train_loss = total_loss / len(train_sampler)

        # Use only MNIST validation loss for early stopping and model selection.
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * labels.size(0)
                predicted = outputs.argmax(dim=1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)

        val_loss /= total
        val_accuracy = 100 * correct / total
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)

        # Keep the absolute best weights, even for improvements below min_delta.
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_model_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }

        # Compare against the last significant improvement. Small improvements
        # can accumulate until their total exceeds min_delta.
        if val_loss < stopping_reference_loss - min_delta:
            stopping_reference_loss = val_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        scheduler.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        epoch_time = perf_counter() - epoch_start
        epoch_times.append(epoch_time)
        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"LR: {current_lr:.6f} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.2f}% | "
            f"Time: {epoch_time:.2f}s | "
            f"Patience: {epochs_without_improvement}/{patience}"
        )

        if epochs_without_improvement >= patience:
            print(f"Early stopping: no improvement > {min_delta} for {patience} epochs.")
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    if device.type == "cuda":
        torch.cuda.synchronize()
    training_time = perf_counter() - training_start
    print(
        f"Training finished after {len(train_losses)} epochs. "
        f"Total training time: {training_time:.2f}s ({training_time / 60:.2f}min)"
    )

    print(f"Restored best model: Epoch {best_epoch}, Val Loss: {best_val_loss:.6f}")

    # Evaluate the restored best model once on the held-out MNIST test set.
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            test_loss += criterion(outputs, labels).item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    print(f"MNIST Test Loss: {test_loss / total:.4f} | Test Accuracy: {100 * correct / total:.2f}%")

    completed_epochs = range(1, len(train_losses) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].plot(completed_epochs, train_losses, label="Train Loss")
    axes[0].plot(completed_epochs, val_losses, label="Val Loss")
    axes[0].axvline(best_epoch, color="gray", linestyle="--", label="Best Epoch")
    axes[0].set_title("Training and Validation Loss")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[1].plot(completed_epochs, val_accuracies, label="Val Accuracy", color="green")
    axes[1].set_title("Validation Accuracy")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[2].bar(completed_epochs, epoch_times, color="steelblue")
    axes[2].set_title("Time per Epoch")
    axes[2].set_ylabel("Time (seconds)")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.set_xticks(list(completed_epochs))
        axis.grid(alpha=0.3)
    fig.suptitle(
        f"MNIST + EMNIST Digits -> MNIST | min_delta={min_delta} | "
        f"Total training time: {training_time:.2f}s"
    )
    fig.tight_layout()

    # Show the first ten test images with predictions.
    model.eval()
    test_images, labels = next(iter(test_loader))
    with torch.no_grad():
        predicted = model(test_images.to(device)).argmax(dim=1).cpu()

    plt.figure(figsize=(15, 5))
    for i in range(min(10, len(test_images))):
        plt.subplot(2, 5, i + 1)
        plt.imshow(test_images[i].squeeze(0), cmap="gray")
        plt.title(
            f"Predicted: {predicted[i].item()}\n"
            f"Actual: {labels[i].item()}",
            color="blue" if predicted[i].item() == labels[i].item() else "red",
        )
        plt.axis("off")

    plt.tight_layout()
    show_handwriting_predictions(model, device)
    plt.show()


if __name__ == "__main__":
    main()

