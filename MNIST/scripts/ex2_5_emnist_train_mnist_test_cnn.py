"""Train/validate on EMNIST Digits and evaluate on the original MNIST test set."""
import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from time import perf_counter

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt


def correct_emnist_orientation(image):
    # EMNIST stores images with the height and width axes swapped.
    return image.transpose(1, 2).contiguous()


def main():
    torch.manual_seed(42)
    # ToTensor adds the channel dimension and scales pixels to [0, 1].
    train_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Lambda(correct_emnist_orientation),
        ]
    )
    train_dataset = datasets.EMNIST(
        root="./data", split="digits", train=True, download=True, transform=train_transform
    )
    # MNIST is already upright: do not apply the EMNIST orientation correction.
    test_dataset = datasets.MNIST(
        root="./data", train=False, download=True, transform=transforms.ToTensor()
    )

    # Keep the test set separate from validation-based early stopping.
    val_size = int(len(train_dataset) * 0.1)
    train_dataset, val_dataset = random_split(
        train_dataset,
        [len(train_dataset) - val_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Train/Validation: EMNIST Digits | Test: MNIST")
    print(f"Device: {device}")
    print(
        f"Train images: {len(train_dataset)}, "
        f"Val images: {len(val_dataset)}, Test images: {len(test_dataset)}"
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
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=5, gamma=0.5
    )
    epochs = 15
    patience = 3
    min_delta = 0.0001
    best_val_loss = float("inf")
    best_epoch = 0
    best_model_state = None
    epochs_without_improvement = 0
    train_losses = []
    val_losses = []
    val_accuracies = []
    epoch_times = []

    # Timing includes training, validation, and early-stopping bookkeeping.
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

        train_loss = total_loss / len(train_dataset)

        # Use only the validation split to decide when to stop.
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

        # Save independent CPU copies so later updates cannot change the best weights.
        if val_loss < best_val_loss:
            significant_improvement = best_val_loss - val_loss > min_delta
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_model_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
        else:
            significant_improvement = False

        if significant_improvement:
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
            f"Time: {epoch_time:.2f}s"
        )

        if epochs_without_improvement >= patience:
            print(f"Early stopping: no significant improvement for {patience} epochs.")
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
    print(f"Restored best model: Epoch {best_epoch}, Val Loss: {best_val_loss:.4f}")

    # Evaluate the restored model once on the held-out test set.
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
    fig.suptitle(f"EMNIST Digits -> MNIST | Total training time: {training_time:.2f}s")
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
    plt.show()


if __name__ == "__main__":
    main()

