import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt


def main():
    # ToTensor adds the channel dimension and scales pixels to [0, 1].
    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root="./data", train=False, download=True, transform=transform
    )

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Train images: {len(train_dataset)}, Test images: {len(test_dataset)}")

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

    for epoch in range(epochs):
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

        # Evaluate on the test set, as in ex2_2_mnist.py.
        model.eval()
        test_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                test_loss += loss.item() * labels.size(0)
                predicted = outputs.argmax(dim=1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)

        test_loss /= total
        test_accuracy = 100 * correct / total
        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"LR: {current_lr:.6f} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Test Loss: {test_loss:.4f} | "
            f"Test Accuracy: {test_accuracy:.2f}%"
        )
        scheduler.step()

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
