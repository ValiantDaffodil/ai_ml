"""MNIST MLP with separate training, validation, and test sets."""

import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt


# 1. Download MNIST
transform = transforms.ToTensor()
train_dataset = datasets.MNIST(
    root="./data", train=True, download=True, transform=transform
)
test_dataset = datasets.MNIST(
    root="./data", train=False, download=True, transform=transform
)

# 2. Normalize images and one-hot encode labels (same as ex2_1)
X_train = train_dataset.data.float() / 255.0
X_test = test_dataset.data.float() / 255.0
y_train = F.one_hot(train_dataset.targets, num_classes=10).float()
y_test = F.one_hot(test_dataset.targets, num_classes=10).float()

# 3. Split only the original training set: 48,000 train / 12,000 validation.
# A fixed seed makes the split reproducible. The test set stays separate.
full_train_data = TensorDataset(X_train, y_train)
val_size = int(len(full_train_data) * 0.2)
train_size = len(full_train_data) - val_size
train_data, val_data = random_split(
    full_train_data,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42),
)
test_data = TensorDataset(X_test, y_test)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
val_loader = DataLoader(val_data, batch_size=64, shuffle=False)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

print(f"Train: {len(train_data)}, Validation: {len(val_data)}, Test: {len(test_data)}")
images, labels = next(iter(train_loader))
print(images.shape)  # (64, 28, 28)
print(labels.shape)  # (64, 10)

# 4. Construct the MLP (same architecture as ex2_1)
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 512),
    nn.Tanh(),
    nn.Linear(512, 10),
    nn.Softmax(dim=1),
)


def cross_entropy(outputs, targets):
    """Cross-entropy between probabilities and one-hot labels."""
    return -torch.sum(
        targets * torch.log(outputs.clamp_min(1e-8)), dim=1
    ).mean()


def evaluate(loader):
    """Evaluate without updating model parameters; average loss per sample."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_images, batch_labels in loader:
            batch_outputs = model(batch_images)
            loss = cross_entropy(batch_outputs, batch_labels)
            batch_size = batch_labels.size(0)
            total_loss += loss.item() * batch_size
            predicted_labels = torch.argmax(batch_outputs, dim=1)
            actual_labels = torch.argmax(batch_labels, dim=1)
            correct += (predicted_labels == actual_labels).sum().item()
            total += batch_size

    return total_loss / total, 100 * correct / total


# 5. Training and validation: never use test_loader inside the epoch loop.
EPOCHS = 10
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for images, labels in train_loader:
        outputs = model(images)
        loss = cross_entropy(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)

    train_loss = total_loss / len(train_data)
    val_loss, val_accuracy = evaluate(val_loader)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.2f}%"
    )

# 6. Final test evaluation, after all training epochs have finished.
test_loss, test_accuracy = evaluate(test_loader)
print(f"Final Test Loss: {test_loss:.4f} | Test Accuracy: {test_accuracy:.2f}%")

# 7. Visualize predictions on test images after the final evaluation.
model.eval()
test_images, labels = next(iter(test_loader))
with torch.no_grad():
    outputs = model(test_images)
    predicted = torch.argmax(outputs, dim=1)
    ground_truth = torch.argmax(labels, dim=1)

plt.figure(figsize=(15, 5))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(test_images[i].squeeze(), cmap="gray")
    plt.title(
        f"Predicted: {predicted[i].item()}\n"
        f"Actual: {ground_truth[i].item()}",
        color="green" if predicted[i] == ground_truth[i] else "red",
    )
    plt.axis("off")

plt.tight_layout()
plt.show()
