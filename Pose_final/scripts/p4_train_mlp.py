"""Train the comparison MLP on pose windows."""
from torch import nn

from pose_data import FEATURE_COUNT, SEQ_LENGTH
from pose_training import train_classifier


class ActionMLP(nn.Module):
    def __init__(self, input_size=SEQ_LENGTH * FEATURE_COUNT, num_classes=4):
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
    train_classifier(ActionMLP, "mlp")


if __name__ == "__main__":
    main()
