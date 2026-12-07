"""Train a temporal 1D CNN on the 30-frame pose windows produced by p3."""
import argparse

from torch import nn

from p4_train_mlp import train_classifier
from pose_data import FEATURE_COUNT


class TemporalCNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(FEATURE_COUNT, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, dilation=2, padding=4),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(64, num_classes))

    def forward(self, x):
        # p3 stores (batch, frames, coordinates); Conv1d slides over the last axis.
        return self.classifier(self.features(x.transpose(1, 2)))


class ExpandedTemporalCNN(nn.Module):
    """Pool into three time intervals so the classifier can compare motion phases."""
    def __init__(self, num_classes=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(FEATURE_COUNT, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=5, dilation=2, padding=4, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(3),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3, 256), nn.ReLU(), nn.Dropout(0.35),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x.transpose(1, 2)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", action="store_true", help="Train the original two-layer CNN")
    if parser.parse_args().compact:
        train_classifier(TemporalCNN, "temporal_cnn")
    else:
        train_classifier(ExpandedTemporalCNN, "temporal_cnn_expanded")
