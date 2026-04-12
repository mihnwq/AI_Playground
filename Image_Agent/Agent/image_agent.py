import os
from typing import List, Tuple, Optional

import torch
from torch import nn
from torch.utils.data import DataLoader


class SimpleCNN(nn.Module):
    """
    A small, reusable CNN for image classification.

    This is general enough for:
        - grayscale images (input_channels=1)
        - RGB images (input_channels=3)
        - any number of output classes

    For the digit example later:
        - input_channels = 1
        - num_classes = 10
        - image_size = 28
    """

    def __init__(self, input_channels: int = 1, num_classes: int = 10, image_size: int = 28):
        super().__init__()

        self.input_channels = input_channels
        self.num_classes = num_classes
        self.image_size = image_size

        # Feature extractor
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),  # (B, 32, H, W)
            nn.ReLU(),
            nn.MaxPool2d(2),                                           # (B, 32, H/2, W/2)

            nn.Conv2d(32, 64, kernel_size=3, padding=1),               # (B, 64, H/2, W/2)
            nn.ReLU(),
            nn.MaxPool2d(2),                                           # (B, 64, H/4, W/4)
        )

        # Figure out the flattened size automatically
        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, image_size, image_size)
            feature_out = self.features(dummy)
            flattened_size = feature_out.view(1, -1).shape[1]

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


class ImageClassifierAgent:
    """
    General image-classification agent.

    Responsibilities:
        - own the neural network model
        - train
        - evaluate
        - predict from a preprocessed tensor
        - save/load weights

    This class is general.
    The specific dataset and image preprocessing are decided outside it.
    """

    def __init__(
        self,
        model: Optional[nn.Module] = None,
        input_channels: int = 1,
        num_classes: int = 10,
        image_size: int = 28,
        class_names: Optional[List[str]] = None,
        learning_rate: float = 1e-3,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = model or SimpleCNN(
            input_channels=input_channels,
            num_classes=num_classes,
            image_size=image_size,
        )
        self.model.to(self.device)

        self.num_classes = num_classes
        self.image_size = image_size
        self.class_names = class_names or [str(i) for i in range(num_classes)]

        self.loss_fn = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)

    def train_one_epoch(self, dataloader: DataLoader) -> Tuple[float, float]:
        """
        Train for one epoch.

        Returns:
            average_loss, accuracy
        """
        self.model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in dataloader:
            images = images.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()

            logits = self.model(images)
            loss = self.loss_fn(logits, labels)

            loss.backward()
            self.optimizer.step()

            running_loss += loss.item() * images.size(0)

            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        avg_loss = running_loss / total if total > 0 else 0.0
        accuracy = correct / total if total > 0 else 0.0
        return avg_loss, accuracy

    def evaluate(self, dataloader: DataLoader) -> Tuple[float, float]:
        """
        Evaluate on validation/test data.

        Returns:
            average_loss, accuracy
        """
        self.model.eval()

        running_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in dataloader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                logits = self.model(images)
                loss = self.loss_fn(logits, labels)

                running_loss += loss.item() * images.size(0)

                preds = torch.argmax(logits, dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        avg_loss = running_loss / total if total > 0 else 0.0
        accuracy = correct / total if total > 0 else 0.0
        return avg_loss, accuracy

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 5,
    ) -> List[dict]:
        """
        Full training loop.

        Returns a history list:
            [
                {
                    "epoch": 1,
                    "train_loss": ...,
                    "train_acc": ...,
                    "val_loss": ...,
                    "val_acc": ...
                },
                ...
            ]
        """
        history = []

        for epoch in range(1, epochs + 1):
            train_loss, train_acc = self.train_one_epoch(train_loader)

            record = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
            }

            if val_loader is not None:
                val_loss, val_acc = self.evaluate(val_loader)
                record["val_loss"] = val_loss
                record["val_acc"] = val_acc

                print(
                    f"Epoch {epoch}/{epochs} | "
                    f"train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
                    f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f}"
                )
            else:
                print(
                    f"Epoch {epoch}/{epochs} | "
                    f"train_loss={train_loss:.4f} | train_acc={train_acc:.4f}"
                )

            history.append(record)

        return history

    def predict_tensor(self, image_tensor: torch.Tensor) -> Tuple[int, str, List[float]]:
        """
        Predict one image tensor.

        Expected shape:
            (1, C, H, W)

        Returns:
            predicted_index, predicted_label, probabilities_as_list
        """
        self.model.eval()

        with torch.no_grad():
            image_tensor = image_tensor.to(self.device)
            logits = self.model(image_tensor)
            probs = torch.softmax(logits, dim=1)[0]
            pred_idx = int(torch.argmax(probs).item())

        return pred_idx, self.class_names[pred_idx], probs.cpu().tolist()

    def save(self, path: str):
        """
        Save model weights and metadata.
        """
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        payload = {
            "model_state_dict": self.model.state_dict(),
            "num_classes": self.num_classes,
            "image_size": self.image_size,
            "class_names": self.class_names,
        }
        torch.save(payload, path)

    def load(self, path: str):
        """
        Load model weights and metadata.
        """
        payload = torch.load(path, map_location=self.device)

        self.model.load_state_dict(payload["model_state_dict"])
        self.num_classes = payload["num_classes"]
        self.image_size = payload["image_size"]
        self.class_names = payload["class_names"]

        self.model.to(self.device)
        self.model.eval()