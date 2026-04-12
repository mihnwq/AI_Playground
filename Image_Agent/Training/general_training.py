import os
from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

from Image_Agent.Agent.image_agent import ImageClassifierAgent


@dataclass
class TrainingConfig:
    """
    General configuration for one image-classification training run.
    """
    name: str
    dataset_root: str

    # Expected folder structure:
    # dataset_root/
    #   train/
    #     class_a/
    #     class_b/
    #   val/
    #     class_a/
    #     class_b/

    image_size: int = 28
    input_channels: int = 1          # 1 = grayscale, 3 = RGB
    batch_size: int = 64
    epochs: int = 5
    learning_rate: float = 1e-3
    num_workers: int = 0

    # Normalization values.
    # For grayscale, use one value like (0.5,)
    # For RGB, use three values like (0.5, 0.5, 0.5)
    mean: tuple = (0.5,)
    std: tuple = (0.5,)

    # Data augmentation
    use_augmentation: bool = True

    # Output model path
    model_output_path: Optional[str] = None


def build_transforms(config: TrainingConfig):
    """
    Build training and validation transforms from the config.
    """
    if config.input_channels == 1:
        base_pre = [
            v2.Grayscale(num_output_channels=1),
            v2.Resize((config.image_size, config.image_size)),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ]
    elif config.input_channels == 3:
        base_pre = [
            v2.Resize((config.image_size, config.image_size)),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ]
    else:
        raise ValueError("input_channels must be 1 or 3")

    train_ops = list(base_pre)

    if config.use_augmentation:
        # Light augmentation that works for many simple classification tasks.
        # You can customize this per preset if needed.
        train_ops.insert(1, v2.RandomHorizontalFlip(p=0.5))
        train_ops.insert(2, v2.RandomRotation(degrees=10))

    train_ops.append(v2.Normalize(mean=config.mean, std=config.std))

    val_ops = list(base_pre)
    val_ops.append(v2.Normalize(mean=config.mean, std=config.std))

    train_transform = v2.Compose(train_ops)
    val_transform = v2.Compose(val_ops)

    return train_transform, val_transform


def build_dataloaders(config: TrainingConfig):
    """
    Load train/val datasets from an ImageFolder structure.
    """
    train_dir = os.path.join(config.dataset_root, "train")
    val_dir = os.path.join(config.dataset_root, "val")

    if not os.path.isdir(train_dir):
        raise FileNotFoundError(f"Train folder not found: {train_dir}")

    if not os.path.isdir(val_dir):
        raise FileNotFoundError(f"Validation folder not found: {val_dir}")

    train_transform, val_transform = build_transforms(config)

    train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(root=val_dir, transform=val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )

    return train_dataset, val_dataset, train_loader, val_loader


def train_from_config(config: TrainingConfig) -> Dict:
    """
    Run one full training job from a TrainingConfig.

    Returns a result dictionary with:
        - history
        - model_path
        - class_names
        - final_val_loss
        - final_val_acc
    """
    os.makedirs("models", exist_ok=True)

    train_dataset, val_dataset, train_loader, val_loader = build_dataloaders(config)

    class_names = train_dataset.classes

    # Safety check: train and val class order should match.
    if class_names != val_dataset.classes:
        raise ValueError(
            f"Train classes {class_names} do not match val classes {val_dataset.classes}"
        )

    agent = ImageClassifierAgent(
        input_channels=config.input_channels,
        num_classes=len(class_names),
        image_size=config.image_size,
        class_names=class_names,
        learning_rate=config.learning_rate,
    )

    print("\n" + "=" * 70)
    print(f"Training task: {config.name}")
    print(f"Dataset root: {config.dataset_root}")
    print(f"Classes: {class_names}")
    print(f"Input channels: {config.input_channels}")
    print(f"Image size: {config.image_size}")
    print("=" * 70)

    history = agent.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=config.epochs,
    )

    final_val_loss, final_val_acc = agent.evaluate(val_loader)

    model_path = config.model_output_path or os.path.join("models", f"{config.name}.pt")
    agent.save(model_path)

    print("\nTraining finished.")
    print(f"Saved model to: {model_path}")
    print(f"Final val_loss={final_val_loss:.4f}")
    print(f"Final val_acc={final_val_acc:.4f}")

    return {
        "history": history,
        "model_path": model_path,
        "class_names": class_names,
        "final_val_loss": final_val_loss,
        "final_val_acc": final_val_acc,
    }


if __name__ == "__main__":
    # Example direct usage:
    # python general_training.py
    #
    # Before running, set dataset_root below to a real folder that contains:
    # dataset_root/train/<class folders>
    # dataset_root/val/<class folders>

    example_config = TrainingConfig(
        name="example_digits",
        dataset_root="datasets/digits",
        image_size=28,
        input_channels=1,
        batch_size=64,
        epochs=5,
        learning_rate=1e-3,
        mean=(0.5,),
        std=(0.5,),
        use_augmentation=True,
        model_output_path="models/example_digits.pt",
    )

    train_from_config(example_config)