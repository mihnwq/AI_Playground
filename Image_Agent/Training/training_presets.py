from general_training import TrainingConfig, train_from_config


# -------------------------------------------------------------------
# PRESET TASKS
# -------------------------------------------------------------------
# You can edit the dataset_root values to match your own folders.

PRESETS = {
    "digits": TrainingConfig(
        name="digits_classifier",
        dataset_root="../datasets/digits",
        image_size=28,
        input_channels=1,
        batch_size=64,
        epochs=5,
        learning_rate=1e-3,
        mean=(0.5,),
        std=(0.5,),
        use_augmentation=True,
        model_output_path="models/digits_classifier.pt",
    ),

    "colors": TrainingConfig(
        name="colors_classifier",
        dataset_root="datasets/colors",
        image_size=64,
        input_channels=3,
        batch_size=32,
        epochs=8,
        learning_rate=1e-3,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        use_augmentation=True,
        model_output_path="models/colors_classifier.pt",
    ),

    "shapes": TrainingConfig(
        name="shapes_classifier",
        dataset_root="datasets/shapes",
        image_size=64,
        input_channels=3,
        batch_size=32,
        epochs=8,
        learning_rate=1e-3,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        use_augmentation=True,
        model_output_path="models/shapes_classifier.pt",
    ),

    "letters": TrainingConfig(
        name="letters_classifier",
        dataset_root="datasets/letters",
        image_size=32,
        input_channels=1,
        batch_size=64,
        epochs=6,
        learning_rate=1e-3,
        mean=(0.5,),
        std=(0.5,),
        use_augmentation=True,
        model_output_path="models/letters_classifier.pt",
    ),

    "fruits": TrainingConfig(
        name="fruits_classifier",
        dataset_root="datasets/fruits",
        image_size=96,
        input_channels=3,
        batch_size=32,
        epochs=10,
        learning_rate=1e-3,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        use_augmentation=True,
        model_output_path="models/fruits_classifier.pt",
    ),
}


def train_one(preset_name: str):
    if preset_name not in PRESETS:
        raise ValueError(
            f"Unknown preset '{preset_name}'. Available presets: {list(PRESETS.keys())}"
        )

    config = PRESETS[preset_name]
    return train_from_config(config)


def train_many(preset_names):
    results = {}

    for name in preset_names:
        print("\n" + "#" * 80)
        print(f"Starting preset: {name}")
        print("#" * 80)
        results[name] = train_one(name)

    return results


if __name__ == "__main__":
    import sys

    # Usage:
    # python training_presets.py digits
    # python training_presets.py digits colors shapes
    # python training_presets.py all

    # if len(sys.argv) < 2:
    #     print("Usage:")
    #     print("  python training_presets.py digits")
    #     print("  python training_presets.py digits colors")
    #     print("  python training_presets.py all")
    #     raise SystemExit(1)

    if len(sys.argv) < 2:
        args = ["digits"]
    else:
        args = sys.argv[1:]

   # args = sys.argv[1:]

    if len(args) == 1 and args[0].lower() == "all":
        selected = list(PRESETS.keys())
    else:
        selected = args

    results = train_many(selected)

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    for name, result in results.items():
        print(
            f"{name}: "
            f"val_loss={result['final_val_loss']:.4f}, "
            f"val_acc={result['final_val_acc']:.4f}, "
            f"model={result['model_path']}"
        )