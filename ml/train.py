"""
Waste classification - CNN training script (TensorFlow / Keras)

Trains an image classifier on the Kaggle "Garbage Classification" dataset
(cardboard, glass, metal, paper, plastic, trash) and exports a model the
web backend can load.

Expected dataset layout (one sub-folder per class):

    data/garbage/
        cardboard/  img001.jpg ...
        glass/
        metal/
        paper/
        plastic/
        trash/

Usage:
    pip install tensorflow matplotlib scikit-learn
    python train.py --data_dir data/garbage                 # MobileNetV2 (recommended)
    python train.py --data_dir data/garbage --arch simple   # small CNN from scratch

Outputs (in --out_dir, default ./models):
    waste_model.keras        trained model (preprocessing + augmentation built in)
    labels.json              class names in the exact order the model outputs them
    training_curves.png      accuracy / loss plots for your report
    confusion_matrix.png     per-class performance on the held-out test split
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

IMG_SIZE = (224, 224)
SEED = 42
AUTOTUNE = tf.data.AUTOTUNE


# ---------------------------------------------------------------------------
# 1. Data loading
# ---------------------------------------------------------------------------
def load_datasets(data_dir: str, batch_size: int):
    """80% train, 10% validation, 10% test - split reproducibly with a fixed seed."""
    train_ds = keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="training",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        label_mode="int",
    )
    holdout_ds = keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=None,      # unbatched, so we can split image-by-image below
        shuffle=False,
        label_mode="int",
    )
    class_names = train_ds.class_names

    # Split the 20% hold-out into equal validation and test halves.
    # Shuffle ONCE with a fixed order (reshuffle_each_iteration=False), otherwise
    # images would swap between val and test every epoch and the test score is meaningless.
    n_holdout = len(holdout_ds.file_paths)
    holdout_ds = holdout_ds.shuffle(n_holdout, seed=SEED, reshuffle_each_iteration=False)
    val_ds = holdout_ds.take(n_holdout // 2).batch(batch_size)
    test_ds = holdout_ds.skip(n_holdout // 2).batch(batch_size)

    train_ds = train_ds.prefetch(AUTOTUNE)  # already reshuffled every epoch by the loader
    val_ds = val_ds.cache().prefetch(AUTOTUNE)
    test_ds = test_ds.cache().prefetch(AUTOTUNE)
    return train_ds, val_ds, test_ds, class_names


def compute_class_weights(data_dir: str, class_names):
    """The 'trash' class is much smaller than the others; weight it up so the
    model doesn't just ignore it."""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
    counts = np.array([
        sum(1 for f in (Path(data_dir) / c).iterdir() if f.suffix.lower() in exts)
        for c in class_names
    ])
    total = counts.sum()
    weights = {i: total / (len(class_names) * n) for i, n in enumerate(counts)}
    print("\nImages per class:")
    for name, n, w in zip(class_names, counts, weights.values()):
        print(f"  {name:<10} {n:>5}   weight={w:.2f}")
    return weights


# ---------------------------------------------------------------------------
# 2. Data augmentation (only active during training, automatically off at inference)
# ---------------------------------------------------------------------------
def build_augmentation():
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.15),
            layers.RandomTranslation(0.1, 0.1),
            layers.RandomContrast(0.2),
            layers.RandomBrightness(0.15),
        ],
        name="augmentation",
    )


# ---------------------------------------------------------------------------
# 3. Model architectures
# ---------------------------------------------------------------------------
def build_mobilenet(num_classes: int):
    """Transfer learning: ImageNet-pretrained MobileNetV2 + a small new head.
    Input: raw RGB pixels in [0, 255]. Preprocessing is inside the model,
    so the web backend only needs to resize the image to 224x224."""
    base = keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet"
    )
    base.trainable = False  # phase 1: train only the new head

    inputs = keras.Input(shape=IMG_SIZE + (3,), name="image")
    x = build_augmentation()(inputs)
    # Same as mobilenet_v2.preprocess_input ([0,255] -> [-1,1]), but as a real layer
    # so the saved .keras file reloads cleanly without custom-object issues.
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="preprocess")(x)
    x = base(x, training=False)  # keep BatchNorm layers in inference mode
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name="waste_mobilenetv2"), base


def build_simple_cnn(num_classes: int):
    """A small CNN trained from scratch - useful as a baseline to compare against
    transfer learning in your project report. Expect noticeably lower accuracy."""
    inputs = keras.Input(shape=IMG_SIZE + (3,), name="image")
    x = build_augmentation()(inputs)
    x = layers.Rescaling(1.0 / 255, name="preprocess")(x)
    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name="waste_simple_cnn"), None


# ---------------------------------------------------------------------------
# 4. Training helpers
# ---------------------------------------------------------------------------
def get_callbacks(checkpoint_path: str):
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=5, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7, verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            checkpoint_path, monitor="val_accuracy", save_best_only=True, verbose=1
        ),
    ]


def merge_histories(*histories):
    merged = {}
    for h in histories:
        if h is None:
            continue
        for k, v in h.history.items():
            merged.setdefault(k, []).extend(v)
    return merged


def plot_history(history: dict, out_path: str, fine_tune_start: int | None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric in zip(axes, ["accuracy", "loss"]):
        ax.plot(history[metric], label=f"train {metric}")
        ax.plot(history[f"val_{metric}"], label=f"val {metric}")
        if fine_tune_start:
            ax.axvline(fine_tune_start - 1, color="gray", linestyle="--", label="fine-tuning starts")
        ax.set_xlabel("epoch")
        ax.set_title(metric.capitalize())
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def evaluate_and_report(model, test_ds, class_names, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import classification_report, ConfusionMatrixDisplay

    loss, acc = model.evaluate(test_ds, verbose=0)
    print(f"\nTest accuracy: {acc:.4f}   Test loss: {loss:.4f}")

    y_true, y_pred = [], []
    for images, labels in test_ds:
        probs = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(probs, axis=1))

    # Pass labels explicitly so a class that happens to be absent from a small
    # test split doesn't crash the report.
    all_labels = list(range(len(class_names)))
    print("\n" + classification_report(y_true, y_pred, labels=all_labels,
                                       target_names=class_names, digits=3, zero_division=0))

    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=all_labels, display_labels=class_names,
        cmap="Greens", ax=ax, colorbar=False
    )
    ax.set_title(f"Test confusion matrix (acc = {acc:.3f})")
    plt.xticks(rotation=45)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train a waste classification CNN")
    parser.add_argument("--data_dir", required=True, help="Folder with one sub-folder per class")
    parser.add_argument("--out_dir", default="models")
    parser.add_argument("--arch", choices=["mobilenet", "simple"], default="mobilenet")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=15, help="Epochs for the head / simple CNN")
    parser.add_argument("--fine_tune_epochs", type=int, default=10, help="MobileNetV2 only")
    parser.add_argument("--fine_tune_layers", type=int, default=40,
                        help="How many top MobileNetV2 layers to unfreeze")
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = str(out_dir / "best_checkpoint.keras")

    train_ds, val_ds, test_ds, class_names = load_datasets(args.data_dir, args.batch_size)
    num_classes = len(class_names)
    print(f"\nClasses ({num_classes}): {class_names}")
    class_weight = compute_class_weights(args.data_dir, class_names)

    if args.arch == "mobilenet":
        model, base = build_mobilenet(num_classes)
        lr = 1e-3
    else:
        model, base = build_simple_cnn(num_classes)
        lr = 1e-3
        args.epochs = max(args.epochs, 40)  # from-scratch models need more epochs

    # --- Compile ---------------------------------------------------------------
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    model.summary()

    # --- Phase 1: train the classifier head (or the whole simple CNN) ---------
    print("\n=== Phase 1: training ===")
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weight,
        callbacks=get_callbacks(ckpt_path),
    )

    # --- Phase 2 (MobileNetV2 only): fine-tune the top layers of the base -----
    history2 = None
    fine_tune_start = None
    if base is not None and args.fine_tune_epochs > 0:
        print(f"\n=== Phase 2: fine-tuning top {args.fine_tune_layers} MobileNetV2 layers ===")
        base.trainable = True
        for layer in base.layers[:-args.fine_tune_layers]:
            layer.trainable = False
        for layer in base.layers:  # keep BatchNorm frozen - fine-tuning it hurts small datasets
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False

        # Must recompile after changing trainable flags; use a much lower learning rate.
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-5),
            loss=keras.losses.SparseCategoricalCrossentropy(),
            metrics=["accuracy"],
        )
        fine_tune_start = len(history1.history["loss"]) + 1
        history2 = model.fit(
            train_ds,
            validation_data=val_ds,
            initial_epoch=len(history1.history["loss"]),
            epochs=len(history1.history["loss"]) + args.fine_tune_epochs,
            class_weight=class_weight,
            callbacks=get_callbacks(ckpt_path),
        )

    # --- Reports -----------------------------------------------------------------
    plot_history(merge_histories(history1, history2), str(out_dir / "training_curves.png"),
                 fine_tune_start)
    evaluate_and_report(model, test_ds, class_names, out_dir)

    # -------------------------------------------------------------------------
    # 6. Save the trained model for the web application
    # -------------------------------------------------------------------------
    model_path = out_dir / "waste_model.keras"      # modern Keras format (recommended)
    model.save(model_path)

    # Optional legacy HDF5 copy, if your backend uses an older TensorFlow:
    # model.save(out_dir / "waste_model.h5")

    # Class order MUST match the model's output indices - the backend reads this file.
    with open(out_dir / "labels.json", "w") as f:
        json.dump(class_names, f, indent=2)

    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    print(f"\nSaved model  -> {model_path}")
    print(f"Saved labels -> {out_dir / 'labels.json'}")
    print("Copy both files into backend/models/ to use them in the web app.")

    # Quick sanity check: reload the saved file and predict on one test batch.
    reloaded = keras.models.load_model(model_path)
    images, labels = next(iter(test_ds))
    preds = np.argmax(reloaded.predict(images, verbose=0), axis=1)
    print(f"Reload check: {np.mean(preds == labels.numpy()):.2%} correct on one test batch")


if __name__ == "__main__":
    main()
