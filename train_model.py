import argparse
import json
import os
import random
import shutil
import sys
import zipfile
import zlib
from pathlib import Path, PurePosixPath

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import cv2
import numpy as np
import tensorflow as tf


ROOT = Path(__file__).resolve().parent
DEFAULT_ARCHIVE = ROOT / "archive.zip"
DATA_DIR = ROOT / "data" / "PlantVillage"
MODEL_DIR = ROOT / "models"
IMAGE_SIZE = (224, 224)
SEED = 42
SHUFFLE_BUFFER = 128
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def matches_archive_entry(path, member):
    if not path.is_file() or path.stat().st_size != member.file_size:
        return False
    checksum = 0
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            checksum = zlib.crc32(chunk, checksum)
    return checksum & 0xFFFFFFFF == member.CRC


def prepare_dataset(archive_path, destination):
    if not archive_path.is_file():
        raise FileNotFoundError(f"Dataset archive not found: {archive_path}")
    destination.mkdir(parents=True, exist_ok=True)
    written = 0
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            parts = PurePosixPath(member.filename).parts
            if (
                len(parts) != 4
                or parts[0].lower() != "plantvillage"
                or parts[1] != "PlantVillage"
                or member.is_dir()
                or Path(parts[3]).suffix.lower() not in SUPPORTED_EXTENSIONS
            ):
                continue
            class_dir = destination / parts[2]
            duplicate = class_dir / f"nested_{Path(parts[3]).name}"
            original = class_dir / Path(parts[3]).name
            if (
                matches_archive_entry(duplicate, member)
                and matches_archive_entry(original, member)
            ):
                duplicate.unlink()

        for member in archive.infolist():
            parts = PurePosixPath(member.filename).parts
            if (
                len(parts) != 3
                or parts[0] != "PlantVillage"
                or member.is_dir()
            ):
                continue
            class_name, image_name = parts[1], parts[2]
            if (
                not class_name
                or not class_name.replace("_", "").isalnum()
                or Path(image_name).suffix.lower() not in SUPPORTED_EXTENSIONS
            ):
                continue
            target_dir = destination / class_name
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / Path(image_name).name
            if target.exists():
                continue
            with archive.open(member) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
            written += 1
    image_count = sum(
        1
        for class_dir in destination.iterdir()
        if class_dir.is_dir()
        for image in class_dir.iterdir()
        if image.is_file() and image.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if image_count == 0:
        raise ValueError(
            f"No supported PlantVillage images were found in {archive_path}."
        )
    print(f"Prepared {image_count:,} images in {destination}")


def build_model(class_count):
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="leaf_image")
    x = tf.keras.layers.Rescaling(
        1.0 / 127.5,
        offset=-1,
        name="normalize",
    )(inputs)
    backbone = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(*IMAGE_SIZE, 3),
    )
    backbone.trainable = False
    feature_maps = backbone(x, training=False)
    x = feature_maps
    x = tf.keras.layers.GlobalAveragePooling2D(name="feature_pool")(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(class_count, activation="softmax", name="predictions")(x)
    return tf.keras.Model(
        inputs,
        {"predictions": outputs, "feature_maps": feature_maps},
        name="verdant_mobilenetv2",
    )


def collect_examples(data_dir, images_per_class):
    class_dirs = sorted(path for path in data_dir.iterdir() if path.is_dir())
    class_names = []
    train_examples = []
    validation_examples = []
    for class_index, class_dir in enumerate(class_dirs):
        image_paths = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not image_paths:
            continue
        if images_per_class and len(image_paths) > images_per_class:
            image_paths = random.Random(SEED + class_index).sample(
                image_paths, images_per_class
            )
        random.Random(SEED + class_index).shuffle(image_paths)
        validation_count = max(1, int(len(image_paths) * 0.2))
        label_index = len(class_names)
        class_names.append(class_dir.name)
        validation_examples.extend(
            (path, label_index)
            for path in image_paths[:validation_count]
        )
        train_examples.extend(
            (path, label_index)
            for path in image_paths[validation_count:]
        )
    if len(class_names) < 2:
        raise ValueError(f"Expected images from at least two classes in {data_dir}.")
    return class_names, train_examples, validation_examples


def make_dataset(examples, batch_size, shuffle, augment=False):
    paths = [str(path) for path, _ in examples]
    labels = [label for _, label in examples]
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        dataset = dataset.shuffle(
            min(SHUFFLE_BUFFER, len(examples)),
            seed=SEED,
            reshuffle_each_iteration=True,
        )

    def decode_image(path, label):
        image = tf.io.decode_image(
            tf.io.read_file(path),
            channels=3,
            expand_animations=False,
        )
        image.set_shape((None, None, 3))
        image = tf.image.resize(image, IMAGE_SIZE)
        if augment:
            image = tf.image.random_flip_left_right(image)
            image = tf.image.random_flip_up_down(image)
            image = tf.image.rot90(
                image,
                tf.random.uniform((), minval=0, maxval=4, dtype=tf.int32),
            )
            zoom = tf.random.uniform((), minval=0.88, maxval=1.0)
            crop_size = tf.cast(
                tf.round(tf.cast(IMAGE_SIZE, tf.float32) * zoom),
                tf.int32,
            )
            image = tf.image.random_crop(
                image,
                tf.concat([crop_size, [3]], axis=0),
            )
            image = tf.image.resize(image, IMAGE_SIZE)
            image = tf.image.random_contrast(image, lower=0.85, upper=1.15)
            image = tf.image.random_brightness(image, max_delta=14.0)
            image = tf.clip_by_value(image, 0.0, 255.0)
        return image, label

    data_options = tf.data.Options()
    data_options.threading.private_threadpool_size = 2
    data_options.threading.max_intra_op_parallelism = 1
    return (
        dataset.map(decode_image, num_parallel_calls=2)
        .batch(batch_size)
        .with_options(data_options)
        .prefetch(1)
    )


def save_confusion_matrix(matrix, class_names, output_path):
    cell_size = 38
    left_margin = 280
    top_margin = 72
    grid_size = len(class_names) * cell_size
    canvas = np.full(
        (top_margin + grid_size + 52, left_margin + grid_size + 24, 3),
        255,
        dtype=np.uint8,
    )
    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        row_totals,
        out=np.zeros_like(matrix, dtype=np.float32),
        where=row_totals != 0,
    )
    heatmap = cv2.applyColorMap(
        np.uint8(np.clip(normalized * 255, 0, 255)),
        cv2.COLORMAP_VIRIDIS,
    )
    heatmap = cv2.resize(
        heatmap, (grid_size, grid_size), interpolation=cv2.INTER_NEAREST
    )
    canvas[top_margin : top_margin + grid_size, left_margin : left_margin + grid_size] = heatmap
    cv2.putText(
        canvas,
        "Validation confusion matrix (row-normalized)",
        (left_margin, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (35, 55, 45),
        1,
        cv2.LINE_AA,
    )
    for index, name in enumerate(class_names):
        y = top_margin + index * cell_size + cell_size // 2 + 4
        x = left_margin + index * cell_size + 8
        cv2.putText(
            canvas,
            name[:30],
            (8, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (45, 55, 50),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            str(index + 1),
            (x, top_margin + grid_size + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            (45, 55, 50),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        canvas,
        "Columns: predicted class index (see class_names.json)",
        (left_margin, top_margin + grid_size + 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (80, 90, 85),
        1,
        cv2.LINE_AA,
    )
    if not cv2.imwrite(str(output_path), canvas):
        raise OSError(f"Could not write confusion matrix image: {output_path}")


def evaluate(model, features, true_labels, class_names, output_dir):
    probabilities = model.predict(features, verbose=0)
    predicted_labels = np.argmax(probabilities, axis=1)
    class_count = len(class_names)
    matrix = np.zeros((class_count, class_count), dtype=np.int64)
    np.add.at(matrix, (true_labels, predicted_labels), 1)

    report = {}
    for index, name in enumerate(class_names):
        true_positive = int(matrix[index, index])
        precision_denominator = int(matrix[:, index].sum())
        recall_denominator = int(matrix[index, :].sum())
        precision = (
            true_positive / precision_denominator if precision_denominator else 0.0
        )
        recall = true_positive / recall_denominator if recall_denominator else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        report[name] = {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "support": recall_denominator,
        }

    accuracy = float(np.mean(true_labels == predicted_labels))
    results = {
        "accuracy": accuracy,
        "macro_precision": float(np.mean([item["precision"] for item in report.values()])),
        "macro_recall": float(np.mean([item["recall"] for item in report.values()])),
        "macro_f1_score": float(np.mean([item["f1_score"] for item in report.values()])),
        "per_class": report,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "evaluation.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    np.savetxt(output_dir / "confusion_matrix.csv", matrix, delimiter=",", fmt="%d")
    save_confusion_matrix(
        matrix, class_names, output_dir / "confusion_matrix.png"
    )
    print(
        "Validation metrics — "
        f"accuracy: {accuracy:.3f}, macro precision: {results['macro_precision']:.3f}, "
        f"macro recall: {results['macro_recall']:.3f}, "
        f"macro F1: {results['macro_f1_score']:.3f}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate a MobileNetV2 plant disease classifier."
    )
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--images-per-class",
        type=int,
        default=150,
        help="Training/validation sample cap per class; use 0 for all images.",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.images_per_class < 0:
        parser.error("--epochs and --batch-size must be positive; image cap cannot be negative.")

    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.keras.utils.set_random_seed(SEED)
    prepare_dataset(args.archive, DATA_DIR)
    class_names, train_examples, validation_examples = collect_examples(
        DATA_DIR, args.images_per_class
    )
    print(
        f"Training with {len(train_examples):,} images and validating with "
        f"{len(validation_examples):,} images across {len(class_names)} classes."
    )

    model = build_model(len(class_names))
    feature_extractor = tf.keras.Model(
        inputs=model.inputs,
        outputs=model.get_layer("feature_pool").output,
        name="verdant_feature_extractor",
    )
    train_features = feature_extractor.predict(
        make_dataset(train_examples, args.batch_size, shuffle=False, augment=True),
        verbose=1,
    )
    validation_features = feature_extractor.predict(
        make_dataset(validation_examples, args.batch_size, shuffle=False),
        verbose=1,
    )
    train_labels = np.asarray([label for _, label in train_examples], dtype=np.int32)
    validation_labels = np.asarray(
        [label for _, label in validation_examples], dtype=np.int32
    )

    head_inputs = tf.keras.Input(shape=(train_features.shape[1],))
    head_outputs = tf.keras.layers.Dropout(0.25)(head_inputs)
    head_outputs = tf.keras.layers.Dense(
        len(class_names),
        activation="softmax",
        name="class_scores",
    )(head_outputs)
    classifier = tf.keras.Model(head_inputs, head_outputs, name="verdant_classifier")
    classifier.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        )
    ]
    classifier.fit(
        train_features,
        train_labels,
        validation_data=(validation_features, validation_labels),
        batch_size=args.batch_size,
        epochs=args.epochs,
        callbacks=callbacks,
        shuffle=True,
    )
    model.get_layer("predictions").set_weights(
        classifier.get_layer("class_scores").get_weights()
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_DIR / "plant_disease_model.keras")

    with (MODEL_DIR / "class_names.json").open("w", encoding="utf-8") as file:
        json.dump(class_names, file, indent=2)
    evaluate(
        classifier,
        validation_features,
        validation_labels,
        class_names,
        MODEL_DIR,
    )
    print(f"Model and evaluation artifacts saved to {MODEL_DIR}")


if __name__ == "__main__":
    main()
