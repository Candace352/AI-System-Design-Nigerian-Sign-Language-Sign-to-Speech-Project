"""Build an exact-hash-clean, class-compatible external test set for YOLO.

The external NSL Alphanumeric dataset uses a 32-class label scheme while the
main NSL model uses 137 classes.  This program removes every external *test*
image whose exact SHA-256 hash occurs in external train or validation, then
remaps only the shared alphabet labels into the main model's 137-class IDs.

This removes exact image leakage only.  It does not establish signer
independence and it does not automatically remove perceptual near duplicates.

Example (Kaggle):
  python prepare_exact_clean_external_test.py \
    --train /kaggle/input/.../images/train \
    --val /kaggle/input/.../images/val \
    --test /kaggle/input/.../images/test \
    --test-labels /kaggle/input/.../labels/test \
    --source-data /kaggle/input/.../dataset.yaml \
    --reference-data /kaggle/input/.../dev_full/data.yaml \
    --out /kaggle/working/exact_clean_external_24
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

import yaml


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def image_files(directory: Path) -> list[Path]:
    return sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_names(path: Path) -> list[str]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    names = payload.get("names")
    if isinstance(names, dict):
        return [str(names[index]) for index in sorted(names, key=lambda value: int(value))]
    if isinstance(names, list):
        return [str(name) for name in names]
    raise ValueError(f"No valid 'names' list/dictionary in {path}")


def normalise(name: str) -> str:
    return name.strip().casefold()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create an exact-hash-clean external 24-class test set.")
    parser.add_argument("--train", type=Path, required=True, help="External images/train directory")
    parser.add_argument("--val", type=Path, required=True, help="External images/val directory")
    parser.add_argument("--test", type=Path, required=True, help="External images/test directory")
    parser.add_argument("--test-labels", type=Path, required=True, help="External labels/test directory")
    parser.add_argument("--source-data", type=Path, required=True, help="External dataset.yaml (32-class source labels)")
    parser.add_argument("--reference-data", type=Path, required=True, help="Original NSL data.yaml (137 target labels)")
    parser.add_argument("--out", type=Path, required=True, help="New clean YOLO dataset directory")
    parser.add_argument("--copy-images", action="store_true", help="Copy retained images instead of symlinking them")
    return parser.parse_args()


def check_directory(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f"{label} is not a directory: {path}")
    return path


def main() -> None:
    args = parse_args()
    train_dir = check_directory(args.train, "--train")
    val_dir = check_directory(args.val, "--val")
    test_dir = check_directory(args.test, "--test")
    labels_dir = check_directory(args.test_labels, "--test-labels")
    source_data = args.source_data.expanduser().resolve()
    reference_data = args.reference_data.expanduser().resolve()
    if not source_data.is_file() or not reference_data.is_file():
        raise ValueError("--source-data and --reference-data must be files")

    source_names = load_names(source_data)
    target_names = load_names(reference_data)
    target_lookup = {normalise(name): index for index, name in enumerate(target_names)}
    source_to_target = {
        source_id: target_lookup[normalise(source_name)]
        for source_id, source_name in enumerate(source_names)
        if normalise(source_name) in target_lookup
    }
    shared = {source_names[source_id]: target_names[target_id] for source_id, target_id in source_to_target.items()}
    if len(source_to_target) < 20:
        raise ValueError(
            f"Only {len(source_to_target)} source labels overlap target labels. "
            "Check that --source-data and --reference-data point to the correct YAML files."
        )

    comparison_hashes = {sha256(path) for path in image_files(train_dir)} | {sha256(path) for path in image_files(val_dir)}
    test_images = image_files(test_dir)
    out = args.out.expanduser().resolve()
    if out.exists():
        shutil.rmtree(out)
    out_images = out / "images" / "test"
    out_labels = out / "labels" / "test"
    out_images.mkdir(parents=True)
    out_labels.mkdir(parents=True)

    removed: list[dict[str, str]] = []
    retained = 0
    skipped_unshared = 0
    for image_path in test_images:
        digest = sha256(image_path)
        if digest in comparison_hashes:
            removed.append({"path": str(image_path), "sha256": digest, "reason": "exact hash also occurs in external train or val"})
            continue
        source_label = labels_dir / f"{image_path.stem}.txt"
        if not source_label.is_file():
            raise FileNotFoundError(f"Missing label for {image_path.name}: {source_label}")
        remapped_lines: list[str] = []
        for line in source_label.read_text(encoding="utf-8").splitlines():
            values = line.split()
            if len(values) != 5:
                raise ValueError(f"Unexpected YOLO label in {source_label}: {line!r}")
            # This public dataset serialises its YOLO class IDs as values such
            # as "0.0" rather than the usual "0". Accept either notation,
            # but reject a genuinely non-integral class identifier.
            source_id_float = float(values[0])
            if not source_id_float.is_integer():
                raise ValueError(f"Non-integral class ID in {source_label}: {line!r}")
            source_id = int(source_id_float)
            if source_id not in source_to_target:
                skipped_unshared += 1
                continue
            remapped_lines.append(" ".join([str(source_to_target[source_id]), *values[1:]]))
        if not remapped_lines:
            continue
        destination_image = out_images / image_path.name
        if args.copy_images:
            shutil.copy2(image_path, destination_image)
        else:
            os.symlink(image_path, destination_image)
        (out_labels / f"{image_path.stem}.txt").write_text("\n".join(remapped_lines) + "\n", encoding="utf-8")
        retained += 1

    data = {"path": str(out), "train": "images/test", "val": "images/test", "test": "images/test", "nc": len(target_names), "names": target_names}
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    with (out / "removed_exact_overlaps.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "sha256", "reason"])
        writer.writeheader()
        writer.writerows(removed)
    report = {
        "source_test_images": len(test_images),
        "removed_exact_cross_split_test_images": len(removed),
        "retained_shared_class_images": retained,
        "source_labels_without_target_equivalent": skipped_unshared,
        "shared_classes": shared,
        "warning": "This dataset excludes exact duplicates only. Near-duplicate and signer independence limitations remain unresolved.",
    }
    (out / "exact_clean_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nClean evaluation YAML: {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
