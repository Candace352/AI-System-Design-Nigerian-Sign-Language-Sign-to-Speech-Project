"""Prepare the corrected C2 combined-training and exact-clean external test sets.

Unlike the earlier C1 notebook, this script reads the external dataset's YAML
label names. It therefore maps raw class ID 31 to Y (not X) and removes exact
hash overlap between external train, validation and test partitions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import yaml


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def files(directory: Path) -> list[Path]:
    return sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def names(path: Path) -> list[str]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))["names"]
    if isinstance(value, dict):
        return [str(value[index]) for index in sorted(value, key=lambda item: int(item))]
    return [str(item) for item in value]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", type=Path, required=True, help="Original dev_full directory")
    parser.add_argument("--external", type=Path, required=True, help="External split_dataset directory")
    parser.add_argument("--source-data", type=Path, required=True, help="External dataset.yaml")
    parser.add_argument("--reference-data", type=Path, required=True, help="Original 137-class data.yaml")
    parser.add_argument("--out", type=Path, required=True, help="Generated C2 data directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    original = args.original.resolve()
    external = args.external.resolve()
    source_names = names(args.source_data.resolve())
    target_names = names(args.reference_data.resolve())
    target_index = {label.casefold(): index for index, label in enumerate(target_names)}
    mapping = {source_id: target_index[label.casefold()] for source_id, label in enumerate(source_names) if label.casefold() in target_index}
    if len(mapping) != 23:
        raise ValueError(f"Expected 23 compatible alphabet labels, found {len(mapping)}: {mapping}")

    split_images = {split: files(external / "images" / split) for split in ("train", "val", "test")}
    hashes = {split: {path: digest(path) for path in paths} for split, paths in split_images.items()}
    train_hashes = set(hashes["train"].values())
    test_hashes = set(hashes["test"].values())

    # Keep train first; validation must not duplicate train or test; test must
    # not duplicate train or validation. This yields exact-hash-disjoint splits.
    allowed = {
        "train": {path for path, value in hashes["train"].items() if value not in test_hashes},
        "val": {path for path, value in hashes["val"].items() if value not in train_hashes and value not in test_hashes},
        "test": {path for path, value in hashes["test"].items() if value not in train_hashes and value not in set(hashes["val"].values())},
    }

    out = args.out.resolve()
    if out.exists():
        shutil.rmtree(out)
    c2 = out / "c2_combined"
    clean_test = out / "external_clean_test"
    for root, splits in ((c2, ("train", "val")), (clean_test, ("test",))):
        for split in splits:
            (root / "images" / split).mkdir(parents=True, exist_ok=True)
            (root / "labels" / split).mkdir(parents=True, exist_ok=True)

    def remap(split: str, root: Path, destination_split: str, prefix: str) -> int:
        count = 0
        labels = external / "labels" / split
        for image in sorted(allowed[split]):
            source_label = labels / f"{image.stem}.txt"
            if not source_label.is_file():
                continue
            output = []
            for line in source_label.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                source_id_float = float(parts[0])
                if not source_id_float.is_integer():
                    raise ValueError(f"Bad class ID in {source_label}: {line!r}")
                source_id = int(source_id_float)
                if source_id in mapping:
                    output.append(" ".join([str(mapping[source_id]), *parts[1:]]))
            if not output:
                continue
            destination_image = root / "images" / destination_split / f"{prefix}{image.name}"
            os.symlink(image, destination_image)
            (root / "labels" / destination_split / f"{prefix}{image.stem}.txt").write_text("\n".join(output) + "\n", encoding="utf-8")
            count += 1
        return count

    original_count = 0
    for image in files(original / "images" / "train"):
        label = original / "labels" / "train" / f"{image.stem}.txt"
        if not label.is_file():
            continue
        os.symlink(image, c2 / "images" / "train" / f"original_{image.name}")
        shutil.copy2(label, c2 / "labels" / "train" / f"original_{image.stem}.txt")
        original_count += 1

    ext_train = remap("train", c2, "train", "external_")
    ext_val = remap("val", c2, "val", "external_")
    ext_test = remap("test", clean_test, "test", "external_")
    for root, splits in ((c2, ("train", "val")), (clean_test, ("test",))):
        yaml_payload = {"path": str(root), "nc": len(target_names), "names": target_names}
        for split in splits:
            yaml_payload[split] = f"images/{split}"
        if root == clean_test:
            yaml_payload.update({"train": "images/test", "val": "images/test", "test": "images/test"})
        (root / "data.yaml").write_text(yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8")

    report = {
        "mapping_source": str(args.source_data.resolve()),
        "compatible_letters": [source_names[index] for index in mapping],
        "external_source_images": {split: len(paths) for split, paths in split_images.items()},
        "c2_original_train_images": original_count,
        "c2_external_train_images": ext_train,
        "c2_external_val_images": ext_val,
        "clean_external_test_images": ext_test,
        "removed_exact_duplicates": {split: len(split_images[split]) - len(allowed[split]) for split in allowed},
        "note": "Exact hash overlaps are removed. Near duplicates and signer independence remain unresolved.",
    }
    (out / "c2_dataset_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nTraining YAML: {c2 / 'data.yaml'}")
    print(f"Clean test YAML: {clean_test / 'data.yaml'}")


if __name__ == "__main__":
    main()
