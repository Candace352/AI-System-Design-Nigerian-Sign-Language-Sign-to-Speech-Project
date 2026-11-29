"""Audit image split integrity for exact and near-duplicate leakage.

Example:
  python scripts/audit_split_integrity.py \
    --split train=/path/images/train --split val=/path/images/val \
    --split test=/path/images/test --out results/external_split_audit

The report identifies exact SHA-256 duplicates and likely near duplicates across
different splits. It does not prove signer-disjointness; signer metadata is
required for that claim.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_split(value: str) -> tuple[str, Path]:
    try:
        name, path = value.split("=", 1)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use NAME=/absolute/or/relative/path") from exc
    directory = Path(path).expanduser().resolve()
    if not directory.is_dir():
        raise argparse.ArgumentTypeError(f"Not a directory: {directory}")
    return name.strip(), directory


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dhash(path: Path) -> int | None:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    resized = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA)
    bits = resized[:, 1:] > resized[:, :-1]
    value = 0
    for bit in bits.ravel():
        value = (value << 1) | int(bit)
    return value


def inspect(record: tuple[str, Path]) -> dict:
    split, path = record
    return {"split": split, "path": str(path), "sha256": sha256(path), "dhash": dhash(path)}


def hamming(first: int, second: int) -> int:
    return (first ^ second).bit_count()


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", action="append", required=True, type=parse_split, help="NAME=IMAGE_DIRECTORY")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--near-distance", type=int, default=5, help="Maximum 64-bit dHash distance to flag")
    args = parser.parse_args()

    names = [name for name, _ in args.split]
    if len(names) != len(set(names)):
        raise ValueError("Split names must be unique")

    records = [
        (name, path)
        for name, directory in args.split
        for path in sorted(directory.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ]
    if not records:
        raise ValueError("No images found")

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        inspected = list(pool.map(inspect, records))

    exact_groups: dict[str, list[dict]] = defaultdict(list)
    for item in inspected:
        exact_groups[item["sha256"]].append(item)
    exact = [
        {"sha256": digest, "split_a": first["split"], "path_a": first["path"], "split_b": second["split"], "path_b": second["path"]}
        for digest, group in exact_groups.items()
        for index, first in enumerate(group)
        for second in group[index + 1 :]
        if first["split"] != second["split"]
    ]

    # Candidate generation avoids a quadratic all-pairs scan. Matching any of
    # four 16-bit dHash bands is necessary for a small-Hamming-distance match.
    buckets: dict[tuple[int, int], list[dict]] = defaultdict(list)
    near: list[dict] = []
    seen_pairs: set[tuple[str, str]] = set()
    for item in inspected:
        value = item["dhash"]
        if value is None:
            continue
        candidates = []
        for band in range(4):
            key = (band, (value >> (band * 16)) & 0xFFFF)
            candidates.extend(buckets[key])
        for candidate in candidates:
            if candidate["split"] == item["split"] or candidate["dhash"] is None:
                continue
            key = tuple(sorted((candidate["path"], item["path"])))
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            distance = hamming(candidate["dhash"], value)
            if distance <= args.near_distance:
                near.append({
                    "distance": distance,
                    "split_a": candidate["split"], "path_a": candidate["path"],
                    "split_b": item["split"], "path_b": item["path"],
                })
        for band in range(4):
            buckets[(band, (value >> (band * 16)) & 0xFFFF)].append(item)

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "exact_cross_split_duplicates.csv", exact, ["sha256", "split_a", "path_a", "split_b", "path_b"])
    write_csv(out / "near_cross_split_candidates.csv", near, ["distance", "split_a", "path_a", "split_b", "path_b"])
    counts = {name: sum(item["split"] == name for item in inspected) for name in names}
    report = {
        "image_counts": counts,
        "exact_cross_split_pairs": len(exact),
        "near_duplicate_candidates": len(near),
        "near_duplicate_dhash_distance": args.near_distance,
        "signer_disjointness_verified": False,
        "signer_note": "No signer metadata was supplied; this audit cannot establish signer independence.",
    }
    (out / "split_integrity_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
