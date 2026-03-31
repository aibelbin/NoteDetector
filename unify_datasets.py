#!/usr/bin/env python3
"""
Unify 5 Indian currency detection datasets into a single YOLO-format dataset.

Creates: dataset/unified/ with images/{train,val}, labels/{train,val}, data.yaml
Original datasets are NOT modified.
"""

import os
import shutil
import random
import yaml
from pathlib import Path
from collections import defaultdict

# ─── Configuration ───────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent / "dataset"
OUTPUT_DIR = BASE_DIR / "unified"
RANDOM_SEED = 42
VAL_RATIO = 0.15  # for datasets without a val split

# Unified class list (12 classes)
UNIFIED_CLASSES = [
    "coin_1",    # 0
    "coin_2",    # 1
    "coin_5",    # 2
    "coin_10",   # 3
    "coin_20",   # 4
    "note_10",   # 5
    "note_20",   # 6
    "note_50",   # 7
    "note_100",  # 8
    "note_200",  # 9
    "note_500",  # 10
    "note_2000", # 11
]

# ─── Per-dataset class remapping ─────────────────────────────────────────────
# Maps old_class_index -> new_unified_class_index

# DS1: Indian Coin Detection.v1i.yolov11
# Original: ['five', 'one', 'ten', 'twenty', 'two']
DS1_MAP = {
    0: 2,   # five   -> coin_5
    1: 0,   # one    -> coin_1
    2: 3,   # ten    -> coin_10
    3: 4,   # twenty -> coin_20
    4: 1,   # two    -> coin_2
}

# DS2: Indian Currency - Coin detection.v6i.yolov11
# Original: ['1', '10', '100', '2', '20', '200', '2000', '5', '50', '500']
DS2_MAP = {
    0: 0,   # 1    -> coin_1
    1: 3,   # 10   -> coin_10
    2: 8,   # 100  -> note_100
    3: 1,   # 2    -> coin_2
    4: 4,   # 20   -> coin_20
    5: 9,   # 200  -> note_200
    6: 11,  # 2000 -> note_2000
    7: 2,   # 5    -> coin_5
    8: 7,   # 50   -> note_50
    9: 10,  # 500  -> note_500
}

# DS3: coin_dataset
# Original: ['1 Rupee', '10 Rupee', '2 Rupee', '5 Rupee']
DS3_MAP = {
    0: 0,   # 1 Rupee  -> coin_1
    1: 3,   # 10 Rupee -> coin_10
    2: 1,   # 2 Rupee  -> coin_2
    3: 2,   # 5 Rupee  -> coin_5
}

# DS4: final_dataset
# Original: ['coin_1','coin_2','coin_5','coin_10','coin_20',
#            'note_10','note_20','note_50','note_100','note_200','note_500']
DS4_MAP = {
    0: 0,   # coin_1   -> coin_1
    1: 1,   # coin_2   -> coin_2
    2: 2,   # coin_5   -> coin_5
    3: 3,   # coin_10  -> coin_10
    4: 4,   # coin_20  -> coin_20
    5: 5,   # note_10  -> note_10
    6: 6,   # note_20  -> note_20
    7: 7,   # note_50  -> note_50
    8: 8,   # note_100 -> note_100
    9: 9,   # note_200 -> note_200
    10: 10, # note_500 -> note_500
}

# DS5: project-5-at-2026-03-03-15-11-972360cc
# Original: ['10 rupee currency','100 rupee currency','20 rupee currency',
#            '200 rupee currency','50 rupee currency','500 rupee currency']
DS5_MAP = {
    0: 5,   # 10 rupee currency  -> note_10
    1: 8,   # 100 rupee currency -> note_100
    2: 6,   # 20 rupee currency  -> note_20
    3: 9,   # 200 rupee currency -> note_200
    4: 7,   # 50 rupee currency  -> note_50
    5: 10,  # 500 rupee currency -> note_500
}


# ─── Helper functions ────────────────────────────────────────────────────────

def remap_label_file(src_path: Path, class_map: dict) -> list[str]:
    """Read a YOLO label file and remap class indices. Returns list of lines."""
    lines = src_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    remapped = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue  # skip malformed lines
        old_cls = int(parts[0])
        if old_cls not in class_map:
            print(f"  ⚠ Skipping unknown class {old_cls} in {src_path.name}")
            continue
        new_cls = class_map[old_cls]
        remapped.append(f"{new_cls} {' '.join(parts[1:])}")
    return remapped


def copy_pair(img_src: Path, lbl_src: Path, img_dst: Path, lbl_dst: Path,
              class_map: dict, prefix: str, stats: dict):
    """Copy one image + remap its label into the output directory."""
    new_img_name = f"{prefix}{img_src.name}"
    new_lbl_name = f"{prefix}{lbl_src.name}"

    # Remap label
    remapped_lines = remap_label_file(lbl_src, class_map)
    if not remapped_lines:
        stats["skipped_empty"] += 1
        return  # skip images with no valid annotations

    # Copy image
    shutil.copy2(img_src, img_dst / new_img_name)

    # Write remapped label
    (lbl_dst / new_lbl_name).write_text("\n".join(remapped_lines) + "\n")

    # Track stats
    stats["copied"] += 1
    for line in remapped_lines:
        cls_id = int(line.split()[0])
        stats["class_counts"][cls_id] += 1


def process_split(img_dir: Path, lbl_dir: Path, split: str,
                  class_map: dict, prefix: str, stats: dict):
    """Process a train/val/test split from a dataset."""
    if not img_dir.exists():
        return

    out_img = OUTPUT_DIR / "images" / split
    out_lbl = OUTPUT_DIR / "labels" / split

    image_files = sorted([f for f in img_dir.iterdir()
                          if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")])

    for img_file in image_files:
        lbl_file = lbl_dir / (img_file.stem + ".txt")
        if not lbl_file.exists():
            stats["missing_labels"] += 1
            continue
        copy_pair(img_file, lbl_file, out_img, out_lbl, class_map, prefix, stats)


def process_flat_with_split(img_dir: Path, lbl_dir: Path,
                            class_map: dict, prefix: str, stats: dict,
                            val_ratio: float = VAL_RATIO):
    """Process a flat dataset (no splits) by randomly splitting into train/val."""
    image_files = sorted([f for f in img_dir.iterdir()
                          if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")])

    random.shuffle(image_files)
    n_val = int(len(image_files) * val_ratio)
    val_files = set(f.name for f in image_files[:n_val])

    for img_file in image_files:
        split = "val" if img_file.name in val_files else "train"
        lbl_file = lbl_dir / (img_file.stem + ".txt")
        if not lbl_file.exists():
            stats["missing_labels"] += 1
            continue

        out_img = OUTPUT_DIR / "images" / split
        out_lbl = OUTPUT_DIR / "labels" / split
        copy_pair(img_file, lbl_file, out_img, out_lbl, class_map, prefix, stats)


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    random.seed(RANDOM_SEED)

    # Create output directories
    for split in ("train", "val"):
        (OUTPUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    total_stats = {
        "copied": 0,
        "skipped_empty": 0,
        "missing_labels": 0,
        "class_counts": defaultdict(int),
    }

    # ── DS1: Indian Coin Detection ──────────────────────────────────────────
    print("━" * 60)
    print("Processing DS1: Indian Coin Detection.v1i.yolov11")
    ds1 = BASE_DIR / "Indian Coin Detection.v1i.yolov11"
    ds1_stats = {"copied": 0, "skipped_empty": 0, "missing_labels": 0, "class_counts": defaultdict(int)}

    process_split(ds1 / "train" / "images", ds1 / "train" / "labels", "train", DS1_MAP, "ds1_", ds1_stats)
    process_split(ds1 / "valid" / "images", ds1 / "valid" / "labels", "val",   DS1_MAP, "ds1_", ds1_stats)
    process_split(ds1 / "test"  / "images", ds1 / "test"  / "labels", "train", DS1_MAP, "ds1_test_", ds1_stats)
    # fold test into train since we need more data

    print(f"  ✓ Copied {ds1_stats['copied']} | Skipped {ds1_stats['skipped_empty']} empty | Missing labels {ds1_stats['missing_labels']}")
    for k, v in ds1_stats["class_counts"].items():
        total_stats["class_counts"][k] += v
    total_stats["copied"] += ds1_stats["copied"]

    # ── DS2: Indian Currency - Coin detection ───────────────────────────────
    print("━" * 60)
    print("Processing DS2: Indian Currency - Coin detection.v6i.yolov11")
    ds2 = BASE_DIR / "Indian Currency - Coin detection.v6i.yolov11"
    ds2_stats = {"copied": 0, "skipped_empty": 0, "missing_labels": 0, "class_counts": defaultdict(int)}

    process_split(ds2 / "train" / "images", ds2 / "train" / "labels", "train", DS2_MAP, "ds2_", ds2_stats)
    process_split(ds2 / "valid" / "images", ds2 / "valid" / "labels", "val",   DS2_MAP, "ds2_", ds2_stats)
    process_split(ds2 / "test"  / "images", ds2 / "test"  / "labels", "train", DS2_MAP, "ds2_test_", ds2_stats)

    print(f"  ✓ Copied {ds2_stats['copied']} | Skipped {ds2_stats['skipped_empty']} empty | Missing labels {ds2_stats['missing_labels']}")
    for k, v in ds2_stats["class_counts"].items():
        total_stats["class_counts"][k] += v
    total_stats["copied"] += ds2_stats["copied"]

    # ── DS3: coin_dataset ───────────────────────────────────────────────────
    print("━" * 60)
    print("Processing DS3: coin_dataset")
    ds3 = BASE_DIR / "coin_dataset"
    ds3_stats = {"copied": 0, "skipped_empty": 0, "missing_labels": 0, "class_counts": defaultdict(int)}

    process_split(ds3 / "images" / "train", ds3 / "labels" / "train", "train", DS3_MAP, "ds3_", ds3_stats)
    process_split(ds3 / "images" / "val",   ds3 / "labels" / "val",   "val",   DS3_MAP, "ds3_", ds3_stats)

    print(f"  ✓ Copied {ds3_stats['copied']} | Skipped {ds3_stats['skipped_empty']} empty | Missing labels {ds3_stats['missing_labels']}")
    for k, v in ds3_stats["class_counts"].items():
        total_stats["class_counts"][k] += v
    total_stats["copied"] += ds3_stats["copied"]

    # ── DS4: final_dataset (train only → random split) ──────────────────────
    print("━" * 60)
    print("Processing DS4: final_dataset (splitting train → train+val)")
    ds4 = BASE_DIR / "final_dataset"
    ds4_stats = {"copied": 0, "skipped_empty": 0, "missing_labels": 0, "class_counts": defaultdict(int)}

    process_flat_with_split(ds4 / "images" / "train", ds4 / "labels" / "train",
                            DS4_MAP, "ds4_", ds4_stats)

    print(f"  ✓ Copied {ds4_stats['copied']} | Skipped {ds4_stats['skipped_empty']} empty | Missing labels {ds4_stats['missing_labels']}")
    for k, v in ds4_stats["class_counts"].items():
        total_stats["class_counts"][k] += v
    total_stats["copied"] += ds4_stats["copied"]

    # ── DS5: project-5 (flat → random split) ────────────────────────────────
    print("━" * 60)
    print("Processing DS5: project-5 Label Studio export (splitting → train+val)")
    ds5 = BASE_DIR / "project-5-at-2026-03-03-15-11-972360cc"
    ds5_stats = {"copied": 0, "skipped_empty": 0, "missing_labels": 0, "class_counts": defaultdict(int)}

    process_flat_with_split(ds5 / "images", ds5 / "labels",
                            DS5_MAP, "ds5_", ds5_stats)

    print(f"  ✓ Copied {ds5_stats['copied']} | Skipped {ds5_stats['skipped_empty']} empty | Missing labels {ds5_stats['missing_labels']}")
    for k, v in ds5_stats["class_counts"].items():
        total_stats["class_counts"][k] += v
    total_stats["copied"] += ds5_stats["copied"]

    # ── Write data.yaml ─────────────────────────────────────────────────────
    print("━" * 60)
    data_yaml = {
        "path": str(OUTPUT_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(UNIFIED_CLASSES),
        "names": UNIFIED_CLASSES,
    }
    yaml_path = OUTPUT_DIR / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(data_yaml, f, default_flow_style=False, sort_keys=False)
    print(f"✓ Wrote {yaml_path}")

    # ── Summary ─────────────────────────────────────────────────────────────
    print("━" * 60)
    train_imgs = len(list((OUTPUT_DIR / "images" / "train").iterdir()))
    val_imgs   = len(list((OUTPUT_DIR / "images" / "val").iterdir()))
    train_lbls = len(list((OUTPUT_DIR / "labels" / "train").iterdir()))
    val_lbls   = len(list((OUTPUT_DIR / "labels" / "val").iterdir()))

    print(f"\n{'='*60}")
    print(f"  UNIFIED DATASET SUMMARY")
    print(f"{'='*60}")
    print(f"  Train images : {train_imgs}")
    print(f"  Train labels : {train_lbls}")
    print(f"  Val images   : {val_imgs}")
    print(f"  Val labels   : {val_lbls}")
    print(f"  Total copied : {total_stats['copied']}")
    print()
    print("  Per-class annotation counts:")
    for idx, name in enumerate(UNIFIED_CLASSES):
        count = total_stats["class_counts"].get(idx, 0)
        bar = "█" * min(count // 50, 40)
        print(f"    {idx:2d} {name:12s} : {count:6d}  {bar}")
    print(f"{'='*60}")

    # ── Validation checks ───────────────────────────────────────────────────
    print("\n🔍 Running validation checks...")
    errors = 0

    # Check all label files have valid class indices
    for split in ("train", "val"):
        lbl_dir = OUTPUT_DIR / "labels" / split
        for lbl_file in lbl_dir.iterdir():
            if not lbl_file.name.endswith(".txt"):
                continue
            for line_num, line in enumerate(lbl_file.read_text().strip().splitlines(), 1):
                parts = line.strip().split()
                if len(parts) < 5:
                    print(f"  ❌ Malformed label: {lbl_file.name}:{line_num}")
                    errors += 1
                    continue
                cls_id = int(parts[0])
                if cls_id < 0 or cls_id >= len(UNIFIED_CLASSES):
                    print(f"  ❌ Invalid class {cls_id} in {lbl_file.name}:{line_num}")
                    errors += 1

    # Check every image has a label
    for split in ("train", "val"):
        img_dir = OUTPUT_DIR / "images" / split
        lbl_dir = OUTPUT_DIR / "labels" / split
        for img_file in img_dir.iterdir():
            lbl_file = lbl_dir / (img_file.stem + ".txt")
            if not lbl_file.exists():
                print(f"  ❌ Missing label for {img_file.name}")
                errors += 1

    if errors == 0:
        print("  ✅ All validation checks passed!")
    else:
        print(f"  ⚠ {errors} validation errors found.")

    print("\nDone! You can now train with:")
    print(f"  yolo detect train data={yaml_path}")


if __name__ == "__main__":
    main()
