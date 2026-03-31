# Unify 5 Indian Currency Datasets into One YOLO Dataset

Merge 5 datasets with different class names, folder structures, and naming conventions into a single YOLO-format dataset for training an Indian currency detection model.

## Dataset Summary

| # | Folder | Source | Images | Classes |
|---|--------|--------|--------|---------|
| 1 | `Indian Coin Detection.v1i.yolov11` | Roboflow | 898 | `five, one, ten, twenty, two` (coins) |
| 2 | `Indian Currency - Coin detection.v6i.yolov11` | Roboflow | 4,215 | `1, 10, 100, 2, 20, 200, 2000, 5, 50, 500` (mixed coins+notes) |
| 3 | `coin_dataset` | Custom | 656 | `1 Rupee Coin, 10 Rupee coin, 2 Rupee Coin, 5 Rupee Coin` |
| 4 | `final_dataset` | Custom | 2,867 | `coin_1..coin_20, note_10..note_500` |
| 5 | `project-5-at-...` | Label Studio | 2,708 | `10/20/50/100/200/500 rupee currency` (notes) |

**Total: ~11,344 images**

## User Review Required

> [!IMPORTANT]
> **Unified Class List** — I propose the following 15-class scheme. Please confirm this is correct or suggest changes.

| ID | Class Name | Description |
|----|-----------|-------------|
| 0 | `coin_1` | ₹1 coin |
| 1 | `coin_2` | ₹2 coin |
| 2 | `coin_5` | ₹5 coin |
| 3 | `coin_10` | ₹10 coin |
| 4 | `coin_20` | ₹20 coin |
| 5 | `note_10` | ₹10 note |
| 6 | `note_20` | ₹20 note |
| 7 | `note_50` | ₹50 note |
| 8 | `note_100` | ₹100 note |
| 9 | `note_200` | ₹200 note |
| 10 | `note_500` | ₹500 note |
| 11 | `note_2000` | ₹2000 note |

> [!WARNING]
> **Ambiguous Dataset 2** — Dataset 2 has classes like `1`, `10`, `100`, `500` with no coin/note distinction. Since the dataset name says "Coin detection", I'll map all its classes to `coin_*` for denominations 1/2/5/10/20: that makes sense for coins. But values like `100`, `200`, `500`, `2000` are very likely **notes**, not coins. I'll map those to `note_*`. Please confirm.

## Proposed Changes

### [NEW] [unify_datasets.py](file:///home/aibel/Documents/Code/note_detection/unify_datasets.py)

Python script that:

1. **Defines the unified 12-class mapping** (coin_1 through note_2000)
2. **Defines per-dataset class remapping** — maps each dataset's old class indices → new unified indices
3. **Iterates all 5 datasets**, handling their different folder structures:
   - DS1, DS2: `train/images` + `train/labels`, `valid/images` + `valid/labels`, `test/images` + `test/labels`
   - DS3: `images/train` + `labels/train`, `images/val` + `labels/val`
   - DS4: `images/train` + `labels/train` (no val split)
   - DS5: `images/` + `labels/` (flat, no split)
4. **Copies images** with a **prefix** per dataset (`ds1_`, `ds2_`, etc.) to avoid filename collisions
5. **Rewrites label files** with remapped class indices and the same prefixed filenames
6. **Outputs to `dataset/unified/`** with standard YOLO structure:
   ```
   dataset/unified/
   ├── images/
   │   ├── train/
   │   └── val/
   ├── labels/
   │   ├── train/
   │   └── val/
   └── data.yaml
   ```
7. **Splits DS4 and DS5** (which have no val split) using an 85/15 train/val random split
8. **Generates [data.yaml](file:///home/aibel/Documents/Code/note_detection/dataset/coin_dataset/data.yaml)** with the unified class list

### No Other Files Modified

The script is standalone and non-destructive — original datasets are untouched.

## Verification Plan

### Automated Tests

Run the script and validate output:

```bash
conda activate training
python unify_datasets.py
```

Then verify with a small sanity-check at the end of the script:
- Counts total images and labels in train and val
- Checks every label file has valid class indices (0–11)
- Checks every image in train/val has a corresponding label file
- Prints per-class distribution

