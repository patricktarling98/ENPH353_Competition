"""Run python3 PREPROCESSING.py beside training_data/ to build the one Colab upload."""

import csv
import fcntl
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import cv2 as cv
import numpy as np

from isolate_characters import CLASSES, prepare_character


ROOT = Path(__file__).resolve().parent
RAW_DATA = ROOT / "training_data"
OUTPUT = ROOT / "training_data_preprocessed"

# List every frame of a held-out encounter here, including both endpoints.
RUN_3 = "run_3_r3_20261130_150914"
VALIDATION = [("run_1", 28, 32), ("run_2_r2", 10, 16), ("run_2_r2", 23, 27),
              (RUN_3, 0, 1), (RUN_3, 14, 15)]
TEST = [("run_1", 23, 27), ("run_2_r2", 0, 4), ("run_2_r2", 35, 39), (RUN_3, 2, 3)]


def read_labels(path):
    """Read the labeled crops. A blank label means the crop is still awaiting review."""
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        table = csv.DictReader(file)
        if table.fieldnames != ["filename", "label"]:
            raise ValueError("Expected filename,label in training_data/labels.csv.")
        for row in table:
            name, symbol = row["filename"], row["label"]
            if symbol == "":
                continue
            if not name or Path(name).name != name or Path(name).suffix.lower() != ".png":
                raise ValueError(f"Invalid crop filename on CSV line {table.line_num}.")
            if symbol is None or len(symbol) != 1 or symbol not in CLASSES:
                raise ValueError(f"Invalid label for {name}: {symbol!r}")
            if name in labels and labels[name] != symbol:
                raise ValueError(f"Conflicting labels for {name}.")
            labels[name] = symbol
    if not labels:
        raise ValueError("No labeled crops were found.")
    return labels


def held_out_photos():
    """Map each validation or test photo to its split. Other photos go into training."""
    photos = {}
    for split, ranges in [("validation", VALIDATION), ("test", TEST)]:
        for session, first, last in ranges:
            for frame in range(first, last + 1):
                photo = f"{session}_frame{frame:04d}"
                if photo in photos and photos[photo] != split:
                    raise ValueError(f"{photo} is listed for both validation and test.")
                photos[photo] = split
    return photos


def prepare_dataset(folder):
    """Append the prepared image and its matching CSV row together."""
    labels = read_labels(folder / "labels.csv")
    held_out = held_out_photos()
    images, rows = [], []
    for name, symbol in sorted(labels.items()):
        crop = cv.imread(str(folder / "characters" / name), cv.IMREAD_COLOR)
        if crop is None:
            raise ValueError(f"Missing or unreadable crop: {name}")
        photo = name.rsplit("_", 2)[0]
        split = held_out.get(photo, "train")
        images.append(prepare_character(crop))
        rows.append((name, symbol, CLASSES.index(symbol), split))
    return np.stack(images), rows


def publish_files(stage, targets):
    """Install the finished files, restoring earlier versions if an installation fails."""
    installed = []
    try:
        for path in targets:
            backup = stage / ("old-" + path.name)
            if path.is_file():
                copyfile(path, backup)
            (stage / path.name).replace(path)
            installed.append((path, backup))
    except OSError:
        for path, backup in reversed(installed):
            if backup.exists():
                backup.replace(path)
            else:
                path.unlink()
        raise


def save_dataset(images, rows, folder):
    """Write images.npy and labels.csv, then package those two files for Colab."""
    archive_path = folder.with_suffix(".zip")
    with TemporaryDirectory(dir=folder.parent) as work:
        stage = Path(work)
        np.save(stage / "images.npy", images, allow_pickle=False)
        with (stage / "labels.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["filename", "label", "class_index", "split"])
            writer.writerows(rows)
        with ZipFile(stage / archive_path.name, "w", ZIP_DEFLATED) as archive:
            for name in ("images.npy", "labels.csv"):
                archive.write(stage / name, name)

        folder.mkdir(exist_ok=True)
        publish_files(stage, [folder / "images.npy", folder / "labels.csv", archive_path])
    return archive_path


def main():
    # REVIEW_RUN.py uses this same folder lock while it updates labels and crops.
    lock = os.open(RAW_DATA, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        images, rows = prepare_dataset(RAW_DATA)
        archive = save_dataset(images, rows, OUTPUT)
    finally:
        os.close(lock)
    print(f"Prepared {len(rows):,} character crops in {OUTPUT}")
    print(f"Upload {archive.name} to Colab.")


if __name__ == "__main__":
    main()


