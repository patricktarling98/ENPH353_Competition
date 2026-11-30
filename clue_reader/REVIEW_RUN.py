"""Review a camera run, label approved characters, or export them for Colab."""

import argparse
import csv
import fcntl
import filecmp
import io
import os
import re
from contextlib import contextmanager
from glob import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import cv2 as cv
import numpy as np

from clueboard_detector import align_clueboard, detect_clueboard
from isolate_characters import isolate_characters


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "images" / "run_1"
OUTPUT = ROOT / "training_data_1"
CROPS = OUTPUT / "characters"
PREVIEWS = OUTPUT / "previews"
LABELS = OUTPUT / "labels.csv"
ROWS = ("category", "clue")
CLASSES = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def crop_name(frame, name):
    return f"{INPUT.name}_{frame}_{name}"


@contextmanager
def dataset_update():
    """Keep simultaneous Ubuntu reviewer sessions from overwriting each other's work."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fd = os.open(OUTPUT, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def move_generated_png(old, target):
    if target.is_symlink() or (target.exists() and
            (not target.is_file() or not filecmp.cmp(old, target, shallow=False))):
        print(f"Different files share a name. Kept both: {old} and {target}")
        return False
    if target.exists():
        old.unlink()  # The destination already holds the same bytes.
    else:
        target.parent.mkdir(exist_ok=True)
        old.rename(target)
    return True


def organize_previews():
    conflicts = set()
    if not OUTPUT.is_dir():
        return conflicts
    moved = 0
    with dataset_update():
        for old in sorted(OUTPUT.glob("*.png")):
            if old.is_symlink() or not old.is_file():
                continue
            if move_generated_png(old, PREVIEWS / old.name):
                moved += 1
            else:
                conflicts.add(old.stem)
    if moved:
        print(f"Filed {moved} board previews in {PREVIEWS}")
    return conflicts


def flatten_old_crops():
    conflicts = set()
    if not CROPS.is_dir():
        return conflicts
    moved = 0
    with dataset_update():
        for folder in sorted(CROPS.iterdir()):
            if folder.is_symlink() or not folder.is_dir() or folder.name.startswith("."):
                continue
            if not (PREVIEWS / f"{folder.name}.png").is_file() and not (INPUT / f"{folder.name}.jpg").is_file():
                continue
            for old in sorted(folder.iterdir()):
                if old.is_symlink() or not old.is_file() or not re.fullmatch(r"(category|clue)_\d+\.png", old.name):
                    continue
                target = CROPS / crop_name(folder.name, old.name)
                if move_generated_png(old, target):
                    moved += 1
                else:
                    conflicts.add(folder.name)
            if not any(folder.iterdir()):
                folder.rmdir()
    if moved:
        print(f"Moved {moved} previously approved crops into {CROPS}")
    return conflicts


def write_png(path, image):
    if not cv.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def save_frame(source, scene, boxed_board, category_chars, clue_chars):
    preview = PREVIEWS / f"{source.stem}.png"
    samples = {}
    for row, characters in zip(ROWS, (category_chars, clue_chars)):
        for position, crop in enumerate(characters, start=1):
            samples[crop_name(source.stem, f"{row}_{position:02d}.png")] = crop

    with dataset_update():
        CROPS.mkdir(exist_ok=True)
        PREVIEWS.mkdir(exist_ok=True)
        stored_rows = crop_rows(source.stem)
        existing = {p.name for row in ROWS for p in stored_rows.get((source.stem, row), [])}
        if preview.is_file() and existing == samples.keys():
            print(f"Already saved {preview.name}")
            return
        if existing - samples.keys():
            raise OSError(f"{source.stem} has different crops from an earlier review. Kept that version.")

        width = boxed_board.shape[1]
        height = max(1, round(scene.shape[0] * width / scene.shape[1]))
        thumbnail = cv.resize(scene, (width, height), interpolation=cv.INTER_AREA)
        with TemporaryDirectory(dir=OUTPUT, prefix=".review-") as temporary:
            staged = Path(temporary)
            for name, crop in samples.items():
                write_png(staged / name, crop)
            write_png(staged / "preview.png", np.vstack((thumbnail, boxed_board)))
            files = [(staged / name, CROPS / name) for name in samples]
            files.append((staged / "preview.png", preview))
            for new, target in files:
                if target.exists() and not filecmp.cmp(new, target, shallow=False):
                    raise OSError(f"Different saved image at {target}. Kept the original.")
            for new, target in files:
                if not target.exists():
                    new.rename(target)

    print(f"Saved {preview.name} ({len(category_chars)} category, {len(clue_chars)} clue)")


def crop_rows(frame=None):
    pattern = "*.png" if frame is None else escape(crop_name(frame, "")) + "*.png"
    name_format = re.compile(re.escape(INPUT.name) + r"_(.+)_(category|clue)_([0-9]+)\.png")
    rows = {}
    for path in CROPS.glob(pattern):
        match = name_format.fullmatch(path.name)
        if match and path.is_file():
            stem, row, _ = match.groups()
            rows.setdefault((stem, row), []).append(path)
    for paths in rows.values():
        paths.sort(key=lambda path: int(path.stem.rsplit("_", 1)[1]))
    return rows


def read_labels():
    if not LABELS.exists():
        return {}
    with LABELS.open(newline="", encoding="utf-8-sig") as file:
        rows = csv.DictReader(file)
        if rows.fieldnames != ["filename", "label"]:
            raise ValueError(f"Expected filename,label as the header in {LABELS}")
        known = {}
        for row in rows:
            name, label = row["filename"], row["label"]
            if not name or label is None or None in row:
                raise ValueError(f"Invalid filename,label pair on line {rows.line_num} of {LABELS}")
            if label and (len(label) != 1 or label not in CLASSES):
                raise ValueError(f"Expected one letter A-Z or digit 0-9 for {name}, got {label!r}.")
            if label and known.get(name) not in (None, "", label):
                raise ValueError(f"Conflicting labels for {name} in {LABELS}")
            known[name] = label or known.get(name, "")
        return known


def write_label_rows(file, labels):
    writer = csv.writer(file)
    writer.writerow(["filename", "label"])
    writer.writerows(sorted(labels.items()))


def record_labels(additions):
    with dataset_update():
        known = read_labels()
        for name, letter in additions.items():
            if known.get(name) not in (None, "", letter):
                raise ValueError(f"{name} is already labeled {known[name]}. Check {LABELS}.")
        known.update(additions)
        with TemporaryDirectory(dir=OUTPUT, prefix=".review-") as temporary:
            staged = Path(temporary) / LABELS.name
            with staged.open("w", newline="", encoding="utf-8") as file:
                write_label_rows(file, known)
            staged.replace(LABELS)
    return known


def type_board(preview, counts, previous):
    typed = ""
    hint = f"Type top / bottom ({counts[0]} + {counts[1]} characters)"
    height, width = preview.shape[:2]
    while True:
        canvas = cv.copyMakeBorder(preview, 0, 66, 0, max(0, 440 - width),
                                   cv.BORDER_CONSTANT, value=(30, 30, 30))
        cv.putText(canvas, hint, (8, height + 22), cv.FONT_HERSHEY_SIMPLEX, 0.50, (205, 205, 205), 1)
        cv.putText(canvas, typed + "_", (8, height + 51), cv.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 1)
        cv.imshow("Label board - Enter saves, Esc quits", canvas)
        key = cv.waitKey(0) & 0xFF
        if key == 27:
            return None
        if key in (10, 13):
            if not typed.strip():
                return ()
            words = tuple(typed.replace(" ", "").split("/"))
            if tuple(map(len, words)) == counts:
                return words
            hint = f"Check the text. Expected {counts[0]} top / {counts[1]} bottom."
        elif key in (8, 127):
            typed = typed[:-1]
        elif key == ord("="):
            typed = previous
        elif chr(key) in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 /":
            typed += chr(key).upper()


def label_saved(conflicts):
    stored_rows = crop_rows()
    if not stored_rows:
        print("No saved crops yet. Run without --label and press S on a good board.")
        return
    print("Click the preview and type both rows, e.g. PLACE / DRS ZONE.")
    print("Enter saves, empty Enter skips, = recalls the previous text, Esc quits.")
    known = read_labels()
    previous = ""
    try:
        for path in sorted(PREVIEWS.glob("*.png")):
            if path.stem in conflicts:
                continue
            rows = [stored_rows.get((path.stem, row), []) for row in ROWS]
            names = [p.name for row in rows for p in row]
            if not names or all(known.get(name) for name in names):
                continue
            indices_ok = all(p.name == crop_name(path.stem, f"{row}_{pos:02d}.png")
                             for row, paths in zip(ROWS, rows) for pos, p in enumerate(paths, start=1))
            if not indices_ok:
                print(f"Skipped {path.name}: a character position is missing or duplicated.")
                continue
            preview = cv.imread(str(path))
            if preview is None:
                print(f"Skipping unreadable preview: {path.name}")
                continue
            print(path.name)
            words = type_board(preview, tuple(map(len, rows)), previous)
            if words is None:
                break
            if not words:
                continue
            additions = {p.name: letter for row, word in zip(rows, words) for p, letter in zip(row, word)}
            known = record_labels(additions)
            previous = " / ".join(words)
            print(f"Labeled {len(additions)} crops from {path.name}")
    finally:
        cv.destroyAllWindows()
    if LABELS.is_file():
        print(f"Character labels: {LABELS}")
    else:
        print("No labels saved yet.")


def export_for_colab(conflicts):
    if not LABELS.is_file():
        raise ValueError("No labels.csv yet. Run with --label to label your approved boards.")
    archive_path = OUTPUT.parent / f"{OUTPUT.name}.zip"
    with dataset_update():
        crops = {p.name: p for p in CROPS.glob("*.png") if p.is_file() and not p.is_symlink()}
        labeled = {name: label for name, label in read_labels().items() if label}
        missing_files = sorted(labeled.keys() - crops.keys())
        if missing_files:
            raise ValueError(f"{len(missing_files)} labeled crops are missing from {CROPS}. First: {missing_files[0]}")
        confirmed = dict(labeled)
        if conflicts:
            for (frame, _), paths in crop_rows().items():
                if frame in conflicts:
                    for path in paths:
                        confirmed.pop(path.name, None)
        if not confirmed:
            raise ValueError("No labeled crops are ready to export. Check the messages above or run --label.")

        with TemporaryDirectory(dir=OUTPUT.parent, prefix=".colab-export-") as temporary:
            staged = Path(temporary) / archive_path.name
            with ZipFile(staged, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
                for name in sorted(confirmed):
                    data = crops[name].read_bytes()
                    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
                        raise ValueError(f"Invalid PNG file: {crops[name]}")
                    try:
                        image = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_UNCHANGED)
                    except cv.error as error:
                        raise ValueError(f"Unreadable crop: {crops[name]}") from error
                    if image is None:
                        raise ValueError(f"Unreadable crop: {crops[name]}")
                    archive.writestr(f"{OUTPUT.name}/characters/{name}", data)
                table = io.StringIO(newline="")
                write_label_rows(table, confirmed)
                archive.writestr(f"{OUTPUT.name}/labels.csv", table.getvalue().encode("utf-8"))
            staged.replace(archive_path)

    print(f"Exported {len(confirmed)} of {len(crops)} character crops to {archive_path}")
    if len(crops) > len(labeled):
        print(f"Unlabeled crops left out: {len(crops) - len(labeled)}. Use --label to add them.")
    if len(labeled) > len(confirmed):
        print(f"Crops from conflicting frames left out: {len(labeled) - len(confirmed)}")
    present = set(confirmed.values())
    print(f"Character classes represented: {len(present)} of {len(CLASSES)}")
    missing_classes = [letter for letter in CLASSES if letter not in present]
    if missing_classes:
        print("No examples in this export for: " + " ".join(missing_classes))


def review(conflicts):
    if not INPUT.is_dir():
        raise SystemExit(f"Input folder missing: {INPUT}")
    frames = sorted(INPUT.glob("*.jpg"))
    if not frames:
        raise SystemExit(f"No JPG frames in {INPUT}")

    print("Click an OpenCV window. S = save and advance, B = back, Q = quit, Space = next.")
    print(f"Approved board previews will appear in {PREVIEWS}")
    index = 0
    try:
        while index < len(frames):
            source = frames[index]
            image = cv.imread(str(source))
            if image is None:
                print(f"Skipping unreadable file: {source.name}")
                frames.pop(index)
                continue

            corners = detect_clueboard(image)
            scene = image.copy()
            category_chars, clue_chars = [], []
            if corners is None:
                boxed_board = np.zeros((200, 400, 3), dtype=np.uint8)
                cv.putText(boxed_board, "No board detected", (32, 108),
                           cv.FONT_HERSHEY_SIMPLEX, 0.9, (235, 235, 235), 2)
            else:
                aligned = align_clueboard(image, corners)
                category_chars, clue_chars, boxed_board = isolate_characters(aligned)
                outline = np.asarray(corners, dtype=np.int32).reshape(-1, 1, 2)
                cv.polylines(scene, [outline], True, (0, 0, 255), 2, cv.LINE_AA)

            print(f"[{index + 1}/{len(frames)}] {source.name}")
            cv.imshow("Clueboard Detection", scene)
            cv.imshow("Aligned Clueboard", boxed_board)
            key = cv.waitKey(0) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("b"), ord("B")):
                index = max(0, index - 1)
                continue
            if key in (ord("s"), ord("S")):
                if source.stem in conflicts:
                    print("This frame has conflicting saved crops. Press Space to skip it.")
                    continue
                if not category_chars and not clue_chars:
                    print("No character boxes to save. Press Space to skip this frame.")
                    continue
                try:
                    save_frame(source, scene, boxed_board, category_chars, clue_chars)
                except (OSError, cv.error) as error:
                    print(f"Save failed: {error}. Press S to retry or Space to skip.")
                    continue
            index += 1
    finally:
        cv.destroyAllWindows()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--label", action="store_true", help="label previously approved boards")
    mode.add_argument("--export", action="store_true", help="check and zip the labeled character crops for Colab")
    args = cli.parse_args()
    try:
        conflicts = organize_previews()
        conflicts.update(flatten_old_crops())
        if args.label:
            label_saved(conflicts)
        elif args.export:
            export_for_colab(conflicts)
        else:
            review(conflicts)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
