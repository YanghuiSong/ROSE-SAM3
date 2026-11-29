#!/usr/bin/env python3
"""Prepare the recorded OpenEarthMap residual calibration image directory."""

import argparse
import filecmp
import json
import shutil
from pathlib import Path


MANIFEST = (
    Path(__file__).resolve().parents[1]
    / "calibrated_prompts/recovery_inputs/residual_calibration/openearthmap.json"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Extracted original OpenEarthMap archive")
    parser.add_argument("output", type=Path, help="Prepared OpenEarthMap dataset root")
    args = parser.parse_args()
    if not args.source.is_dir():
        parser.error(f"Source directory does not exist: {args.source}")

    names = json.loads(MANIFEST.read_text(encoding="utf-8"))["relative_images"]
    matches = {name: [] for name in names}
    for path in args.source.rglob("*"):
        if path.name in matches and path.parent.name == "images" and path.is_file():
            matches[path.name].append(path)

    missing = [name for name, paths in matches.items() if not paths]
    ambiguous = [name for name, paths in matches.items() if len(paths) > 1]
    if missing or ambiguous:
        parser.error(f"Missing source images ({len(missing)}): {missing[:10]}; "
                     f"ambiguous source images ({len(ambiguous)}): {ambiguous[:10]}")

    destination = args.output / "img_dir" / "train"
    pending = []
    for name, (source,) in matches.items():
        target = destination / name
        if target.exists():
            if not target.is_file() or not filecmp.cmp(source, target, shallow=False):
                parser.error(f"Existing destination differs from the source: {target}")
        else:
            pending.append((source, target))

    destination.mkdir(parents=True, exist_ok=True)
    for source, target in pending:
        with target.open("xb") as output_file:
            try:
                with source.open("rb") as input_file:
                    shutil.copyfileobj(input_file, output_file)
            except OSError:
                output_file.close()
                target.unlink()
                raise
    print(f"OpenEarthMap: {len(names)} recorded images ready in {destination} "
          f"({len(pending)} copied).")


if __name__ == "__main__":
    main()
