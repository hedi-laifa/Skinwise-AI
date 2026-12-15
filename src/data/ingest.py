"""Add new labelled photos to the dataset.

Drop the photos in `data/incoming/<class>/`, where <class> is mild, moderate, severe or
very_severe, then run `python -m src.data.ingest` (the Prefect ingest flow does it every day).
Unreadable files and photos already in the dataset are moved to `data/incoming/_rejected/`.
"""

import argparse
import hashlib
from pathlib import Path
import shutil

from PIL import Image, UnidentifiedImageError

from src.data.dataset import DIRECTORY_TO_CLASS_IDX, INGESTED_PREFIX, VALID_IMAGE_EXTENSIONS


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def ingest(incoming: Path = Path("data/incoming"), dataset: Path = Path("data/raw/acne_1024")) -> dict:
    """Validate, de-duplicate and move the new photos. Returns the number accepted and rejected."""
    result = {"accepted": 0, "rejected": 0}
    folders = [d for d in sorted(incoming.glob("*")) if d.is_dir() and d.name.lower() in DIRECTORY_TO_CLASS_IDX]
    files = [(f, DIRECTORY_TO_CLASS_IDX[d.name.lower()]) for d in folders for f in sorted(d.iterdir()) if f.is_file()]
    if not files:
        return result

    known = {_md5(p) for p in dataset.rglob("*") if p.suffix.lower() in VALID_IMAGE_EXTENSIONS}
    for path, label in files:
        digest = _md5(path)
        valid = path.suffix.lower() in VALID_IMAGE_EXTENSIONS and digest not in known
        if valid:
            try:
                with Image.open(path) as img:
                    img.load()
            except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
                valid = False
        if valid:
            target = dataset / f"acne{label}_1024" / f"{INGESTED_PREFIX}{digest}{path.suffix.lower()}"
            known.add(digest)
            result["accepted"] += 1
        else:
            target = incoming / "_rejected" / path.name
            result["rejected"] += 1
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), target)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--incoming", type=Path, default=Path("data/incoming"))
    parser.add_argument("--dataset", type=Path, default=Path("data/raw/acne_1024"))
    args = parser.parse_args()
    print(ingest(args.incoming, args.dataset))
