"""Build the reference sample for drift detection from the validation split.

The validation images are used rather than the training ones: the model is over-confident on
images it was trained on, which would look like drift in production.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image

from backend.app.main import compute_softmax, preprocess_image
from backend.app.monitoring import compute_image_features


def predict_split(model_path: Path, data_dir: Path, split_csv: Path, transform=None) -> pd.DataFrame:
    """Predict every image of a split and return the columns that the API logs, plus `true_class`."""
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    rows = []
    with split_csv.open(encoding="utf-8") as handle:
        for item in csv.DictReader(handle):
            with Image.open(data_dir / item["image_path"]) as img:
                image = img.convert("RGB")
            if transform is not None:
                image = transform(image)
            probs = compute_softmax(session.run(None, {input_name: preprocess_image(image)})[0])
            rows.append({
                **compute_image_features(image),
                "confidence": float(probs.max()),
                "predicted_class": int(np.argmax(probs)),
                "true_class": int(item["label"]),
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, default=Path("models/best_model.onnx"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/acne_1024"))
    parser.add_argument("--split", type=Path, default=Path("data/processed/val.csv"))
    parser.add_argument("--output", type=Path, default=Path("monitoring/reference.csv"))
    args = parser.parse_args()
    frame = predict_split(args.onnx, args.data_dir, args.split).drop(columns="true_class")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False, lineterminator="\n")
    print(f"Reference: {len(frame)} rows written to {args.output}")


if __name__ == "__main__":
    main()
