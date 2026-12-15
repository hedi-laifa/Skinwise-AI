"""Send the test photos to the running API with their true grade, then update the drift results.

    python scripts/demo_traffic.py normal     # everything is fine
    python scripts/demo_traffic.py blurred    # triggers the alerts

This is simulated traffic for the demo. START_SKINWISE.bat runs it inside the Prefect container.
"""

import argparse
import csv
import io
import os
from pathlib import Path
import random
import sys

import httpx
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.monitoring.drift import run_monitoring  # noqa: E402

DATASET = Path("data/raw/acne_1024")
SPLIT = Path("data/processed/test.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("mode", choices=["normal", "blurred"])
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--count", type=int, default=200)
    args = parser.parse_args()
    if not (SPLIT.is_file() and DATASET.is_dir()):
        sys.exit("The ACNE04 photos are not on this computer, so the demo traffic cannot be sent.")

    with SPLIT.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows = random.Random(0).sample(rows, min(args.count, len(rows)))
    correct = 0
    with httpx.Client(base_url=args.url, timeout=60) as client:
        for number, row in enumerate(rows, start=1):
            image = Image.open(DATASET / row["image_path"]).convert("RGB")
            if args.mode == "blurred":
                image = image.filter(ImageFilter.GaussianBlur(12))
            buffer = io.BytesIO()
            image.save(buffer, "JPEG", quality=95)
            response = client.post("/predict", files={"file": ("photo.jpg", buffer.getvalue(), "image/jpeg")})
            response.raise_for_status()
            result, truth = response.json(), int(row["label"])
            correct += result["predicted_class_index"] == truth
            client.post(
                "/feedback", json={"prediction_id": result["prediction_id"], "true_class_index": truth}
            ).raise_for_status()
            if number % 25 == 0:
                print(f"{number}/{len(rows)} photos sent", flush=True)

    summary = run_monitoring(Path(os.getenv("MONITORING_LOG_DIR", "monitoring/logs")))
    print(f"\nAccuracy: {correct / len(rows):.1%}")
    for label, key in (("Data drift", "data_drift"), ("Prediction drift", "prediction_drift"),
                       ("Performance degraded", "performance_degraded")):
        print(f"{label}: {'YES' if summary[key] else 'no'}")


if __name__ == "__main__":
    main()
