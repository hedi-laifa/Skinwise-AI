"""Check a running deployment through its public address (standard library only).

    python scripts/smoke_test.py http://localhost:5173
"""

import json
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request
from uuid import uuid4

IMAGE = Path(__file__).resolve().parents[1] / "frontend" / "public" / "examples" / "severe.jpg"


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=10) as response:
        return response.read()


def wait_until_up(url: str, seconds: int = 60) -> None:
    deadline = time.time() + seconds
    while True:
        try:
            get(url)
            return
        except (urllib.error.URLError, OSError):
            if time.time() > deadline:
                raise
            time.sleep(2)


def predict(url: str) -> dict:
    boundary = uuid4().hex
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="severe.jpg"\r\n'
        "Content-Type: image/jpeg\r\n\r\n"
    ).encode() + IMAGE.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def main() -> None:
    base = sys.argv[1].rstrip("/")
    wait_until_up(base + "/")
    assert b'<div id="root">' in get(base + "/"), "The frontend page is not served"
    health = json.loads(get(base + "/api/health"))
    assert health["model_loaded"], f"No model loaded: {health}"
    result = predict(base + "/api/predict")
    assert len(result["probabilities"]) == 4, result
    assert b"skinwise_predictions_total" in get(base + "/api/metrics"), "No Prometheus metrics"
    print(f"OK - model {health['model_version']} predicted {result['predicted_class']}")


if __name__ == "__main__":
    main()
