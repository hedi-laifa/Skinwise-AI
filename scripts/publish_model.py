"""Make models/best_model.onnx available online, so that GitHub Actions can deploy it.

The `dvc-models` branch of this repository is laid out like a DVC remote, and GitHub serves it
over HTTPS: `dvc pull -r github models/best_model.onnx` works without an account. This script adds
the current model to the local branch. It does not touch the working folder or the current branch.

    python scripts/publish_model.py
    git push origin dvc-models
"""

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

MODEL = Path("models/best_model.onnx")
BRANCH = "refs/heads/dvc-models"


def git(*args: str, **env: str) -> str:
    result = subprocess.run(
        ["git", *args], env={**os.environ, **env}, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def main() -> None:
    md5 = hashlib.md5(MODEL.read_bytes()).hexdigest()
    if md5 not in Path("dvc.lock").read_text(encoding="utf-8"):
        sys.exit("models/best_model.onnx is not the version in dvc.lock. Run `dvc repro evaluate` first.")

    # The branch on GitHub comes first: another computer may have published a model
    parent = ""
    for ref in ("refs/remotes/origin/dvc-models", BRANCH):
        parent = git("for-each-ref", "--format=%(objectname)", ref) or parent
    target = f"files/md5/{md5[:2]}/{md5[2:]}"
    with tempfile.TemporaryDirectory() as folder:
        index = {"GIT_INDEX_FILE": str(Path(folder) / "index")}
        if parent:
            git("read-tree", parent, **index)
            if git("ls-files", target, **index):
                print("This model is already on the branch.")
                return
        blob = git("hash-object", "-w", "--no-filters", str(MODEL))
        git("update-index", "--add", "--cacheinfo", f"100644,{blob},{target}", **index)
        tree = git("write-tree", **index)
    commit = git("commit-tree", tree, *(["-p", parent] if parent else []), "-m", f"model: add {md5[:12]}")
    git("update-ref", BRANCH, commit)
    print(f"Model {md5[:12]} added. Now run: git push origin dvc-models")


if __name__ == "__main__":
    main()
