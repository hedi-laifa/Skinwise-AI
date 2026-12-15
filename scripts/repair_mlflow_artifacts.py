"""Give the Kaggle MLflow runs their model files back.

The runs were recorded on Kaggle, so mlruns.db points to /kaggle/working/mlruns, which does not
exist here. This copies the DVC-tracked models into ./mlruns and makes the paths relative to the
project root (start `mlflow ui` from there). The database is saved first as mlruns_backup.db.

    python scripts/repair_mlflow_artifacts.py
"""

from pathlib import Path
import shutil
import sqlite3

KAGGLE = "/kaggle/working/mlruns"
RUN_FILES = {
    "Advanced-EfficientNetB0": ("models/best_model.pth", "models/best_model.onnx"),
    "Baseline-ResNet18": ("models/baseline_resnet18.pth", "models/baseline_resnet18.onnx"),
}


def main() -> None:
    database = sqlite3.connect("mlruns.db")
    runs = database.execute(
        "SELECT name, artifact_uri FROM runs WHERE artifact_uri LIKE ?", (KAGGLE + "%",)
    ).fetchall()
    if not runs:
        print("Nothing to repair.")
        return
    if not Path("mlruns_backup.db").exists():
        shutil.copy2("mlruns.db", "mlruns_backup.db")
    for name, uri in runs:
        target = Path(uri.replace(KAGGLE, "mlruns"))
        for source, folder in zip(RUN_FILES.get(name, ()), ("checkpoints", "onnx")):
            (target / folder).mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target / folder / Path(source).name)
            print(f"{name}: {source} -> {target / folder}")
    with database:
        for table, column in (("runs", "artifact_uri"), ("experiments", "artifact_location"),
                              ("model_versions", "storage_location")):
            database.execute(
                f"UPDATE {table} SET {column} = replace({column}, ?, 'mlruns') WHERE {column} LIKE ?",
                (KAGGLE, KAGGLE + "%"),
            )
    database.close()


if __name__ == "__main__":
    main()
