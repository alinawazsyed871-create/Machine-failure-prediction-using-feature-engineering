
from pathlib import Path
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

FILES = [
    "experiment_metadata.json",
    "test_metrics.json",
    "training_cv_comparison.csv",
    "feature_ablation_results.csv",
    "model_comparison.csv",
    "threshold_analysis_oof.csv",
]

def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()

print("PROJECT:", ROOT)
print("\n=== FILE MANIFEST ===")

for name in FILES:
    path = RESULTS / name
    if path.exists():
        print(f"{name}: SHA256={sha256_file(path)}")
    else:
        print(f"MISSING: {name}")

metadata_path = RESULTS / "experiment_metadata.json"
metrics_path = RESULTS / "test_metrics.json"

if metadata_path.exists() and metrics_path.exists():
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    print("\n=== METADATA / TEST METRICS CHECK ===")

    checks = {
        "selected model": (
            metadata.get("selected_model"),
            metrics.get("selected_model"),
        ),
        "threshold": (
            metadata.get("selected_threshold"),
            metrics.get("threshold"),
        ),
        "random state": (
            metadata.get("random_state"),
            metrics.get("random_state"),
        ),
        "test size": (
            metadata.get("test_size"),
            metrics.get("test_size"),
    )}

    for name, (a, b) in checks.items():
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            match = math.isclose(a, b, rel_tol=0, abs_tol=1e-12)
        else:
            match = a == b
        print(f"{name}: {'OK' if match else 'MISMATCH'} ({a!r} vs {b!r})")

    confusion_keys = ("TN", "FP", "FN", "TP")
    if all(k in metrics for k in confusion_keys):
        tn, fp, fn, tp = (metrics[k] for k in confusion_keys)
        total = tn + fp + fn + tp

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        accuracy = (tp + tn) / total if total else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        print("\n=== CONFUSION MATRIX CHECK ===")
        print("Test observations:", total)

        for key, calculated in [
            ("precision_failure", precision),
            ("recall_failure", recall),
            ("accuracy", accuracy),
            ("f1_failure", f1),
        ]:
            saved = metrics.get(key)
            ok = (
                isinstance(saved, (int, float))
                and math.isclose(saved, calculated, abs_tol=1e-9)
            )
            print(f"{key}: {'OK' if ok else 'MISMATCH'} "
                  f"(saved={saved}, calculated={calculated:.6f})")

print("\n=== END AUDIT ===")
