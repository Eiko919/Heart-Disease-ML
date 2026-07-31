"""Compares the Framingham and UCI models on held-out test ROC-AUC and
promotes whichever generalizes better to "main" (used by app.py). The
other becomes "secondary" (used by app_secondary.py).

Run this AFTER both main_framingham.py and main_uci.py.

Comparison is done on test ROC-AUC specifically because it's a
threshold-independent metric that's meaningful to compare across two
datasets with different class balances and different tasks. It does
NOT mean the two models are doing the same job - see the printed
task_description for each, and the README.
"""
import json
import shutil
import os

FRAMINGHAM_METRICS = "models/framingham_metrics.json"
UCI_METRICS = "models/uci_metrics.json"

for path in (FRAMINGHAM_METRICS, UCI_METRICS):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run main_framingham.py and main_uci.py first."
        )

with open(FRAMINGHAM_METRICS) as f:
    framingham_metrics = json.load(f)
with open(UCI_METRICS) as f:
    uci_metrics = json.load(f)

print("Framingham (future 10-year CHD risk prediction):")
print(f"  test ROC-AUC: {framingham_metrics['test_roc_auc']:.4f}")
print(f"  model type:   {framingham_metrics['model_type']}")

print("\nUCI (current heart disease diagnosis):")
print(f"  test ROC-AUC: {uci_metrics['test_roc_auc']:.4f}")
print(f"  model type:   {uci_metrics['model_type']}")

if uci_metrics["test_roc_auc"] >= framingham_metrics["test_roc_auc"]:
    winner, loser = "uci", "framingham"
else:
    winner, loser = "framingham", "uci"

winner_metrics = uci_metrics if winner == "uci" else framingham_metrics
loser_metrics = framingham_metrics if winner == "uci" else uci_metrics

print(f"\nWinner (higher test ROC-AUC): {winner}")
if winner == "uci":
    print(
        "Reminder: the UCI model diagnoses CURRENT disease from test "
        "results, which is an inherently easier task than Framingham's "
        "FUTURE risk prediction. A higher score here reflects the task "
        "being easier, not that this is simply a 'better' model."
    )

os.makedirs("models", exist_ok=True)


def promote(dataset_name, role):
    """Copy dataset_name's files to the given role (main/secondary)."""
    shutil.copy(f"models/{dataset_name}_model.pkl", f"models/{role}_model.pkl")
    shutil.copy(f"models/{dataset_name}_feature_importances.json", f"models/{role}_feature_importances.json")

    preprocessor_path = f"models/{dataset_name}_preprocessor.pkl"
    if os.path.exists(preprocessor_path):
        shutil.copy(preprocessor_path, f"models/{role}_preprocessor.pkl")
    elif os.path.exists(f"models/{role}_preprocessor.pkl"):
        # Clean up a stale preprocessor from a previous run if this
        # dataset doesn't use one (Framingham doesn't).
        os.remove(f"models/{role}_preprocessor.pkl")

    with open(f"models/{dataset_name}_metrics.json") as f:
        metrics = json.load(f)
    meta = {"dataset": dataset_name, **metrics}
    with open(f"models/{role}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)


promote(winner, "main")
promote(loser, "secondary")

print("\nmodels/main_*      -> used by app.py")
print("models/secondary_* -> used by app_secondary.py")
