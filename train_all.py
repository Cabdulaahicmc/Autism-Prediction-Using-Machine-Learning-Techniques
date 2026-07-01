"""Train Autism, ADHD, Anxiety, and Intellectual Disability models in sequence."""

import subprocess
import sys

SCRIPTS = ['train_model.py', 'train_adhd.py', 'train_anxiety.py', 'train_id.py']
COMPARE_SCRIPT = 'compare_conditions.py'


def main():
    print("=" * 60)
    print("  MULTI-CONDITION TRAINING — ASD + ADHD + Anxiety + ID")
    print("=" * 60)

    for script in SCRIPTS:
        print(f"\n>>> Running {script}...\n")
        result = subprocess.run([sys.executable, script], check=False)
        if result.returncode != 0:
            print(f"[ERROR] {script} failed with exit code {result.returncode}")
            sys.exit(result.returncode)

    print(f"\n>>> Running {COMPARE_SCRIPT}...\n")
    result = subprocess.run([sys.executable, COMPARE_SCRIPT], check=False)
    if result.returncode != 0:
        print(f"[WARN] {COMPARE_SCRIPT} exit code {result.returncode}")

    print("\n" + "=" * 60)
    print("  ALL MODELS TRAINED + COMPARED")
    print("  Autism  → models/autism/  | results/autism/evaluation_metrics.json")
    print("  ADHD    → models/adhd/    | results/adhd/evaluation_metrics.json")
    print("  Anxiety → models/anxiety/ | results/anxiety/evaluation_metrics.json")
    print("  ID      → models/id/      | results/id/evaluation_metrics.json")
    print("  Compare → results/condition_comparison.csv")
    print("  Plot    → plots/condition_comparison.png")
    print("  Run: python3 app.py  →  http://127.0.0.1:5001/metrics")
    print("=" * 60)


if __name__ == '__main__':
    main()
