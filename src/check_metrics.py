"""Check count_mistakes in metrics.py.

Run from the chestlens folder:
    .venv\\Scripts\\python src\\check_metrics.py
"""

from metrics import count_mistakes

# (name, true labels, model predictions, expected (missed, false alarms))
CASES = [
    ("all correct", [0, 1, 1, 0], [0, 1, 1, 0], (0, 0)),
    ("one missed case", [1, 1, 0], [0, 1, 0], (1, 0)),
    ("one false alarm", [0, 0, 1], [1, 0, 1], (0, 1)),
    ("a mix", [1, 1, 1, 0, 0], [0, 0, 1, 1, 0], (2, 1)),
]

failed = 0
for name, labels, predictions, expected in CASES:
    result = count_mistakes(labels, predictions)
    if result == expected:
        print(f"PASS  {name}")
    else:
        failed += 1
        print(f"FAIL  {name}: expected {expected}, got {result}")

print("All good!" if failed == 0 else f"{failed} of {len(CASES)} checks failed.")
raise SystemExit(failed > 0)
