#!/usr/bin/env python3
"""Check the public recipe's build inputs against its validated runtime."""
from pathlib import Path
import subprocess
import sys

expected = "4f9152a4a92c"
root = Path(__file__).resolve().parents[1]
result = subprocess.run(
    ["bash", str(root / "scripts/prepare.sh"), "--label"],
    cwd=root, check=True, text=True, stdout=subprocess.PIPE,
)
actual = result.stdout.strip()
if actual != expected:
    sys.exit(f"Runtime build inputs differ from the validated release ({expected}). "
             f"Computed label: {actual}. Check the build settings, Dockerfile and patches.")
print(f"Verified TensorFold runtime inputs ({actual}).")
