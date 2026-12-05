#!/usr/bin/env python3
"""Execute all 8 pure-NumPy computation labs from Chapters 2–9 and verify clean exit.

Requires only Python 3.10+ and NumPy (zero external Clifford algebra dependencies).
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

LABS_DIR = Path(__file__).resolve().parent


def main() -> int:
    lab_scripts = sorted(LABS_DIR.glob("ch[0-9][0-9]_*.py"))
    if len(lab_scripts) != 8:
        print(f"[ERROR] Expected 8 lab scripts in {LABS_DIR}, found {len(lab_scripts)}", file=sys.stderr)
        return 1

    print(f"Running {len(lab_scripts)} pure-NumPy Geometric Algebra labs via {sys.executable}...\n")
    for script in lab_scripts:
        proc = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(LABS_DIR),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0:
            print(f"[FAIL] {script.name}\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
            return 1
        out_lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
        summary = " | ".join(out_lines)
        print(f"[PASS] {script.name}: {summary}")

    print(f"\nAll {len(lab_scripts)}/{len(lab_scripts)} pure-NumPy labs passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
