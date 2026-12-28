"""Compare the regenerated outputs with the committed ones (git HEAD).

Every file must be byte-identical, except the two files that store raw model thresholds. Those may
differ by at most 0.00011 per number, because different processors round the last digit differently.
Text, row order and row count must still match exactly.
"""
import re
import subprocess
import sys

TOLERANT = {"evaluation/frozen_thresholds.json", "evaluation/threshold_curves.csv"}
ABS_TOL = 1.1e-4
NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def same_within_tolerance(old: str, new: str, tol: float = ABS_TOL) -> bool:
    if NUMBER.sub("#", old) != NUMBER.sub("#", new):
        return False
    return all(abs(float(a) - float(b)) <= tol
               for a, b in zip(NUMBER.findall(old), NUMBER.findall(new), strict=True))


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def main() -> int:
    bad = []
    for line in git("status", "--porcelain").splitlines():
        status, path = line[:2], line[3:]
        if status == " M" and path in TOLERANT:
            with open(path, encoding="utf-8") as f:
                if same_within_tolerance(git("show", f"HEAD:{path}"), f.read()):
                    print(f"{path}: same within {ABS_TOL}")
                    continue
        bad.append(line)
    if bad:
        print("Outputs differ from what is committed:", *bad, sep="\n")
        return 1
    print("Outputs match what is committed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
