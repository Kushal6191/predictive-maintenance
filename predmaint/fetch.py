"""Re-download the upstream C-MAPSS files and check them against the recorded hashes.

    python -m predmaint.fetch            # download to data/raw_download/ and verify
    python -m predmaint.fetch --verify   # verify the committed gzip copies only
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request

from .config import ROOT, SUBSETS
from .data import UPSTREAM_SHA256, verify

URL = "https://raw.githubusercontent.com/edwardzjl/CMAPSSData/master/train_{subset}.txt"


def download(dest=ROOT / "data" / "raw_download") -> dict[str, bool]:
    dest.mkdir(parents=True, exist_ok=True)
    ok = {}
    for s in SUBSETS:
        body = urllib.request.urlopen(URL.format(subset=s), timeout=120).read()  # noqa: S310 (fixed https URL)
        (dest / f"train_{s}.txt").write_bytes(body)
        ok[s] = hashlib.sha256(body).hexdigest() == UPSTREAM_SHA256[s]
    return ok


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true", help="only check the committed gzip copies")
    args = p.parse_args()
    res = verify() if args.verify else download()
    for s, good in res.items():
        print(f"{s}: {'OK' if good else 'HASH MISMATCH'}")
    return 0 if all(res.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
