"""Download or verify the public GrapeSLAM telemetry used for mobility transfer.

The experiment uses the GPS telemetry XLSX files only. GrapeSLAM records
individual flights, so ``external_mobility.py`` constructs scheduling traces by
normalised-progress synchronisation; this is external mobility transfer, not a
measured concurrent multi-UAV wireless trace.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from urllib.request import urlopen, urlretrieve


RECORD = "https://zenodo.org/api/records/14979685"
OUT = Path(__file__).resolve().parent / "external_data" / "grapeslam"


def record():
    with urlopen(RECORD) as response:
        return json.load(response)


def telemetry_files(metadata):
    return [f for f in metadata["files"] if f["key"].lower().endswith(".xlsx")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="check local files only")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.verify:
        found = sorted(OUT.glob("*.xlsx"))
        if len(found) < 24:
            raise SystemExit(f"Need 24 GrapeSLAM XLSX files in {OUT}; found {len(found)}")
        print(f"verified {len(found)} XLSX telemetry files in {OUT}")
        return
    metadata = record()
    files = telemetry_files(metadata)
    if len(files) < 24:
        raise SystemExit(f"Unexpected record content: found {len(files)} XLSX files")
    for item in files:
        target = OUT / item["key"]
        if target.exists() and target.stat().st_size == item["size"]:
            continue
        print(f"downloading {item['key']}", flush=True)
        urlretrieve(item["links"]["content"], target)
    print(f"ready: {len(list(OUT.glob('*.xlsx')))} telemetry files; source DOI 10.5281/zenodo.14979685")


if __name__ == "__main__":
    main()
