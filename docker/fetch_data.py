#!/usr/bin/env python3
"""Download the small, non-video part of CenekAlbl/drone-tracking-datasets.

Fetches the 2D detections, RTK ground truth, camera calibrations and the
per-dataset config files at the commit matching the IROS 2020 paper (Feb 2020,
before the automatic detections were replaced by manual labels in a different
column order). About 3 MB in total.

Usage: fetch_data.py [DEST]   (default /data/drone-tracking-datasets)
"""
import os
import sys
import time
import urllib.request

COMMIT = os.environ.get("DTD_COMMIT", "6d077da63809b66c92751cdff6cc8701efb7fd0e")
BASE = "https://raw.githubusercontent.com/CenekAlbl/drone-tracking-datasets/" + COMMIT + "/"
CALIB = ["gopro3/gopro3", "iphone6/iphone6", "mate10/mate10_1", "mate10/mate10_2",
         "mate7/mate7", "mi9/mi9", "p20pro/p20pro", "sony5100/sony5100",
         "sony5n_1440x1080/sony5n_1440x1080", "sony5n_1920x1080/sony5n_1920x1080",
         "sonyG/sonyG_1", "sonyG/sonyG_2"]
NUM_CAMS = {1: 4, 2: 4, 3: 6, 4: 7}
VARIANTS = ["", "_rs", "_ke", "_ke_rs", "_f", "_f_rs"]


def file_list():
    files = ["calibration/%s.json" % c for c in CALIB]
    for d, n in NUM_CAMS.items():
        files += ["dataset%d/cameras.txt" % d, "dataset%d/trajectory/rtk.txt" % d]
        files += ["dataset%d/config_dataset%d%s.json" % (d, d, v) for v in VARIANTS]
        files += ["dataset%d/detections/cam%d.txt" % (d, c) for c in range(n)]
    return files


def fetch(url, path, retries=3):
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:  # nosec B310
                data = resp.read()
            with open(path, "wb") as f:
                f.write(data)
            return
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2)


def main():
    dest = sys.argv[1] if len(sys.argv) > 1 else "/data/drone-tracking-datasets"
    files = file_list()
    for rel in files:
        path = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fetch(BASE + rel, path)
    print("[fetch] %d files from drone-tracking-datasets@%s -> %s" % (len(files), COMMIT[:10], dest))


if __name__ == "__main__":
    main()
