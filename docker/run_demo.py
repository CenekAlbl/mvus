#!/usr/bin/env python3
"""Headless demo for MultiViewUnsynch (IROS 2020, Li et al.).

Runs the upstream pipeline (multiviewunsynch/main.py) on one or more
configurations of the drone-tracking-datasets and compares the 3D trajectory
error after similarity alignment to RTK ground truth with Table IV of the paper.

Environment variables:
  MVUS_CASES    space-separated list of <dataset>:<variant>, variant one of
                spline, spline_rs, ke, ke_rs, f, f_rs (default "1:spline 1:f_rs")
  MVUS_DATA     dataset root (default /data/drone-tracking-datasets)
  MVUS_OUT      output directory for pickles and logs (default: a tempfile dir)
  MVUS_TOL      PASS if mean error <= TOL * paper mean (default 1.5)
"""
import json
import os
import re
import subprocess  # nosec B404
import sys
import tempfile
import time

REPO = os.environ.get("MVUS_REPO", "/opt/mvus")
DATA = os.environ.get("MVUS_DATA", "/data/drone-tracking-datasets")
TOL = float(os.environ.get("MVUS_TOL", "1.5"))
CASES = os.environ.get("MVUS_CASES", "1:spline 1:f_rs").split()

SUFFIX = {"spline": "", "spline_rs": "_rs", "ke": "_ke", "ke_rs": "_ke_rs",
          "f": "_f", "f_rs": "_f_rs"}
# Five of the six Feb 2020 dataset-4 configs (all but config_dataset4.json) list
# detections cam0..cam6 next to the calibrations mate7, mate10, gopro3, p20pro,
# sony5100, sonyG, sony5n, but the files are numbered as in dataset4/cameras.txt
# (cam0 = gopro3, cam2 = mate7, ...). config_dataset4.json and the mvus README
# example use the matching order below.
DETECTION_ORDER = {4: [2, 3, 0, 1, 4, 5, 6]}
# Table IV of the paper: (mean, median) 3D error in cm.
PAPER = {
    1: {"spline": (7.6, 6.3), "spline_rs": (7.5, 6.3), "ke": (7.5, 6.2),
        "ke_rs": (7.4, 6.2), "f": (7.5, 6.3), "f_rs": (7.3, 6.1)},
    2: {"spline": (14.4, 12.1), "spline_rs": (14.3, 12.2), "ke": (14.2, 12.0),
        "ke_rs": (14.1, 12.1), "f": (14.3, 12.2), "f_rs": (14.2, 12.3)},
    3: {"spline": (16.8, 11.4), "spline_rs": (16.2, 11.5), "ke": (16.6, 11.3),
        "ke_rs": (16.1, 11.6), "f": (16.6, 11.8), "f_rs": (16.4, 12.1)},
    4: {"spline": (38.9, 31.7), "spline_rs": (38.2, 30.2), "ke": (38.6, 29.8),
        "ke_rs": (38.0, 30.1), "f": (37.6, 29.6), "f_rs": (35.9, 29.7)},
}


def local_path(path):
    marker = "/drone-tracking-datasets/"
    if os.path.isabs(path) and marker in path:
        return os.path.join(DATA, path.split(marker, 1)[1])
    return path


def run_case(case, out_dir):
    ds, variant = case.split(":")
    ds = int(ds)
    ds_dir = os.path.join(DATA, "dataset%d" % ds)
    with open(os.path.join(ds_dir, "config_dataset%d%s.json" % (ds, SUFFIX[variant]))) as f:
        cfg = json.load(f)
    tag = "dataset%d_%s" % (ds, variant)
    # Some configs (dataset 2) carry the authors' absolute paths; map them to DATA.
    inputs = cfg["necessary inputs"]
    for key in ("path_detections", "path_cameras"):
        inputs[key] = [local_path(p) for p in inputs[key]]
    if ds in DETECTION_ORDER:
        inputs["path_detections"] = ["detections/cam%d.txt" % c for c in DETECTION_ORDER[ds]]
    gt = cfg.get("optional inputs", {}).get("ground_truth")
    if gt and gt.get("filepath"):
        gt["filepath"] = local_path(gt["filepath"])
    cfg["settings"]["path_output"] = os.path.join(out_dir, tag + ".pkl")
    # The Feb 2020 dataset configs predate these settings keys of the final code;
    # fill them with the defaults of the README example.
    for key, value in (("rs_bounds", False), ("motion_type", "F"), ("sync_method", "iter")):
        cfg["settings"].setdefault(key, value)
    cfg_path = os.path.join(out_dir, tag + ".json")
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)

    print("[demo] === %s (%d cameras) ===" % (tag, len(cfg["necessary inputs"]["path_detections"])), flush=True)
    t0 = time.time()
    proc = subprocess.run([sys.executable, os.path.join(REPO, "multiviewunsynch", "main.py"), cfg_path],
                          cwd=ds_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          universal_newlines=True, check=False)  # nosec B603
    dt = time.time() - t0
    with open(os.path.join(out_dir, tag + ".log"), "w") as f:
        f.write(proc.stdout)
    lines = proc.stdout.splitlines()
    for line in lines:
        if line.startswith("Mean error of each camera after second BA") or "error (distance)" in line:
            print("[demo]   " + line.strip(), flush=True)
    mean = re.search(r"mean error \(distance\) is ([0-9.]+) meter", proc.stdout)
    median = re.search(r"median error \(distance\) is ([0-9.]+) meter", proc.stdout)
    if proc.returncode != 0 or not mean or "Finished!" not in proc.stdout:
        print("\n".join(lines[-15:]))
        print("[demo] %s: FAILED (exit %d)" % (tag, proc.returncode))
        return False
    mean_cm, median_cm = 100 * float(mean.group(1)), 100 * float(median.group(1))
    p_mean, p_median = PAPER[ds][variant]
    ok = mean_cm <= TOL * p_mean
    print("[demo] %s: mean %.1f cm, median %.1f cm (paper Table IV: mean %.1f, median %.1f) "
          "in %.0f s -> %s" % (tag, mean_cm, median_cm, p_mean, p_median, dt, "ok" if ok else "too high"),
          flush=True)
    return ok


def main():
    out_dir = os.environ.get("MVUS_OUT") or tempfile.mkdtemp(prefix="mvus_")
    os.makedirs(out_dir, exist_ok=True)
    results = [run_case(c, out_dir) for c in CASES]
    print("[demo] outputs in %s" % out_dir)
    print("[demo] %d/%d cases within %.1fx paper mean error" % (sum(results), len(results), TOL))
    print("[demo] RESULT: %s" % ("PASS" if all(results) else "FAIL"))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
