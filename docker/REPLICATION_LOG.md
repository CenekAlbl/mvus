---
venue: IROS
year: 2020
repo: CenekAlbl__mvus
url: https://github.com/CenekAlbl/mvus
commit: 89106fb
paper: Reconstruction of 3D flight trajectories from ad-hoc camera networks
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/fetch_data.py, docker/run_demo.py
base_image: python:3.8-slim-bullseye
gpu_required: "no"
data: downloaded drone-tracking-datasets@6d077da6 detections, RTK ground truth, calibrations and configs (~3 MB, no videos)
demo: Full mvus pipeline (sync, incremental SfM, BA with RS and motion priors) on paper dataset 1 (spline and least-force+RS), 3D error after alignment to RTK ground truth vs Table IV
run_command: docker build -t osrr/cenekalbl__mvus:demo . && docker run --rm -e NVIDIA_VISIBLE_DEVICES=void osrr/cenekalbl__mvus:demo
result: success
result_detail: "Default demo dataset 1 spline/f_rs mean 7.5/7.5 cm (paper 7.6/7.3), RESULT: PASS; full Table IV sweep: datasets 1-3 all 18 variants within 0.6 cm of the paper means; dataset 4 5/6 variants 38.5-47.9 cm vs paper 35.9-38.9 cm, spline w/o RS 72.8 cm vs 38.9"
fixes: dataset HEAD has manual labels in another column order, so fetch the Feb 2020 commit used by the paper; fill rs_bounds/motion_type/sync_method missing from the old configs; map the authors' absolute /scratch2 paths in the dataset-2 configs; reorder detections in 5 of 6 dataset-4 configs (README order); opencv-python-headless 4.5.5 instead of 4.2 (libgthread missing in slim); no apt (bullseye-security 404s), data fetch in Python
image_size: 464 MB
build_minutes: 1
work_minutes: 95
date: "2026-12-12"
---

## Summary

MultiViewUnsynch (mvus) reconstructs the 3D trajectory of a flying drone from 2D detections in several
unsynchronized consumer cameras with known intrinsics. It estimates the camera poses, the time scale and offset of
each camera, the rolling-shutter read-out and a spline trajectory. The bundle adjustment can add least-kinetic-energy
or least-force motion priors. The code is pure Python and runs on CPU only.

The demo fetches the paper's own data from the authors' drone-tracking-datasets repository: detections, RTK ground
truth, calibrations and the per-variant config files, about 3 MB. It runs the upstream `main.py` unchanged and compares
the mean 3D error after similarity alignment with Table IV of the paper. The default run (dataset 1, two variants)
takes about 45 s and prints `RESULT: PASS`.

A full sweep of Table IV (4 datasets x 6 variants) reproduces datasets 1 to 3 almost exactly. Dataset 4, the hardest
one, comes close for 5 of the 6 variants. The spline-only variant without rolling shutter is about twice the paper's
error with the archived config.

**How the paper was identified:** the index had no title, URL or DOI. The mvus README says "please cite
[our paper](https://arxiv.org/abs/2003.04784)". arXiv 2003.04784 is "Reconstruction of 3D flight trajectories from
ad-hoc camera networks" by J. Li, J. Murray, D. Ismaili, K. Schindler and C. Albl. Its arXiv comment reads "IROS 2020
camera ready version". The README credits the same people (Jingtong Li, Jesse Murray, Cenek Albl, Konrad Schindler,
ETH Zurich). The paper's Table IV matches the six config variants per dataset in the authors' dataset repository. I
am confident in this identification.

## Repository

- `multiviewunsynch/main.py <config.json>` is the entry point. It runs `create_scene`, cut detections, the time shift
  from the corresponding frames, the initial two-view trajectory and the spline. It then loops over the cameras
  (bundle adjustment, outlier removal, second bundle adjustment, PnP for the next camera, triangulation), aligns the
  result to ground truth (`analysis/compare_gt.align_gt`, which prints the mean and median error in metres) and
  pickles the `Scene`.
- `reconstruction/common.py` (the `Scene` class with the BA and its sparse Jacobian), `epipolar.py` and
  `synchronization.py`; `tools/`; `thirdparty/transformation.py`.
- There are no tests, no requirements file, no Dockerfile and no bundled data. `config.json` is an empty template.
  The last commit is from June 2021.
- The data is in [CenekAlbl/drone-tracking-datasets](https://github.com/CenekAlbl/drone-tracking-datasets), 36 GB
  with the videos. Only the detection text files, `trajectory/rtk.txt`, the calibration JSONs and the configs are
  needed.

## Steps

1. I read the README, `main.py` and `create_scene`. Detections are read with `np.loadtxt(path, usecols=(2,0,1))`,
   that is in `x y frame` order.
2. **Data version.** At its current HEAD, the dataset repository has manual labels: a header row `frame no. x y`
   followed by `frame x y` rows. `create_scene` cannot read these as they are. Its git history shows that commit
   `6d077da6` (2020-02-21, "added dataset 4 ground truth, detections and config files") holds the automatic
   detections in `x y frame ...` order and the configs `config_datasetN{,_rs,_ke,_ke_rs,_f,_f_rs}.json`. These are
   exactly the six Table IV columns: spline, least kinetic energy and least force, each with and without rolling
   shutter. In April 2020 the automatic detections were removed. `docker/fetch_data.py` downloads the 65 needed files
   from that commit (3.2 MB).
3. **Image.** I used `python:3.8-slim-bullseye` with numpy 1.19.5, scipy 1.5.4 and matplotlib 3.3.4. The code uses
   `np.asfarray`, which is gone in NumPy 2.
   - My first version installed curl with apt. That failed with a 404 from `bullseye-security`, so I dropped apt and
     wrote the fetcher in Python with urllib.
   - `opencv-python-headless==4.2.0.34` failed on import with `ImportError: libgthread-2.0.so.0`. I switched to
     4.5.5.64, which bundles its libraries.
   - The build takes about 30 s and the image is 464 MB. It runs as the non-root user `mvus`.
4. **Missing config keys.** The first run stopped with `KeyError: 'rs_bounds'`. The Feb 2020 configs predate the
   `rs_bounds` and `motion_type` keys that the final code requires. `run_demo.py` fills them with the README
   defaults: `false` and `"F"` (the motion type is only used when `motion_reg` is true). It also fills
   `sync_method: iter`, which is unused because `cf_exact` is true. After this, dataset 1 gave 7.5 cm against the
   paper's 7.6 cm.
5. **Dataset 2** failed with `OSError: /scratch2/dev/drone-tracking-datasets/dataset2/detections/cam0.txt not found`,
   because its configs use the authors' absolute paths. `run_demo.py` maps any `.../drone-tracking-datasets/...` path
   to the local copy.
6. **Dataset 4.** `spline_rs` and `ke` crashed in `align_gt` (`affine_matrix_from_points: input arrays are of wrong
   shape`).
   - Cause: five of the six dataset-4 configs list `detections/cam0..cam6` next to the calibrations mate7, mate10,
     gopro3, ... But the detection files are numbered as in `dataset4/cameras.txt` (cam0 = gopro3, cam2 = mate7). For
     example, cam0.txt has frame ids up to 26734, which fits the 60 fps GoPro, not the 30 fps Mate 7.
   - `config_dataset4.json` itself, and the example config in the mvus README, use the order cam2, cam3, cam0, cam1,
     cam4, cam5, cam6. This order also fits the corresponding frames, which equal row "ref cam 2" of the dataset's
     ground-truth beta table. `run_demo.py` forces this order for dataset 4.
7. **Full sweep.** I ran all 24 cases, one container per dataset, on CPU with `OMP_NUM_THREADS=4`. See the Result
   section.
8. **Determinism.** I ran `dataset4_spline` (72.8 cm) a second time and got identical numbers to 5 digits. The RANSAC
   steps use unseeded `np.random`, but the result did not change in practice. The default demo also gave the same
   numbers in all three runs.
9. **README settings for dataset 4 f_rs.** As a cross-check, I ran dataset 4 f_rs with the settings of the README
   example: `init_rs: [0.6,0.75,0.5,0.1,0.1,0.1,0.1]` and `motion_weights: 1e4`, instead of the archived `init_rs: 1`
   and `1000`. It gave **mean 39.1 cm, median 31.8 cm**, against the paper's 35.9 / 29.7. The archived config gave
   47.9 / 36.7.
10. Code hygiene: `pyflakes` and `bandit` are clean on `docker/*.py`. The subprocess call is annotated `# nosec`
    because it runs the fixed `main.py`.

## Result

Default demo (`docker run --rm -e NVIDIA_VISIBLE_DEVICES=void osrr/cenekalbl__mvus:demo`, ~45 s):

```
[demo] === dataset1_spline (4 cameras) ===
[demo]   Mean error of each camera after second BA:     [1.1996 1.1401 0.8746 1.3556]
[demo]   The mean error (distance) is 0.07538 meter
[demo]   The median error (distance) is 0.06262 meter
[demo] dataset1_spline: mean 7.5 cm, median 6.3 cm (paper Table IV: mean 7.6, median 6.3) in 21 s -> ok
[demo] === dataset1_f_rs (4 cameras) ===
[demo]   Mean error of each camera after second BA:     [1.2091 1.1361 0.8684 1.3526]
[demo]   The mean error (distance) is 0.07456 meter
[demo]   The median error (distance) is 0.06188 meter
[demo] dataset1_f_rs: mean 7.5 cm, median 6.2 cm (paper Table IV: mean 7.3, median 6.1) in 32 s -> ok
[demo] 2/2 cases within 1.5x paper mean error
[demo] RESULT: PASS
```

Full Table IV sweep (`MVUS_CASES="<d>:spline <d>:spline_rs <d>:ke <d>:ke_rs <d>:f <d>:f_rs"`). Each cell gives the
mean / median 3D error in cm, as replication (paper):

| Dataset | spline | spline RS | KE | KE RS | F | F RS |
|---|---|---|---|---|---|---|
| 1 | 7.5/6.3 (7.6/6.3) | 7.6/6.4 (7.5/6.3) | 7.6/6.3 (7.5/6.2) | 7.6/6.4 (7.4/6.2) | 7.5/6.2 (7.5/6.3) | 7.5/6.2 (7.3/6.1) |
| 2 | 14.3/12.1 (14.4/12.1) | 14.3/11.9 (14.3/12.2) | 14.4/12.3 (14.2/12.0) | 14.2/11.8 (14.1/12.1) | 14.6/12.5 (14.3/12.2) | 14.8/12.8 (14.2/12.3) |
| 3 | 16.8/11.5 (16.8/11.4) | 16.7/12.0 (16.2/11.5) | 16.8/11.4 (16.6/11.3) | 16.7/12.1 (16.1/11.6) | 16.6/11.8 (16.6/11.8) | 16.5/12.0 (16.4/12.1) |
| 4 | 72.8/41.5 (38.9/31.7) | 38.5/30.7 (38.2/30.2) | 39.4/29.6 (38.6/29.8) | 41.0/31.0 (38.0/30.1) | 39.7/31.3 (37.6/29.6) | 47.9/36.7 (35.9/29.7); README settings 39.1/31.8 |

Run times per variant: dataset 1/2 about 20-40 s, dataset 3 about 8.5-10 min, dataset 4 about 3-6 min.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/CenekAlbl__mvus.git
cd CenekAlbl__mvus
docker build -t osrr/cenekalbl__mvus:demo .        # downloads ~3 MB of dataset files at build time
docker run --rm -e NVIDIA_VISIBLE_DEVICES=void osrr/cenekalbl__mvus:demo
# other datasets / variants (1-4; spline spline_rs ke ke_rs f f_rs), keep pickles and logs in ./out
mkdir -p out && chmod 777 out
docker run --rm -e NVIDIA_VISIBLE_DEVICES=void -e MVUS_CASES="3:spline 4:spline_rs" \
  -e MVUS_OUT=/out -v "$PWD/out:/out" osrr/cenekalbl__mvus:demo
```

`NVIDIA_VISIBLE_DEVICES=void` only matters on hosts whose default Docker runtime is nvidia. No GPU is needed.

## Limitations / notes

- The data is the Feb 2020 snapshot of the dataset repository, pinned by commit, which matches the paper's
  automatic detections. The current manual labels (another column order plus a header row) are not used.
- Three kinds of local fixes to the authors' archived configs are made at run time, without editing any upstream
  file:
  - missing keys are filled in;
  - the authors' absolute paths in the dataset-2 configs are mapped to the local copy;
  - the detection order is fixed in five dataset-4 configs.
- Dataset 4 spline without RS (`config_dataset4.json`, which already had the right order) gives a 72.8 cm mean
  against the paper's 38.9 cm. The median (41.5 cm) is less affected. In this run one camera ends with a `nan` mean
  reprojection error, so one bad camera addition inflates the error. The result is deterministic across runs. The
  paper probably used slightly different settings or code for this cell. All other dataset 4 variants are within
  1-3 cm of the paper with the README order, except F RS with the archived config. With the README example's
  settings, F RS gives 39.1 cm against the paper's 35.9 cm.
- The visualisation code (matplotlib 3D plots) is not exercised; the run is headless with `MPLBACKEND=Agg`.
  `SyntaxWarning: "is" with a literal` messages come from the upstream code on Python 3.8 and are harmless.
- Dataset 5 (from another paper's data, Table V) is not part of the authors' repository snapshot and was not run.
