# MultiViewUnsynch (mvus): 3D trajectory reconstruction of a flying drone from
# multiple unsynchronized, uncalibrated-pose cameras (Li, Murray, Ismaili,
# Schindler, Albl: "Reconstruction of 3D flight trajectories from ad-hoc camera
# networks", IROS 2020, arXiv:2003.04784).
#
# Build:
#   docker build -t osrr/cenekalbl__mvus:demo .
# Demo (CPU only; reconstructs dataset 1 twice - plain spline and least-force +
# rolling-shutter - and compares the error to RTK ground truth with Table IV):
#   docker run --rm --name osrr_mvus -e NVIDIA_VISIBLE_DEVICES=void osrr/cenekalbl__mvus:demo
# Other datasets/variants (dataset 1-4; spline, spline_rs, ke, ke_rs, f, f_rs):
#   docker run --rm -e MVUS_CASES="2:spline 4:f_rs" osrr/cenekalbl__mvus:demo
# Keep the result pickles:
#   docker run --rm -e MVUS_OUT=/out -v "$PWD/out:/out" osrr/cenekalbl__mvus:demo
#
# Data: detections, RTK ground truth, calibrations and configs from
# github.com/CenekAlbl/drone-tracking-datasets at commit 6d077da6 (Feb 2020,
# the version used in the paper; ~3 MB, fetched at build time; no videos).
FROM python:3.8-slim-bullseye

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg

# Versions of the code's era (2020): np.asfarray etc. are gone in NumPy 2.
RUN pip install numpy==1.19.5 scipy==1.5.4 matplotlib==3.3.4 opencv-python-headless==4.5.5.64

COPY docker/fetch_data.py /opt/mvus/docker/fetch_data.py
RUN python /opt/mvus/docker/fetch_data.py /data/drone-tracking-datasets

COPY multiviewunsynch /opt/mvus/multiviewunsynch
COPY docker/run_demo.py /opt/mvus/docker/run_demo.py

RUN useradd -m mvus
USER mvus
WORKDIR /home/mvus
CMD ["python", "/opt/mvus/docker/run_demo.py"]
