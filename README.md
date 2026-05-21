# zentryimg

Image-GS style image reconstruction with 2D Gaussians.

This repository contains a self-contained Python implementation for fitting an
image with a compact set of 2D Gaussians, then rendering previews or loading the
saved Gaussian package later. It is designed to run on Apple Silicon via MPS,
CUDA, or CPU without a custom rasterizer.

## Features

- Content-adaptive Gaussian initialization.
- Progressive error-guided Gaussian insertion.
- Top-k normalized Gaussian splatting.
- Quantized `.npz` Gaussian packages.
- WEBP, JPEG, or PNG preview rendering.
- Fixed benchmark harness for compression-vs-fidelity experiments.

## Setup

Requires Python 3.9 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Usage

Fit an image and write outputs to `output/`:

```bash
python image_gs.py --input test_image.png --output_dir output --num_gaussians 1000 --iterations 200
```

The output directory includes:

- `gaussians.npz`: quantized Gaussian representation.
- `final.webp`: final render at training resolution.
- `final_fullres.webp`: final render at original resolution.
- `comparison_fullres.webp`: side-by-side original and rendered image.

Run a quick benchmark smoke test:

```bash
python benchmark_image_gs.py --smoke
```

Run the full fixed benchmark:

```bash
python benchmark_image_gs.py
```

## Research Harness

`benchmark_image_gs.py` evaluates compression size and full-resolution fidelity
for the bundled sample images. `program.md` documents the autonomous research
loop that produced this version.

Generated outputs, benchmark logs, and experiment result files are ignored by
git.
