# Image-GS Autoresearch Setup

This workspace is set up so an autonomous coding agent can iterate on [image_gs.py](/Users/ace/projects/zentryimg/image_gs.py) using a fixed compression-vs-fidelity benchmark.

The upstream `karpathy/autoresearch` repository has been cloned into `autoresearch/` for reference, but the active research loop for this project runs from the root of this workspace.

## Files that matter

- `image_gs.py` — the only file the research agent should modify.
- `benchmark_image_gs.py` — fixed evaluation harness. Do not modify during experiments.
- `program.md` — instructions for the autonomous research loop.
- `results.tsv` — untracked experiment log written by the agent.

## Objective

The benchmark is tuned for your stated goal:

- Keep `gaussians.npz` small.
- Preserve full-resolution visual fidelity.

The fixed benchmark evaluates two inputs:

- `monet.jpg`
- `complex_test.png`

For each case it measures:

- `gaussian_bytes`
- `fullres_psnr`
- `fullres_ssim`

It then computes an `objective_score` where lower is better:

`objective_score = gaussian_bytes / (fullres_psnr * fullres_ssim^2)`

This biases toward smaller output files, but punishes quality collapse.

## Quick start

Run a smoke test:

```bash
python3 benchmark_image_gs.py --smoke
```

Run the full fixed benchmark:

```bash
python3 benchmark_image_gs.py
```

Launch the autonomous loop with your coding agent from this directory and point it at `program.md`.
