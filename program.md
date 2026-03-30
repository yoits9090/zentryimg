# image-gs autoresearch

This workspace is configured so you can autonomously improve the compression-vs-fidelity behavior of `image_gs.py`.

The human preference is explicit: **small output size, high fidelity upkeep**.

## Setup

To set up a new autonomous run:

1. Propose a run tag based on today's date, for example `mar30-image-gs`.
2. Initialize a fresh branch named `autoresearch/<tag>` from the current branch.
3. Read these files for full context:
   - `README.md`
   - `program.md`
   - `benchmark_image_gs.py`
   - `image_gs.py`
4. Confirm that `results.tsv` exists with the header row.
5. Confirm that the benchmark assets exist:
   - `monet.jpg`
   - `complex_test.png`
6. Start with a baseline run before making any changes.

## Scope

You may modify:

- `image_gs.py`

You must not modify during experiments:

- `benchmark_image_gs.py`
- `program.md`
- `README.md`
- benchmark input images
- the output comparison rule below

The directory `autoresearch/` is only an upstream reference clone. Ignore it unless you need inspiration.

## Benchmark

Run the fixed benchmark like this:

```bash
python3 benchmark_image_gs.py > autoresearch_run.log 2>&1
```

The benchmark writes:

- `research_runs/latest/metrics.json`
- `research_runs/latest/summary.txt`
- `research_runs/latest/<case>/run.log`

The benchmark evaluates two fixed cases and computes a lower-is-better `objective_score`:

`objective_score = gaussian_bytes / (fullres_psnr * fullres_ssim^2)`

The aggregate result is the mean of the two per-case objective scores.

## Logging results

`results.tsv` is tab-separated and must stay untracked by git.

Columns:

```text
commit	objective_score	avg_psnr	avg_ssim	total_gaussian_kib	status	description
```

Status must be one of:

- `keep`
- `discard`
- `crash`

## Keep or discard rule

Primary rule:

- Keep a change if `objective_score` is lower than the current best.

Quality guardrail:

- If `avg_psnr` drops by more than `0.25 dB` or `avg_ssim` drops by more than `0.003`, only keep the change if `objective_score` improves by at least `8%`.

Interpretation:

- Small file-size wins are good.
- Quality regressions are acceptable only when the size reduction is clearly meaningful.
- Catastrophic quality loss is never a win.

## Experiment loop

Loop forever until manually interrupted:

1. Check git state and identify the current best commit.
2. Edit `image_gs.py` with one focused idea.
3. Commit the change.
4. Run the benchmark.
5. Read `research_runs/latest/metrics.json`.
6. If the benchmark crashed, inspect the relevant `run.log`, record a `crash`, and revert to the previous best commit unless the fix is trivial.
7. Append a row to `results.tsv`.
8. If the result should be kept, advance the branch.
9. If not, hard reset only your own experiment commit and return to the last kept commit.

## Suggested idea areas

- Better progressive Gaussian allocation under a tight byte budget.
- More compression-efficient parameter quantization and packing.
- Loss reweighting that preserves edges and structure at lower Gaussian counts.
- Initialization schemes that spend parameters on high-detail regions first.
- Rendering changes that improve fidelity without increasing stored parameter count.

## Important constraints

- Do not ask the human whether to continue once the loop starts.
- Do not modify generated output directories by hand.
- Do not treat preview image size as the primary metric. The target is `gaussians.npz` size with preserved full-resolution quality.
- Prefer simpler changes when results are close.
