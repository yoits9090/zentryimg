import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image

import image_gs


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = ROOT / "research_runs" / "latest"

FULL_CASES = [
    {
        "name": "monet",
        "input": "monet.jpg",
        "num_gaussians": 1000,
        "iterations": 80,
        "max_dim": 320,
        "quant_bits": 10,
        "preview_quality": 88,
        "add_steps": 10,
        "add_times": 2,
        "post_steps": 60,
    },
    {
        "name": "complex",
        "input": "complex_test.png",
        "num_gaussians": 800,
        "iterations": 60,
        "max_dim": 256,
        "quant_bits": 10,
        "preview_quality": 88,
        "add_steps": 10,
        "add_times": 2,
        "post_steps": 40,
    },
]

SMOKE_CASES = [
    {
        "name": "smoke",
        "input": "test_image.png",
        "num_gaussians": 256,
        "iterations": 20,
        "max_dim": 256,
        "quant_bits": 10,
        "preview_quality": 85,
        "add_steps": 5,
        "add_times": 2,
        "post_steps": 10,
    }
]


def objective_score(gaussian_bytes, psnr, ssim):
    quality = max(psnr, 1e-6) * max(ssim, 1e-6) * max(ssim, 1e-6)
    return float(gaussian_bytes) / quality


def load_rgb_tensor(image_path):
    image = Image.open(image_path).convert("RGB")
    tensor = image_gs.image_to_tensor(image)
    return image, tensor


def run_case(case, output_root, timeout_seconds):
    case_output_dir = output_root / case["name"]
    if case_output_dir.exists():
        shutil.rmtree(case_output_dir)
    case_output_dir.mkdir(parents=True, exist_ok=True)

    log_path = case_output_dir / "run.log"
    cmd = [
        sys.executable,
        "-u",
        "image_gs.py",
        "--input",
        case["input"],
        "--output_dir",
        str(case_output_dir),
        "--num_gaussians",
        str(case["num_gaussians"]),
        "--iterations",
        str(case["iterations"]),
        "--save_every",
        str(case["iterations"]),
        "--eval_every",
        str(max(10, case["iterations"] // 4)),
        "--max_dim",
        str(case["max_dim"]),
        "--add_steps",
        str(case["add_steps"]),
        "--add_times",
        str(case["add_times"]),
        "--post_steps",
        str(case["post_steps"]),
        "--quant_bits",
        str(case["quant_bits"]),
        "--preview_format",
        "webp",
        "--preview_quality",
        str(case["preview_quality"]),
    ]

    started = time.time()
    with log_path.open("w", encoding="utf-8") as log_file:
        try:
            proc = subprocess.run(
                cmd,
                cwd=ROOT,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "name": case["name"],
                "status": "timeout",
                "seconds": round(time.time() - started, 2),
                "log_path": str(log_path),
            }

    elapsed = round(time.time() - started, 2)
    npz_path = case_output_dir / "gaussians.npz"
    if proc.returncode != 0 or not npz_path.exists():
        return {
            "name": case["name"],
            "status": "crash",
            "returncode": proc.returncode,
            "seconds": elapsed,
            "log_path": str(log_path),
        }

    original_image, original_tensor = load_rgb_tensor(ROOT / case["input"])
    width, height = original_image.size
    rendered = image_gs.load_and_render(npz_path, height=height, width=width, device="cpu").cpu()
    rendered = rendered.clamp(0, 1)

    psnr = image_gs.compute_psnr(rendered, original_tensor)
    ssim = image_gs.compute_ssim(rendered, original_tensor).item()
    gaussian_bytes = npz_path.stat().st_size

    final_preview = case_output_dir / "final.webp"
    fullres_preview = case_output_dir / "final_fullres.webp"
    comparison_preview = case_output_dir / "comparison_fullres.webp"

    result = {
        "name": case["name"],
        "status": "ok",
        "input": case["input"],
        "seconds": elapsed,
        "gaussian_bytes": gaussian_bytes,
        "gaussian_kib": round(gaussian_bytes / 1024.0, 2),
        "fullres_psnr": round(psnr, 4),
        "fullres_ssim": round(ssim, 6),
        "objective_score": round(objective_score(gaussian_bytes, psnr, ssim), 6),
        "compression_ratio": round((ROOT / case["input"]).stat().st_size / max(gaussian_bytes, 1), 4),
        "log_path": str(log_path),
        "gaussians_path": str(npz_path),
        "final_preview_path": str(final_preview) if final_preview.exists() else None,
        "final_fullres_preview_path": str(fullres_preview) if fullres_preview.exists() else None,
        "comparison_fullres_path": str(comparison_preview) if comparison_preview.exists() else None,
    }
    return result


def aggregate_results(case_results):
    ok_results = [case for case in case_results if case["status"] == "ok"]
    aggregate = {
        "status": "ok" if len(ok_results) == len(case_results) else "crash",
        "cases_run": len(case_results),
        "cases_ok": len(ok_results),
    }
    if not ok_results:
        aggregate["objective_score"] = None
        return aggregate

    total_gaussian_bytes = sum(case["gaussian_bytes"] for case in ok_results)
    avg_psnr = sum(case["fullres_psnr"] for case in ok_results) / len(ok_results)
    avg_ssim = sum(case["fullres_ssim"] for case in ok_results) / len(ok_results)
    avg_objective = sum(case["objective_score"] for case in ok_results) / len(ok_results)

    aggregate.update(
        {
            "objective_score": round(avg_objective, 6),
            "avg_psnr": round(avg_psnr, 4),
            "avg_ssim": round(avg_ssim, 6),
            "total_gaussian_bytes": total_gaussian_bytes,
            "total_gaussian_kib": round(total_gaussian_bytes / 1024.0, 2),
        }
    )
    return aggregate


def write_summary(output_root, payload):
    lines = []
    aggregate = payload["aggregate"]
    lines.append(f"status: {aggregate['status']}")
    lines.append(f"objective_score: {aggregate.get('objective_score')}")
    lines.append(f"avg_psnr: {aggregate.get('avg_psnr')}")
    lines.append(f"avg_ssim: {aggregate.get('avg_ssim')}")
    lines.append(f"total_gaussian_kib: {aggregate.get('total_gaussian_kib')}")
    for case in payload["cases"]:
        lines.append("")
        lines.append(f"[{case['name']}]")
        for key in [
            "status",
            "seconds",
            "gaussian_kib",
            "fullres_psnr",
            "fullres_ssim",
            "objective_score",
            "compression_ratio",
            "log_path",
        ]:
            if key in case:
                lines.append(f"{key}: {case[key]}")
    summary_path = output_root / "summary.txt"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Fixed benchmark harness for image_gs.py")
    parser.add_argument("--smoke", action="store_true", help="Run a fast smoke test instead of the full benchmark")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Directory for benchmark artifacts",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=None,
        help="Per-case timeout in seconds",
    )
    args = parser.parse_args()

    cases = SMOKE_CASES if args.smoke else FULL_CASES
    timeout_seconds = args.timeout_seconds if args.timeout_seconds is not None else (300 if args.smoke else 900)

    output_root = args.output_root.resolve()
    if output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    all_started = time.time()
    case_results = [run_case(case, output_root, timeout_seconds) for case in cases]
    payload = {
        "mode": "smoke" if args.smoke else "full",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "total_seconds": round(time.time() - all_started, 2),
        "cases": case_results,
        "aggregate": aggregate_results(case_results),
    }

    metrics_path = output_root / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_summary(output_root, payload)
    print(json.dumps(payload, indent=2))

    if payload["aggregate"]["status"] != "ok":
        sys.exit(1)


if __name__ == "__main__":
    main()
