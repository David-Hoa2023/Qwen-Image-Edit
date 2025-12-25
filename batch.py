#!/usr/bin/env python
"""
Qwen Image Edit 2511 - Batch Processing

Process multiple image editing jobs from a JSON configuration file.

Usage:
    python batch.py jobs.json --output-dir ./results
    python batch.py jobs.json -o ./results --verbose
"""

import os
import sys
import json
import argparse
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image

# Set HuggingFace cache to D: drive (more space)
os.environ["HF_HOME"] = "D:/AI_project/hf_cache"
os.environ["HF_HUB_CACHE"] = "D:/AI_project/hf_cache"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Qwen Image Edit 2511 - Batch Processing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Job file format (JSON):
{
  "jobs": [
    {
      "name": "job1",
      "images": ["input1.png", "input2.png"],
      "prompt": "Combine the two people",
      "steps": 40,
      "cfg": 4.0,
      "seed": 42
    },
    {
      "name": "job2",
      "images": ["photo.png"],
      "prompt": "Add dramatic lighting"
    }
  ],
  "defaults": {
    "steps": 40,
    "cfg": 4.0,
    "guidance": 1.0
  }
}
        """
    )

    parser.add_argument(
        "job_file",
        help="JSON file containing batch job definitions"
    )
    parser.add_argument(
        "-o", "--output-dir",
        default="./batch_output",
        help="Output directory for results (default: ./batch_output)"
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue processing remaining jobs if one fails"
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose output"
    )

    return parser.parse_args()


def load_jobs(job_file):
    """Load and validate jobs from JSON file."""
    with open(job_file, "r") as f:
        data = json.load(f)

    jobs = data.get("jobs", [])
    defaults = data.get("defaults", {})

    # Apply defaults to each job
    for job in jobs:
        job.setdefault("steps", defaults.get("steps", 40))
        job.setdefault("cfg", defaults.get("cfg", 4.0))
        job.setdefault("guidance", defaults.get("guidance", 1.0))
        job.setdefault("seed", defaults.get("seed", -1))

    return jobs


def process_job(pipeline, job, output_dir, verbose=False):
    """Process a single job and return result."""
    name = job.get("name", "unnamed")
    images_paths = job.get("images", [])
    prompt = job.get("prompt", "")

    if not images_paths:
        raise ValueError(f"Job '{name}': No images specified")
    if not prompt:
        raise ValueError(f"Job '{name}': No prompt specified")

    # Load images
    images = []
    for img_path in images_paths[:2]:  # Max 2 images
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Job '{name}': Image not found: {img_path}")
        images.append(Image.open(img_path))

    # Set seed
    seed = job.get("seed", -1)
    generator = torch.manual_seed(seed) if seed >= 0 else None

    # Prepare inputs
    inputs = {
        "image": images,
        "prompt": prompt,
        "generator": generator,
        "true_cfg_scale": job.get("cfg", 4.0),
        "negative_prompt": " ",
        "num_inference_steps": job.get("steps", 40),
        "guidance_scale": job.get("guidance", 1.0),
        "num_images_per_prompt": 1,
    }

    if verbose:
        print(f"  Prompt: {prompt}")
        print(f"  Steps: {inputs['num_inference_steps']}, CFG: {inputs['true_cfg_scale']}")

    # Clear CUDA cache
    torch.cuda.empty_cache()

    # Generate
    with torch.inference_mode():
        output = pipeline(**inputs)
        output_image = output.images[0]

    # Save output
    output_path = Path(output_dir) / f"{name}.png"
    output_image.save(output_path)

    # Cleanup
    torch.cuda.empty_cache()

    return str(output_path)


def main():
    args = parse_args()

    # Validate job file
    if not os.path.exists(args.job_file):
        print(f"Error: Job file not found: {args.job_file}", file=sys.stderr)
        sys.exit(1)

    # Load jobs
    try:
        jobs = load_jobs(args.job_file)
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in job file: {e}", file=sys.stderr)
        sys.exit(1)

    if not jobs:
        print("Error: No jobs found in job file", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(jobs)} job(s) from {args.job_file}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load model
    print("Loading model...")
    from diffusers import QwenImageEditPlusPipeline

    pipeline = QwenImageEditPlusPipeline.from_pretrained(
        "Qwen/Qwen-Image-Edit-2511",
        torch_dtype=torch.bfloat16
    )
    pipeline.enable_model_cpu_offload()
    pipeline.set_progress_bar_config(disable=not args.verbose)
    print("Model loaded.")

    # Process jobs
    results = {
        "completed": [],
        "failed": [],
        "start_time": datetime.now().isoformat(),
    }

    for i, job in enumerate(jobs, 1):
        name = job.get("name", f"job_{i}")
        print(f"\n[{i}/{len(jobs)}] Processing: {name}")

        try:
            output_path = process_job(pipeline, job, args.output_dir, args.verbose)
            results["completed"].append({
                "name": name,
                "output": output_path
            })
            print(f"  Done: {output_path}")

        except Exception as e:
            error_msg = str(e)
            results["failed"].append({
                "name": name,
                "error": error_msg
            })
            print(f"  Failed: {error_msg}", file=sys.stderr)

            if not args.continue_on_error:
                print("\nAborting batch processing due to error.", file=sys.stderr)
                break

    # Summary
    results["end_time"] = datetime.now().isoformat()

    print("\n" + "=" * 50)
    print("BATCH PROCESSING SUMMARY")
    print("=" * 50)
    print(f"Completed: {len(results['completed'])}/{len(jobs)}")
    print(f"Failed: {len(results['failed'])}/{len(jobs)}")

    if results["completed"]:
        print(f"\nOutputs saved to: {os.path.abspath(args.output_dir)}")

    if results["failed"]:
        print("\nFailed jobs:")
        for fail in results["failed"]:
            print(f"  - {fail['name']}: {fail['error']}")

    # Save results report
    report_path = Path(args.output_dir) / "batch_report.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
