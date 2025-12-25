#!/usr/bin/env python
"""
Qwen Image Edit 2511 - Command Line Interface

Usage:
    python cli.py --images input1.png input2.png --prompt "Edit description" --output result.png
    python cli.py -i image.png -p "Change background to sunset" -o edited.png --steps 50
"""

import os
import sys
import argparse
import torch
from PIL import Image

# Set HuggingFace cache to D: drive (more space)
os.environ["HF_HOME"] = "D:/AI_project/hf_cache"
os.environ["HF_HUB_CACHE"] = "D:/AI_project/hf_cache"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Qwen Image Edit 2511 - AI-powered image editing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s -i input.png -p "Add a hat" -o output.png
  %(prog)s --images img1.png img2.png -p "Combine both people" -o combined.png
  %(prog)s -i photo.jpg -p "Oil painting style" --steps 60 --cfg 5.0
        """
    )

    # Required arguments
    parser.add_argument(
        "-i", "--images",
        nargs="+",
        required=True,
        help="Input image path(s). Provide 1-2 images."
    )
    parser.add_argument(
        "-p", "--prompt",
        required=True,
        help="Editing prompt describing the desired changes"
    )

    # Optional arguments
    parser.add_argument(
        "-o", "--output",
        default="output.png",
        help="Output image path (default: output.png)"
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=40,
        help="Number of inference steps (default: 40)"
    )
    parser.add_argument(
        "--cfg", "--true-cfg-scale",
        type=float,
        default=4.0,
        dest="true_cfg_scale",
        help="True CFG scale (default: 4.0)"
    )
    parser.add_argument(
        "--guidance",
        type=float,
        default=1.0,
        help="Guidance scale (default: 1.0)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=-1,
        help="Random seed for reproducibility (-1 for random)"
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose output"
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Suppress all output except errors"
    )

    return parser.parse_args()


def log(message, verbose=True, quiet=False):
    """Print message if not in quiet mode."""
    if not quiet and verbose:
        print(message)


def main():
    args = parse_args()

    # Validate arguments
    if args.verbose and args.quiet:
        print("Error: Cannot use both --verbose and --quiet", file=sys.stderr)
        sys.exit(1)

    verbose = args.verbose or not args.quiet
    quiet = args.quiet

    # Validate input images
    for img_path in args.images:
        if not os.path.exists(img_path):
            print(f"Error: Input image not found: {img_path}", file=sys.stderr)
            sys.exit(1)

    if len(args.images) > 2:
        print("Warning: Only first 2 images will be used", file=sys.stderr)
        args.images = args.images[:2]

    log(f"Loading {len(args.images)} input image(s)...", verbose, quiet)

    # Load images
    images = [Image.open(img_path) for img_path in args.images]

    log("Loading model...", verbose, quiet)

    # Import here to avoid slow startup for --help
    from diffusers import QwenImageEditPlusPipeline

    # Load pipeline
    pipeline = QwenImageEditPlusPipeline.from_pretrained(
        "Qwen/Qwen-Image-Edit-2511",
        torch_dtype=torch.bfloat16
    )
    pipeline.enable_model_cpu_offload()
    pipeline.set_progress_bar_config(disable=quiet)

    log("Model loaded.", verbose, quiet)

    # Set seed
    generator = torch.manual_seed(args.seed) if args.seed >= 0 else None

    # Prepare inputs
    inputs = {
        "image": images,
        "prompt": args.prompt,
        "generator": generator,
        "true_cfg_scale": args.true_cfg_scale,
        "negative_prompt": " ",
        "num_inference_steps": args.steps,
        "guidance_scale": args.guidance,
        "num_images_per_prompt": 1,
    }

    log(f"Generating with prompt: {args.prompt}", verbose, quiet)
    log(f"Parameters: steps={args.steps}, cfg={args.true_cfg_scale}, guidance={args.guidance}", verbose, quiet)

    # Clear CUDA cache
    torch.cuda.empty_cache()

    # Generate
    with torch.inference_mode():
        output = pipeline(**inputs)
        output_image = output.images[0]

    # Save output
    output_image.save(args.output)
    log(f"Output saved to: {os.path.abspath(args.output)}", verbose=True, quiet=quiet)

    # Cleanup
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
