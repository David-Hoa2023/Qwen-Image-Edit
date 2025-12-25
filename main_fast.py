"""
Optimized version of main.py with speed improvements.
Experiments with: reduced steps, CPU offload, attention optimizations.

Findings:
- RTX 4090 (24GB) cannot fit full bf16 model (~26GB required)
- BitsAndBytesConfig not supported by QwenImageEditPlusPipeline
- Must use CPU offload for this hardware
- Testing: reduced steps (40 -> 20) for 2x speed improvement
"""
import os
import time
import torch
from PIL import Image

# Set HuggingFace cache to D: drive (more space)
os.environ["HF_HOME"] = "D:/AI_project/hf_cache"
os.environ["HF_HUB_CACHE"] = "D:/AI_project/hf_cache"

from diffusers import QwenImageEditPlusPipeline


def get_gpu_memory():
    """Get current GPU memory usage in GB."""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024**3
    return 0


def main():
    print("=" * 60)
    print("OPTIMIZED INFERENCE EXPERIMENT v3")
    print("=" * 60)

    # Check GPU
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available")
        return

    gpu_name = torch.cuda.get_device_name(0)
    gpu_total_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"GPU: {gpu_name}")
    print(f"Total VRAM: {gpu_total_mem:.1f} GB")
    print()

    # Configuration - what we're testing
    NUM_STEPS = 20  # Reduced from 40 (expected 2x faster)

    print("Configuration:")
    print(f"  - CPU Offload: True (required for 24GB VRAM)")
    print(f"  - Inference Steps: {NUM_STEPS} (reduced from 40)")
    print()

    # Time model loading
    print("Loading pipeline...")
    load_start = time.time()

    pipeline = QwenImageEditPlusPipeline.from_pretrained(
        "Qwen/Qwen-Image-Edit-2511",
        torch_dtype=torch.bfloat16
    )

    load_time = time.time() - load_start
    print(f"Pipeline loaded in {load_time:.1f}s")

    # Enable CPU offload (required - model doesn't fit in 24GB)
    print("Enabling CPU offload...")
    offload_start = time.time()
    pipeline.enable_model_cpu_offload()
    offload_time = time.time() - offload_start
    print(f"CPU offload enabled in {offload_time:.1f}s")

    # Try attention optimizations
    try:
        pipeline.enable_attention_slicing(slice_size="auto")
        print("Attention slicing enabled")
    except Exception as e:
        print(f"Attention slicing not available: {e}")

    pipeline.set_progress_bar_config(disable=None)

    # Load input images
    print("\nLoading input images...")
    image1 = Image.open("input1.png")
    image2 = Image.open("input2.png")
    print(f"Image 1: {image1.size}, Image 2: {image2.size}")

    # Define the prompt
    prompt = "The magician bear is on the left, the alchemist bear is on the right, facing each other in the central park square."

    # Configure generation parameters
    inputs = {
        "image": [image1, image2],
        "prompt": prompt,
        "generator": torch.manual_seed(0),
        "true_cfg_scale": 4.0,
        "negative_prompt": " ",
        "num_inference_steps": NUM_STEPS,
        "guidance_scale": 1.0,
        "num_images_per_prompt": 1,
    }

    # Clear CUDA cache before generation
    torch.cuda.empty_cache()

    # Generate the output image
    print(f"\nRunning inference with {NUM_STEPS} steps...")
    print("(This will take several minutes with CPU offload...)")
    inference_start = time.time()

    with torch.inference_mode():
        output = pipeline(**inputs)
        output_image = output.images[0]

    inference_time = time.time() - inference_start

    # Save output
    output_path = "output_fast.png"
    output_image.save(output_path)

    # Results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Model Load Time:     {load_time:.1f}s")
    print(f"Inference Time:      {inference_time:.1f}s ({inference_time/60:.1f} min)")
    print(f"Steps per second:    {NUM_STEPS / inference_time:.3f}")
    print(f"Seconds per step:    {inference_time / NUM_STEPS:.1f}s")
    print(f"Peak GPU Memory:     {torch.cuda.max_memory_allocated() / 1024**3:.1f} GB")
    print(f"Output saved:        {os.path.abspath(output_path)}")
    print()
    print("Comparison to original (40 steps):")
    print(f"  Expected original time: ~{inference_time * 2:.1f}s ({inference_time * 2 / 60:.1f} min)")
    print(f"  Speed improvement:      2x (from reduced steps)")
    print("=" * 60)

    # Cleanup
    torch.cuda.empty_cache()

    return {
        "load_time": load_time,
        "inference_time": inference_time,
        "steps": NUM_STEPS,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1024**3
    }


if __name__ == "__main__":
    results = main()
