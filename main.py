import os
import torch
from PIL import Image

# Set HuggingFace cache to D: drive (more space)
os.environ["HF_HOME"] = "D:/AI_project/hf_cache"
os.environ["HF_HUB_CACHE"] = "D:/AI_project/hf_cache"

from diffusers import QwenImageEditPlusPipeline


def main():
    # Load the pipeline without quantization (full quality, ~24GB VRAM)
    pipeline = QwenImageEditPlusPipeline.from_pretrained(
        "Qwen/Qwen-Image-Edit-2511",
        torch_dtype=torch.bfloat16
    )
    print("pipeline loaded (full precision)")

    # Use CPU offloading to manage GPU memory
    pipeline.enable_model_cpu_offload()

    pipeline.set_progress_bar_config(disable=None)

    # Load input images
    image1 = Image.open("input1.png")
    image2 = Image.open("input2.png")

    # Define the prompt
    prompt = "The magician bear is on the left, the alchemist bear is on the right, facing each other in the central park square."

    # Configure generation parameters
    inputs = {
        "image": [image1, image2],
        "prompt": prompt,
        "generator": torch.manual_seed(0),
        "true_cfg_scale": 4.0,
        "negative_prompt": " ",
        "num_inference_steps": 40,
        "guidance_scale": 1.0,
        "num_images_per_prompt": 1,
    }

    # Clear CUDA cache before generation
    torch.cuda.empty_cache()

    # Generate the output image
    with torch.inference_mode():
        output = pipeline(**inputs)
        output_image = output.images[0]
        output_image.save("output_image_edit_2511.png")
        print("image saved at", os.path.abspath("output_image_edit_2511.png"))

    # Cleanup
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
