import os
import torch
from PIL import Image
import gradio as gr

# Set HuggingFace cache to D: drive (more space)
os.environ["HF_HOME"] = "D:/AI_project/hf_cache"
os.environ["HF_HUB_CACHE"] = "D:/AI_project/hf_cache"

from diffusers import QwenImageEditPlusPipeline

# Global pipeline instance
pipeline = None


def load_pipeline(progress=gr.Progress()):
    """Load the pipeline if not already loaded."""
    global pipeline
    if pipeline is None:
        progress(0, desc="Loading model...")
        pipeline = QwenImageEditPlusPipeline.from_pretrained(
            "Qwen/Qwen-Image-Edit-2511",
            torch_dtype=torch.bfloat16
        )
        progress(0.5, desc="Enabling CPU offload...")
        pipeline.enable_model_cpu_offload()
        pipeline.set_progress_bar_config(disable=True)
        progress(1, desc="Model loaded!")
    return pipeline


def generate_image(
    image1,
    image2,
    prompt,
    num_steps,
    true_cfg_scale,
    guidance_scale,
    seed,
    progress=gr.Progress()
):
    """Generate an edited image from input images and prompt."""
    if image1 is None:
        raise gr.Error("Please upload at least the first image.")

    if not prompt.strip():
        raise gr.Error("Please enter a prompt.")

    progress(0, desc="Preparing...")

    # Load pipeline
    pipe = load_pipeline(progress)

    # Prepare input images
    images = [Image.fromarray(image1)]
    if image2 is not None:
        images.append(Image.fromarray(image2))

    # Set seed
    generator = torch.manual_seed(seed) if seed >= 0 else None

    progress(0.1, desc="Generating image...")

    # Clear CUDA cache
    torch.cuda.empty_cache()

    # Generate
    inputs = {
        "image": images,
        "prompt": prompt,
        "generator": generator,
        "true_cfg_scale": true_cfg_scale,
        "negative_prompt": " ",
        "num_inference_steps": num_steps,
        "guidance_scale": guidance_scale,
        "num_images_per_prompt": 1,
    }

    with torch.inference_mode():
        output = pipe(**inputs)
        output_image = output.images[0]

    progress(1, desc="Done!")

    # Cleanup
    torch.cuda.empty_cache()

    return output_image


def create_ui():
    """Create the Gradio interface."""
    with gr.Blocks(title="Qwen Image Edit 2511", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# Qwen Image Edit 2511")
        gr.Markdown("AI-powered image editing with character consistency, multi-person fusion, and more.")

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Input Images")
                image1 = gr.Image(label="Image 1 (Required)", type="numpy")
                image2 = gr.Image(label="Image 2 (Optional)", type="numpy")

                gr.Markdown("### Prompt")
                prompt = gr.Textbox(
                    label="Editing Prompt",
                    placeholder="Describe how you want to edit or combine the images...",
                    lines=3
                )

                gr.Markdown("### Generation Settings")
                with gr.Row():
                    num_steps = gr.Slider(
                        minimum=10,
                        maximum=100,
                        value=40,
                        step=1,
                        label="Inference Steps"
                    )
                    seed = gr.Number(
                        value=0,
                        label="Seed (-1 for random)",
                        precision=0
                    )

                with gr.Row():
                    true_cfg_scale = gr.Slider(
                        minimum=1.0,
                        maximum=10.0,
                        value=4.0,
                        step=0.5,
                        label="True CFG Scale"
                    )
                    guidance_scale = gr.Slider(
                        minimum=1.0,
                        maximum=10.0,
                        value=1.0,
                        step=0.5,
                        label="Guidance Scale"
                    )

                generate_btn = gr.Button("Generate", variant="primary", size="lg")

            with gr.Column(scale=1):
                gr.Markdown("### Output")
                output_image = gr.Image(label="Generated Image", type="pil")

                gr.Markdown("### Examples")
                gr.Examples(
                    examples=[
                        ["The person is wearing a red hat"],
                        ["Change the background to a beach sunset"],
                        ["The first person is on the left, the second person is on the right, sitting together in a cafe"],
                        ["Add dramatic lighting from the left side"],
                        ["Transform into an oil painting style"],
                    ],
                    inputs=[prompt],
                    label="Example Prompts"
                )

        generate_btn.click(
            fn=generate_image,
            inputs=[image1, image2, prompt, num_steps, true_cfg_scale, guidance_scale, seed],
            outputs=[output_image]
        )

    return demo


if __name__ == "__main__":
    demo = create_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )
