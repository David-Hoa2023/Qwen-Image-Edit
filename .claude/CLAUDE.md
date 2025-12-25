# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Qwen-Image-Edit-2511 project that uses Alibaba's image editing model for AI-powered image manipulation. The model specializes in:
- Character consistency preservation during edits
- Multi-person photo fusion
- Industrial design applications
- Geometric reasoning for design annotations

## Commands

### Install Dependencies
```bash
bun install  # if package.json exists, otherwise:
pip install -r requirements.txt
```

Note: Diffusers must be installed from git for the latest QwenImageEditPlusPipeline support:
```bash
pip install git+https://github.com/huggingface/diffusers
```

### Run the Main Script
```bash
python main.py
```

## Architecture

The project uses the HuggingFace Diffusers library with `QwenImageEditPlusPipeline`. The pipeline:
1. Loads the pre-trained model from `Qwen/Qwen-Image-Edit-2511`
2. Uses bfloat16 precision for memory efficiency
3. Supports CPU offloading via `enable_model_cpu_offload()` for GPUs with limited VRAM
4. Accepts multiple input images for multi-image editing tasks

## Key Configuration

- HuggingFace cache is configured to `D:/AI_project/hf_cache` to manage disk space
- Default generation uses 40 inference steps with `true_cfg_scale=4.0`
- Model requires CUDA-capable GPU

## Input/Output

- Input: Place images as `input1.png`, `input2.png`, etc. in project root
- Output: Generated images saved as `output_image_edit_2511.png`
