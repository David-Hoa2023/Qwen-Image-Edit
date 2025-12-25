# Project Memory

## Last Updated: 2025-12-25

## Project Overview
Qwen-Image-Edit-2511 - AI-powered image editing using Alibaba's Qwen model via HuggingFace Diffusers.

## Current State
- **Status**: Full UI/CLI/Batch implementation complete
- **Main Script**: `main.py` with QwenImageEditPlusPipeline
- **Web UI**: `app.py` with Gradio interface
- **CLI**: `cli.py` with argparse
- **Batch**: `batch.py` with JSON job processing
- **Features**: Multi-image input, CPU offloading, bfloat16 precision, web interface, CLI, batch processing

## Completed Work
- [x] Initial project setup
- [x] Basic pipeline implementation with CPU offloading
- [x] Multi-image support for photo fusion
- [x] HuggingFace cache configuration (D:/AI_project/hf_cache)
- [x] Created project backlog (`docs/backlog_videogen_analysis.yml`)
- [x] **T-001: Gradio Web UI** - Full web interface with image upload, adjustable parameters, progress display
- [x] **T-002: CLI Tool** - Command-line interface with argparse, verbose/quiet modes
- [x] **T-005: Batch Processing** - JSON job file processing with error handling and summary reports

## Key Files
- `main.py` - Main execution script
- `app.py` - Gradio web interface (`python app.py` -> http://localhost:7860)
- `cli.py` - CLI tool (`python cli.py -i input.png -p "prompt" -o output.png`)
- `batch.py` - Batch processor (`python batch.py jobs.json -o ./results`)
- `example_jobs.json` - Sample batch job file
- `requirements.txt` - Python dependencies
- `docs/backlog_videogen_analysis.yml` - Task backlog

## Technical Notes
- Model requires ~24GB VRAM without quantization
- Uses `enable_model_cpu_offload()` for memory management
- Default: 40 inference steps, true_cfg_scale=4.0
- Diffusers must be installed from git for latest pipeline support
- Web UI runs on http://localhost:7860

## Epics Completed
- **EP-001: User Interface** - Gradio Web UI + CLI Tool

## Session Log

### 2025-12-25
- Initialized git repository and pushed project to GitHub (https://github.com/David-Hoa2023/Qwen-Image-Edit)
- Created `.gitignore` to exclude output images and cache files
- **Performance Analysis**: CPU offload is extremely slow (10+ min for inference)
- **Key Finding**: RTX 4090 (24GB) cannot fit full bf16 model without offloading; BitsAndBytesConfig not supported by QwenImageEditPlusPipeline
- Created `main_fast.py` with optimizations (20 steps vs 40, attention slicing) - inference still slow due to mandatory CPU offload

## Next Priority Tasks
1. Output Options (T-006) - Multiple formats, resolutions
2. FastAPI Server (T-003) - REST API
3. Prompt Templates (T-007) - Pre-defined editing prompts
