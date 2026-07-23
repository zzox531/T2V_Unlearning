# T2V_Unlearning

Text-to-image inference scaffolding used for unlearning/concept-erasure experiments. It wraps two diffusers pipelines (Stable Diffusion 3.5 and Qwen-Image) behind a common interface, with conda environments and SLURM job scripts for running on shared GPU clusters.

With later sprints of the project, the goal is to extend from T2I into T2V.

## Repository layout

```
.
├── src/
│   ├── base.py                  # Shared TextToImageModel abstract base class
│   ├── sd_interface.py          # Stable Diffusion 3.5 pipeline wrapper + CLI
│   └── qwen_image_interface.py  # Qwen-Image pipeline wrapper + CLI
├── scripts/
│   ├── run_inference.sh         # Picks an interface (sd|qwen) and runs it
│   ├── job-a100.sh              # SLURM job: activates t2i-lora-a100 env, calls run_inference.sh
│   ├── job-a6000.sh             # SLURM job: activates t2i-lora-a6000 env, calls run_inference.sh
│   └── job-h100.sh              # SLURM job: activates t2i-lora-h100 env, calls run_inference.sh
├── environment-a100.yml         # Conda env for Ampere A100 GPUs (CUDA 12.1 wheels)
├── environment-a6000.yml        # Conda env for Ampere RTX A6000 GPUs (CUDA 12.1 wheels)
├── environment-h100.yml         # Conda env for Hopper H100 GPUs (CUDA 12.4 wheels)
├── requirements.txt             # Minimal pip requirements (plain venv/pip alternative to the conda envs)
└── .env.example                 # Template for HF_TOKEN / WANDB_API_KEY
```

## `src/`

### `base.py`

Defines `TextToImageModel`, an abstract base class shared by both model wrappers:

- `__init__(model_id, device=None, dtype=None)` — resolves device (`cuda` if available, else `cpu`) and dtype (`bfloat16` on CUDA, `float32` on CPU), then calls `_load_pipeline()`.
- `_load_pipeline()` — abstract; subclasses load and return a diffusers pipeline placed on `self.device`.
- `generate(prompt, **kwargs) -> PIL.Image` — abstract; subclasses run inference and return a single image.
- `load_lora_weights(lora_path, adapter_name=None, weight=1.0)` — attaches a LoRA adapter to `self.pipe` via diffusers' `load_lora_weights`/`set_adapters`.

### `sd_interface.py`

`StableDiffusionModel(TextToImageModel)` wraps `diffusers.StableDiffusion3Pipeline`, defaulting to `stabilityai/stable-diffusion-3.5-large`. `generate()` exposes `negative_prompt`, `num_inference_steps` (default 28), `guidance_scale` (default 3.5), and `seed`.

Run directly:
```bash
python src/sd_interface.py "an astronaut riding a horse" \
    --negative-prompt "blurry, low quality, watermark" \
    --steps 28 --guidance-scale 3.5 --output out.png
```

### `qwen_image_interface.py`

`QwenImageModel(TextToImageModel)` wraps `diffusers.QwenImagePipeline`, defaulting to `Qwen/Qwen-Image`. `generate()` exposes `negative_prompt`, `num_inference_steps` (default 50), `true_cfg_scale` (default 4.0 — the classifier-free-guidance strength; also governs the negative prompt's effect, set to `1.0` to skip that branch), `seed`, and `width`/`height` (lower these to reduce memory use).

Run directly:
```bash
python src/qwen_image_interface.py "a sign that says OPEN" \
    --negative-prompt "blurry, distorted text" \
    --steps 50 --true-cfg-scale 4.0 --width 768 --height 768 --output out.png
```

Both CLIs also accept `--model-id` (swap in a different checkpoint), `--lora-path` (optional LoRA to load before generating), `--seed`, and `--wandb-project`/`--wandb-run-name`. Each run logs config and the generated image to Weights & Biases (`wandb.init`/`wandb.log`).

## `scripts/`

### `run_inference.sh`

Common entry point used by all the job scripts. Loads `.env` if present, then dispatches to the chosen interface:

```bash
scripts/run_inference.sh --interface <sd|qwen> --prompt "<text prompt>" [--device-id <cuda index>] [-- <extra python args>]
```

`--interface`/`-i` selects `src/sd_interface.py` or `src/qwen_image_interface.py`; `--device-id`/`-d` sets `CUDA_VISIBLE_DEVICES` (default `0`); anything after `--` is forwarded as-is to the underlying Python script (e.g. `--negative-prompt`, `--steps`, `--lora-path`).

### `job-a100.sh`, `job-a6000.sh`, `job-h100.sh`

SLURM batch scripts, one per GPU partition. Each requests a single GPU of the matching type, activates the corresponding conda env (`t2i-lora-a100`, `t2i-lora-a6000`, or `t2i-lora-h100`), and forwards all arguments to `run_inference.sh`. Submit with, e.g.:

```bash
sbatch scripts/job-a100.sh -i sd -p "an astronaut riding a horse" -- \
    --negative-prompt "blurry, low quality, watermark" --output out.png

sbatch scripts/job-a100.sh -i qwen -p "a sign that says OPEN" -- \
    --negative-prompt "blurry, distorted text" --lora-path ./my_lora
```

## Environments

Three conda environment files, one per target GPU, all pinning Python 3.11 and installing PyTorch from the matching CUDA wheel index:

| File | Target GPU | CUDA wheels | Notes |
|---|---|---|---|
| `environment-a100.yml` | A100 (Ampere, sm_80) | cu121 | |
| `environment-a6000.yml` | RTX A6000 (Ampere, sm_86) | cu121 | |
| `environment-h100.yml` | H100 (Hopper, sm_90) | cu124 | Newer CUDA wheel for better Hopper kernel support; has a commented-out optional `flash-attn` install |

Each installs `torch`, `torchvision`, `diffusers`, `transformers`, `accelerate`, `peft` (needed by `load_lora_weights`), `safetensors`, `sentencepiece` (Qwen tokenizer), `protobuf`, `einops`, `pillow`, and `wandb`.

Create an env with:
```bash
conda env create -f environment-a100.yml   # or -a6000 / -h100
```

`requirements.txt` is a minimal plain-pip alternative (`torch`, `diffusers>=0.31.0`, `transformers`, `accelerate`, `pillow`, `wandb`) for setups not using the conda envs.

## Configuration

Copy `.env.example` to `.env` (gitignored, never commit it) and fill in:
- `HF_TOKEN` — required for gated model repos (e.g. `stabilityai/stable-diffusion-3.5-large`). Alternative: `huggingface-cli login`.
- `WANDB_API_KEY` — for experiment/GPU usage logging. Alternative: `wandb login`.

`run_inference.sh` sources `.env` automatically if it exists.
