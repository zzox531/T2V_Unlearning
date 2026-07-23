"""Qwen-Image loading + generation interface."""

import argparse

import torch
import wandb
from diffusers import QwenImagePipeline
from PIL import Image

from base import TextToImageModel

DEFAULT_MODEL_ID = "Qwen/Qwen-Image"


class QwenImageModel(TextToImageModel):
    def __init__(self, model_id: str = DEFAULT_MODEL_ID, **kwargs):
        super().__init__(model_id, **kwargs)

    def _load_pipeline(self):
        pipe = QwenImagePipeline.from_pretrained(
            self.model_id, torch_dtype=self.dtype
        ).to(self.device)
        return pipe

    def generate(
        self,
        prompt: str,
        negative_prompt: str | None = None,
        num_inference_steps: int = 50,
        true_cfg_scale: float = 4.0,
        seed: int | None = None,
    ) -> Image.Image:
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        result = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps,
            true_cfg_scale=true_cfg_scale,
            generator=generator,
        )
        return result.images[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate an image with Qwen-Image")
    parser.add_argument("prompt", type=str, help="Text prompt to generate an image for")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--lora-path", type=str, default=None, help="Optional path/repo id of a LoRA to load")
    parser.add_argument("--negative-prompt", type=str, default=None, help="Text describing what to avoid in the image")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--true-cfg-scale", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", type=str, default="output_qwen.png")
    parser.add_argument("--wandb-project", type=str, default="t2i-lora-inference")
    parser.add_argument("--wandb-run-name", type=str, default=None)
    args = parser.parse_args()

    wandb.init(project=args.wandb_project, name=args.wandb_run_name, config=vars(args))

    model = QwenImageModel(model_id=args.model_id)
    if args.lora_path:
        model.load_lora_weights(args.lora_path)

    image = model.generate(
        args.prompt,
        negative_prompt=args.negative_prompt,
        num_inference_steps=args.steps,
        true_cfg_scale=args.true_cfg_scale,
        seed=args.seed,
    )

    image.save(args.output)
    wandb.log({"generated_image": wandb.Image(image)})
    wandb.finish()
    print(f"Saved image to {args.output}")
