"""
Generation Engine - Core image generation functions
Ported from GENERATOR.py
"""

import secrets
from pathlib import Path
from typing import Optional, Dict, Any

import torch
from PIL import Image

from utils import (
    normalize_prompt_for_model,
    DEFAULT_NEGATIVE_PROMPT,
    PRIVATE_OUTPUTS_DIR,
    build_generator,
    _generate_clean_base_image,
    _call_pipe_compatible,
    _release_memory_before_load,
    build_unique_output_path,
    save_media_metadata,
    save_image_metadata,
)


class GenerationEngine:
    """Handles all image generation operations"""

    def __init__(self, model_loader):
        self.model_loader = model_loader

    def generate_image(
        self,
        prompt: str,
        negative_prompt: Optional[str],
        width: int,
        height: int,
        steps: int,
        guidance: float,
        seed: Optional[int],
        cpu_offload: bool,
    ) -> Dict[str, Any]:
        """Generate image from text prompt"""
        effective_prompt = normalize_prompt_for_model(prompt)
        active_seed = secrets.randbelow(2**31 - 1) + 1 if seed is None or seed == 0 else seed

        _release_memory_before_load()
        pipe = self.model_loader.get_txt2img_pipeline()

        result = _generate_clean_base_image(
            pipe=pipe,
            prompt=effective_prompt,
            seed=active_seed,
            width=width,
            height=height,
            steps=steps,
            guidance=guidance,
            use_cpu_offload=cpu_offload,
            negative_prompt=negative_prompt or DEFAULT_NEGATIVE_PROMPT,
        )

        output_path = build_unique_output_path(PRIVATE_OUTPUTS_DIR, prefix="image", extension=".png")
        result.save(output_path, format="PNG")

        metadata = {
            "seed": active_seed,
            "width": width,
            "height": height,
            "num_inference_steps": steps,
            "guidance_scale": guidance,
            "prompt": effective_prompt,
            "negative_prompt": negative_prompt or DEFAULT_NEGATIVE_PROMPT,
            "cpu_offload": cpu_offload,
        }
        save_image_metadata(
            image_path=output_path,
            seed=active_seed,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=guidance,
        )

        return {
            "file_path": str(output_path),
            "seed": active_seed,
            "metadata": metadata,
        }

    def img2img_edit(
        self,
        source_image_path: str,
        prompt: str,
        strength: float,
        steps: int,
        guidance: float,
        seed: Optional[int],
        cpu_offload: bool,
    ) -> Dict[str, Any]:
        """Edit image using Img2Img"""
        from utils import _fit_image_for_img2img, _polish_image_colors_and_clarity, _is_black_or_flat_image

        active_seed = secrets.randbelow(2**31 - 1) + 1 if seed is None or seed == 0 else seed

        with Image.open(source_image_path) as raw_img:
            source_rgb = raw_img.convert("RGB")

        work_rgb, orig_size = _fit_image_for_img2img(source_rgb, max_side=896)

        user_part = normalize_prompt_for_model(prompt) if (prompt or "").strip() else ""
        fidelity_guard = (
            "keep exact composition, preserve aspect ratio, maintain original layout and lighting, "
            "clean detailed textures, realistic photograph"
        )
        final_prompt = f"{user_part}, {fidelity_guard}" if user_part else fidelity_guard
        safe_strength = max(0.20, min(float(strength), 0.50))

        _release_memory_before_load()
        i2i_pipe = self.model_loader.get_img2img_pipeline()

        gen = build_generator(active_seed, use_cpu_offload=True)
        with torch.inference_mode():
            res = _call_pipe_compatible(
                i2i_pipe,
                {
                    "prompt": final_prompt,
                    "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
                    "image": work_rgb,
                    "strength": safe_strength,
                    "num_inference_steps": int(steps),
                    "guidance_scale": float(guidance),
                    "generator": gen,
                },
            )

        images = getattr(res, "images", None)
        if not images:
            raise RuntimeError("Model did not return image for Img2Img processing.")

        candidate = _polish_image_colors_and_clarity(images[0].convert("RGB"))
        if _is_black_or_flat_image(candidate):
            raise RuntimeError("Generated result from model is completely black/empty.")

        if candidate.size != orig_size:
            target_restore_size = (
                min(2048, orig_size[0]),
                min(2048, orig_size[1]),
            )
            candidate = candidate.resize(target_restore_size, resample=Image.Resampling.LANCZOS)

        output_path = build_unique_output_path(PRIVATE_OUTPUTS_DIR, prefix="img2img", extension=".png")
        candidate.save(output_path, format="PNG")

        metadata = {
            "seed": active_seed,
            "width": candidate.width,
            "height": candidate.height,
            "num_inference_steps": steps,
            "guidance_scale": guidance,
            "strength": safe_strength,
            "prompt": final_prompt,
            "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
            "cpu_offload": cpu_offload,
        }
        save_image_metadata(
            image_path=output_path,
            seed=active_seed,
            width=candidate.width,
            height=candidate.height,
            num_inference_steps=steps,
            guidance_scale=guidance,
        )

        return {
            "file_path": str(output_path),
            "seed": active_seed,
            "metadata": metadata,
        }

    def smart_enhance(
        self,
        source_image_path: str,
        prompt: Optional[str],
        strength: float,
        steps: int,
        guidance: float,
        seed: Optional[int],
        cpu_offload: bool,
    ) -> Dict[str, Any]:
        """Smart AI enhance using Img2Img with fidelity guard"""
        return self.img2img_edit(
            source_image_path=source_image_path,
            prompt=prompt or "",
            strength=strength,
            steps=steps,
            guidance=guidance,
            seed=seed,
            cpu_offload=cpu_offload,
        )