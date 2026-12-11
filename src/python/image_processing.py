"""
Image Processing Engine - Upscale, restore, edit, smart enhance
Ported from GENERATOR.py
"""

from pathlib import Path
from typing import Dict, Any, Optional
from PIL import Image

from utils import (
    PRIVATE_OUTPUTS_DIR,
    build_unique_output_path,
    save_image_metadata,
    upscale_image_pil,
    restore_old_image_pil,
    edit_image_pil,
    smart_ai_enhance_pil,
    _polish_image_colors_and_clarity,
    _is_black_or_flat_image,
)


class ImageProcessingEngine:
    """Handles all image processing operations"""

    def upscale(
        self,
        source_image_path: str,
        scale_factor: float,
    ) -> Dict[str, Any]:
        """Upscale image"""
        with Image.open(source_image_path) as img:
            source_rgb = img.convert("RGB")

        if _is_black_or_flat_image(source_rgb):
            raise RuntimeError("Source image is black or empty.")

        upscaled = upscale_image_pil(source_rgb, scale_factor=scale_factor)

        output_path = build_unique_output_path(PRIVATE_OUTPUTS_DIR, prefix="upscaled", extension=".png")
        upscaled.save(output_path, format="PNG")

        save_image_metadata(
            image_path=output_path,
            seed=0,
            width=upscaled.width,
            height=upscaled.height,
            num_inference_steps=1,
            guidance_scale=1.0,
        )

        return {
            "file_path": str(output_path),
            "seed": 0,
            "metadata": {
                "scale_factor": scale_factor,
                "width": upscaled.width,
                "height": upscaled.height,
            },
        }

    def restore(
        self,
        source_image_path: str,
    ) -> Dict[str, Any]:
        """Restore old image"""
        with Image.open(source_image_path) as img:
            source_rgb = img.convert("RGB")

        if _is_black_or_flat_image(source_rgb):
            raise RuntimeError("Source image is black or empty.")

        restored = restore_old_image_pil(source_rgb)

        output_path = build_unique_output_path(PRIVATE_OUTPUTS_DIR, prefix="restored", extension=".png")
        restored.save(output_path, format="PNG")

        save_image_metadata(
            image_path=output_path,
            seed=0,
            width=restored.width,
            height=restored.height,
            num_inference_steps=1,
            guidance_scale=1.0,
        )

        return {
            "file_path": str(output_path),
            "seed": 0,
            "metadata": {
                "width": restored.width,
                "height": restored.height,
            },
        }

    def edit(
        self,
        source_image_path: str,
        brightness: float,
        contrast: float,
        color: float,
        sharpness: float,
        flip_horizontal: bool,
        rotate_deg: int,
    ) -> Dict[str, Any]:
        """Edit image with manual parameters"""
        with Image.open(source_image_path) as img:
            source_rgb = img.convert("RGB")

        if _is_black_or_flat_image(source_rgb):
            raise RuntimeError("Source image is black or empty.")

        edited = edit_image_pil(
            source_rgb,
            brightness=brightness,
            contrast=contrast,
            color=color,
            sharpness=sharpness,
            flip_horizontal=flip_horizontal,
            rotate_deg=rotate_deg,
        )

        output_path = build_unique_output_path(PRIVATE_OUTPUTS_DIR, prefix="edited", extension=".png")
        edited.save(output_path, format="PNG")

        save_image_metadata(
            image_path=output_path,
            seed=0,
            width=edited.width,
            height=edited.height,
            num_inference_steps=1,
            guidance_scale=1.0,
        )

        return {
            "file_path": str(output_path),
            "seed": 0,
            "metadata": {
                "brightness": brightness,
                "contrast": contrast,
                "color": color,
                "sharpness": sharpness,
                "flip_horizontal": flip_horizontal,
                "rotate_deg": rotate_deg,
                "width": edited.width,
                "height": edited.height,
            },
        }