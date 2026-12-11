"""
Video Rendering Engine - Video generation, animation, stress testing
Ported from GENERATOR.py
"""

import secrets
from pathlib import Path
from typing import Dict, Any, Optional, List

import torch
from PIL import Image

from utils import (
    PRIVATE_OUTPUTS_DIR,
    build_unique_output_path,
    save_media_metadata,
    normalize_prompt_for_model,
    DEFAULT_NEGATIVE_PROMPT,
    _ensure_base_image_for_video,
    build_image_variation_frames,
    render_mp4_from_frames,
    verify_video_output,
    build_generator,
    _release_memory_before_load,
    _call_pipe_compatible,
    ImageVariationVideoPipeline,
)
from model_loader import DiffusionPipeline


class VideoRenderingEngine:
    """Handles all video rendering operations"""

    def __init__(self, model_loader):
        self.model_loader = model_loader

    def generate_video(
        self,
        prompt: str,
        width: int,
        height: int,
        steps: int,
        guidance: float,
        seed: Optional[int],
        cpu_offload: bool,
        num_frames: int,
        fps: int,
    ) -> Dict[str, Any]:
        """Generate video from text"""
        effective_prompt = normalize_prompt_for_model(
            prompt if prompt else "realistic photograph, rich vivid colors, balanced lighting"
        )
        if "color" not in effective_prompt.lower() and "vibrant" not in effective_prompt.lower():
            effective_prompt = f"{effective_prompt}, rich vivid colors, natural lighting"

        active_seed = secrets.randbelow(2**31 - 1) + 1 if seed is None or seed == 0 else seed

        _release_memory_before_load()

        # Check video model health
        _, video_healthy = self._check_video_model()

        if video_healthy:
            vid_pipe = self.model_loader.get_video_pipeline()
            if not isinstance(vid_pipe, ImageVariationVideoPipeline):
                try:
                    generator = build_generator(active_seed, use_cpu_offload=cpu_offload)
                    with torch.inference_mode():
                        vid_output = _call_pipe_compatible(
                            vid_pipe,
                            {
                                "prompt": effective_prompt,
                                "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
                                "num_frames": num_frames,
                                "num_inference_steps": steps,
                                "guidance_scale": guidance,
                                "width": width,
                                "height": height,
                                "generator": generator,
                            },
                        )
                    frames = vid_output.frames[0] if hasattr(vid_output, "frames") else vid_output[0]
                    return self._save_video_result(
                        frames=frames,
                        num_frames=num_frames,
                        fps=fps,
                        prompt=effective_prompt,
                        seed=active_seed,
                        width=width,
                        height=height,
                        steps=steps,
                        guidance=guidance,
                        media_type="video",
                    )
                except Exception as e:
                    print(f"Video model generation failed, falling back to variations: {e}")

        # Fallback to image variations
        base_image = _ensure_base_image_for_video(
            pipe=None,
            prompt=effective_prompt,
            seed=active_seed,
            width=width,
            height=height,
            steps=max(steps, 20),
            guidance=guidance,
            use_cpu_offload=cpu_offload,
            source_pil_image=None,
        )

        frames = build_image_variation_frames(
            base_image=base_image,
            num_frames=num_frames,
            width=width,
            height=height,
            seed=active_seed,
            motion_hint=effective_prompt,
        )

        return self._save_video_result(
            frames=frames,
            num_frames=num_frames,
            fps=fps,
            prompt=effective_prompt,
            seed=active_seed,
            width=width,
            height=height,
            steps=max(steps, 20),
            guidance=guidance,
            media_type="video_from_image_variations",
        )

    def animate_image(
        self,
        source_image_path: str,
        prompt: Optional[str],
        steps: int,
        guidance: float,
        seed: Optional[int],
        cpu_offload: bool,
        num_frames: int,
        fps: int,
    ) -> Dict[str, Any]:
        """Animate image to video"""
        active_seed = secrets.randbelow(2**31 - 1) + 1 if seed is None or seed == 0 else seed
        raw_request = (prompt or "").strip()
        effective_motion_input = raw_request if raw_request else "slow gentle camera movement, subtle motion"
        effective_motion = normalize_prompt_for_model(effective_motion_input)

        with Image.open(source_image_path) as raw_img:
            pil_image = raw_img.convert("RGB")

        pil_image = _ensure_base_image_for_video(
            pipe=None,
            prompt=effective_motion,
            seed=active_seed,
            width=pil_image.width,
            height=pil_image.height,
            steps=max(steps, 20),
            guidance=guidance,
            use_cpu_offload=cpu_offload,
            source_pil_image=pil_image,
        )

        _release_memory_before_load()

        # Check I2V model health
        _, i2v_healthy = self._check_i2v_model()

        if i2v_healthy:
            i2v_pipe = self.model_loader.get_i2v_pipeline()
            if not isinstance(i2v_pipe, ImageVariationVideoPipeline):
                try:
                    generator = build_generator(active_seed, use_cpu_offload=cpu_offload)
                    with torch.inference_mode():
                        vid_output = _call_pipe_compatible(
                            i2v_pipe,
                            {
                                "image": pil_image,
                                "prompt": effective_motion,
                                "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
                                "num_frames": num_frames,
                                "num_inference_steps": steps,
                                "guidance_scale": guidance,
                                "width": pil_image.width,
                                "height": pil_image.height,
                                "generator": generator,
                            },
                        )
                    frames = vid_output.frames[0] if hasattr(vid_output, "frames") else vid_output[0]
                    return self._save_video_result(
                        frames=frames,
                        num_frames=num_frames,
                        fps=fps,
                        prompt=effective_motion,
                        seed=active_seed,
                        width=pil_image.width,
                        height=pil_image.height,
                        steps=steps,
                        guidance=guidance,
                        media_type="image_to_video",
                        source_image=Path(source_image_path).name,
                        animation_request=raw_request,
                    )
                except Exception as e:
                    print(f"I2V model generation failed, falling back to variations: {e}")

        # Fallback to image variations
        frames = build_image_variation_frames(
            base_image=pil_image,
            num_frames=num_frames,
            width=pil_image.width,
            height=pil_image.height,
            seed=active_seed,
            motion_hint=f"{effective_motion_input} {effective_motion}",
        )

        return self._save_video_result(
            frames=frames,
            num_frames=num_frames,
            fps=fps,
            prompt=effective_motion,
            seed=active_seed,
            width=pil_image.width,
            height=pil_image.height,
            steps=steps,
            guidance=guidance,
            media_type="image_to_video_variations",
            source_image=Path(source_image_path).name,
            animation_request=raw_request,
        )

    def stress_test_5min(
        self,
        prompt: str,
        width: int,
        height: int,
        steps: int,
        guidance: float,
        seed: Optional[int],
        cpu_offload: bool,
        fps: int,
    ) -> Dict[str, Any]:
        """Run 5-minute (300 second) stress test"""
        target_seconds = 300
        target_frames = min(3600, max(8, target_seconds * max(1, fps)))
        effective_prompt = normalize_prompt_for_model(prompt)

        active_seed = secrets.randbelow(2**31 - 1) + 1 if seed is None or seed == 0 else seed

        _release_memory_before_load()

        # Check video model health
        _, video_healthy = self._check_video_model()

        if video_healthy:
            vid_pipe = self.model_loader.get_video_pipeline()
            if not isinstance(vid_pipe, ImageVariationVideoPipeline):
                try:
                    generator = build_generator(active_seed, use_cpu_offload=cpu_offload)
                    with torch.inference_mode():
                        vid_output = _call_pipe_compatible(
                            vid_pipe,
                            {
                                "prompt": effective_prompt,
                                "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
                                "num_frames": target_frames,
                                "num_inference_steps": steps,
                                "guidance_scale": guidance,
                                "width": width,
                                "height": height,
                                "generator": generator,
                            },
                        )
                    frames = vid_output.frames[0] if hasattr(vid_output, "frames") else vid_output[0]
                    return self._save_video_result(
                        frames=frames,
                        num_frames=target_frames,
                        fps=fps,
                        prompt=effective_prompt,
                        seed=active_seed,
                        width=width,
                        height=height,
                        steps=steps,
                        guidance=guidance,
                        media_type="video_stress_test",
                    )
                except Exception as e:
                    print(f"Video model stress test failed, falling back to variations: {e}")

        # Fallback to image variations
        base_image = _ensure_base_image_for_video(
            pipe=None,
            prompt=effective_prompt,
            seed=active_seed,
            width=width,
            height=height,
            steps=max(steps, 20),
            guidance=guidance,
            use_cpu_offload=cpu_offload,
            source_pil_image=None,
        )

        frames = build_image_variation_frames(
            base_image=base_image,
            num_frames=target_frames,
            width=width,
            height=height,
            seed=active_seed,
            motion_hint=effective_prompt,
        )

        return self._save_video_result(
            frames=frames,
            num_frames=target_frames,
            fps=fps,
            prompt=effective_prompt,
            seed=active_seed,
            width=width,
            height=height,
            steps=max(steps, 20),
            guidance=guidance,
            media_type="video_stress_test_from_variations",
        )

    def _check_video_model(self) -> tuple[str, bool]:
        from utils import _check_model_dir_status, VIDEO_MODEL_DIR
        return _check_model_dir_status(VIDEO_MODEL_DIR)

    def _check_i2v_model(self) -> tuple[str, bool]:
        from utils import _check_model_dir_status, I2V_MODEL_DIR
        return _check_model_dir_status(I2V_MODEL_DIR)

    def _save_video_result(
        self,
        frames: List[Image.Image],
        num_frames: int,
        fps: int,
        prompt: str,
        seed: int,
        width: int,
        height: int,
        steps: int,
        guidance: float,
        media_type: str,
        source_image: Optional[str] = None,
        animation_request: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Save video frames to MP4 with metadata and QA report"""
        mp4_path = build_unique_output_path(PRIVATE_OUTPUTS_DIR, prefix="video", extension=".mp4")

        render_mp4_from_frames(frames, mp4_path, fps=fps)

        qa_report = verify_video_output(mp4_path, frames, fps)
        if not qa_report["passed"]:
            raise RuntimeError(f"Video failed QA check (black/empty screen): {qa_report}")

        save_media_metadata(
            media_path=mp4_path,
            media_type=media_type,
            seed=seed,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=guidance,
            num_frames=len(frames),
            fps=fps,
            source_image=source_image,
            animation_request=animation_request,
        )

        return {
            "file_path": str(mp4_path),
            "frame_count": len(frames),
            "duration_sec": len(frames) / max(1, fps),
            "qa_report": qa_report,
            "metadata": {
                "seed": seed,
                "width": width,
                "height": height,
                "num_inference_steps": steps,
                "guidance_scale": guidance,
                "num_frames": len(frames),
                "fps": fps,
                "prompt": prompt,
                "media_type": media_type,
            },
        }