"""
Model Loader - Handles loading and caching of diffusion pipelines
Ported from GENERATOR.py
"""

import gc
import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

import torch
from diffusers import (
    AutoPipelineForImage2Image,
    AutoPipelineForText2Image,
    DiffusionPipeline,
    StableDiffusionImg2ImgPipeline,
    StableDiffusionPipeline,
    StableDiffusionXLImg2ImgPipeline,
    StableDiffusionXLPipeline,
)
from diffusers.utils import export_to_video

from utils import (
    MODEL_DIR,
    VIDEO_MODEL_DIR,
    I2V_MODEL_DIR,
    WEIGHT_EXTENSIONS,
    MIN_REAL_WEIGHTS_BYTES,
    _select_dtype,
    _configure_device,
    _release_memory_before_load,
    _find_single_weight_file,
    _check_model_dir_status,
    _load_single_file_pipeline,
    _load_video_pretrained,
)

# Global cache for loaded pipelines
_pipeline_cache = {
    "txt2img": None,
    "img2img": None,
    "video": None,
    "i2v": None,
}


class ModelLoader:
    """Manages loading and caching of all diffusion pipelines"""

    def __init__(
        self,
        model_dir: str = MODEL_DIR,
        video_model_dir: str = VIDEO_MODEL_DIR,
        i2v_model_dir: str = I2V_MODEL_DIR,
        cpu_offload: bool = True,
    ):
        self.model_dir = model_dir
        self.video_model_dir = video_model_dir
        self.i2v_model_dir = i2v_model_dir
        self.cpu_offload = cpu_offload
        self.has_cuda = torch.cuda.is_available()
        self.dtype = _select_dtype(self.has_cuda)
        self.video_dtype = _select_dtype(self.has_cuda, prefer_bf16=True)

    def list_models(self) -> dict:
        """Return detailed info about all model directories"""
        image_status, image_healthy = _check_model_dir_status(self.model_dir)
        video_status, video_healthy = _check_model_dir_status(self.video_model_dir)
        i2v_status, i2v_healthy = _check_model_dir_status(self.i2v_model_dir)

        return {
            "image": {
                "path": self.model_dir,
                "status": image_status,
                "healthy": image_healthy,
            },
            "video": {
                "path": self.video_model_dir,
                "status": video_status,
                "healthy": video_healthy,
            },
            "i2v": {
                "path": self.i2v_model_dir,
                "status": i2v_status,
                "healthy": i2v_healthy,
            },
            "cuda": {
                "available": self.has_cuda,
                "device_name": torch.cuda.get_device_name(0) if self.has_cuda else "CPU",
            },
        }

    def get_txt2img_pipeline(self):
        """Load or return cached text-to-image pipeline"""
        global _pipeline_cache
        if _pipeline_cache["txt2img"] is not None:
            return _pipeline_cache["txt2img"]

        _release_memory_before_load()

        single_file = _find_single_weight_file(self.model_dir)
        if single_file is not None:
            pipe = _load_single_file_pipeline(single_file, self.dtype)
            pipe = _configure_device(pipe, self.has_cuda, self.cpu_offload)
            _pipeline_cache["txt2img"] = pipe
            return pipe

        if not os.path.isdir(self.model_dir):
            raise FileNotFoundError(f"Image model directory not found: {self.model_dir}")

        pipe = AutoPipelineForText2Image.from_pretrained(
            self.model_dir,
            torch_dtype=self.dtype,
            local_files_only=True,
            use_safetensors=True,
        )
        pipe = _configure_device(pipe, self.has_cuda, self.cpu_offload)
        _pipeline_cache["txt2img"] = pipe
        return pipe

    def get_img2img_pipeline(self):
        """Load or return cached image-to-image pipeline"""
        global _pipeline_cache
        if _pipeline_cache["img2img"] is not None:
            return _pipeline_cache["img2img"]

        _release_memory_before_load()

        single_file = _find_single_weight_file(self.model_dir)
        if single_file is not None:
            # Try XL first, then regular SD
            loaders = (
                (StableDiffusionXLImg2ImgPipeline, "from_single_file"),
                (StableDiffusionImg2ImgPipeline, "from_single_file"),
            )
            for loader_cls, method_name in loaders:
                loader = getattr(loader_cls, method_name, None)
                if loader is None:
                    continue
                try:
                    pipe = loader(
                        str(single_file),
                        torch_dtype=self.dtype,
                        safety_checker=None,
                        feature_extractor=None,
                    )
                    if hasattr(pipe, "safety_checker"):
                        pipe.safety_checker = None
                    if hasattr(pipe, "feature_extractor"):
                        pipe.feature_extractor = None
                    pipe = _configure_device(pipe, self.has_cuda, self.cpu_offload)
                    _pipeline_cache["img2img"] = pipe
                    return pipe
                except Exception:
                    continue

        if os.path.isdir(self.model_dir):
            try:
                pipe = AutoPipelineForImage2Image.from_pretrained(
                    self.model_dir,
                    torch_dtype=self.dtype,
                    local_files_only=True,
                    use_safetensors=True,
                    safety_checker=None,
                )
                if hasattr(pipe, "safety_checker"):
                    pipe.safety_checker = None
                pipe = _configure_device(pipe, self.has_cuda, self.cpu_offload)
                _pipeline_cache["img2img"] = pipe
                return pipe
            except Exception:
                pass

        # Fallback: convert from txt2img
        base_t2i = self.get_txt2img_pipeline()
        if isinstance(base_t2i, StableDiffusionXLPipeline) and hasattr(
            StableDiffusionXLImg2ImgPipeline, "from_pipe"
        ):
            pipe = StableDiffusionXLImg2ImgPipeline.from_pipe(base_t2i)
            pipe = _configure_device(pipe, self.has_cuda, self.cpu_offload)
            _pipeline_cache["img2img"] = pipe
            return pipe
        if isinstance(base_t2i, StableDiffusionPipeline) and hasattr(
            StableDiffusionImg2ImgPipeline, "from_pipe"
        ):
            pipe = StableDiffusionImg2ImgPipeline.from_pipe(base_t2i)
            pipe = _configure_device(pipe, self.has_cuda, self.cpu_offload)
            _pipeline_cache["img2img"] = pipe
            return pipe

        _pipeline_cache["img2img"] = base_t2i
        return base_t2i

    def get_video_pipeline(self):
        """Load or return cached video pipeline"""
        global _pipeline_cache
        if _pipeline_cache["video"] is not None:
            return _pipeline_cache["video"]

        _release_memory_before_load()
        pipe = _load_video_pretrained(self.video_model_dir, self.video_dtype)
        if not isinstance(pipe, type):
            # It's a pipeline instance
            if not isinstance(pipe, DiffusionPipeline) or type(pipe) is not DiffusionPipeline:
                pipe = _configure_device(pipe, self.has_cuda, self.cpu_offload)
        _pipeline_cache["video"] = pipe
        return pipe

    def get_i2v_pipeline(self):
        """Load or return cached image-to-video pipeline"""
        global _pipeline_cache
        if _pipeline_cache["i2v"] is not None:
            return _pipeline_cache["i2v"]

        _release_memory_before_load()
        pipe = _load_video_pretrained(self.i2v_model_dir, self.video_dtype)
        if not isinstance(pipe, type):
            if not isinstance(pipe, DiffusionPipeline) or type(pipe) is not DiffusionPipeline:
                pipe = _configure_device(pipe, self.has_cuda, self.cpu_offload)
        _pipeline_cache["i2v"] = pipe
        return pipe

    def clear_cache(self):
        """Clear all cached pipelines and free memory"""
        global _pipeline_cache
        for key in _pipeline_cache:
            if _pipeline_cache[key] is not None:
                try:
                    del _pipeline_cache[key]
                except Exception:
                    pass
            _pipeline_cache[key] = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()