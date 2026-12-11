#!/usr/bin/env python3
"""
NIZARAI Python Inference Engine - JSON-RPC Server
Ported from GENERATOR.py with Streamlit removed, JSON-RPC added
"""

import sys
import json
import logging
import traceback
from jsonrpcserver import method, dispatch, Result, Success, Error

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    stream=sys.stderr
)
logger = logging.getLogger(__name__)

# Import our modules
from model_loader import ModelLoader
from generation import GenerationEngine
from image_processing import ImageProcessingEngine
from video_rendering import VideoRenderingEngine
from utils import (
    normalize_prompt_for_model,
    ensure_private_storage,
    build_unique_output_path,
    save_media_metadata,
    get_environment_status,
    PRIVATE_OUTPUTS_DIR,
    MODEL_DIR,
    VIDEO_MODEL_DIR,
    I2V_MODEL_DIR,
)

# Global engines
model_loader = None
generation_engine = None
image_processing_engine = None
video_rendering_engine = None
initialized = False


@method
def initialize(params: dict) -> Result:
    """Initialize the inference engine with model directories"""
    global model_loader, generation_engine, image_processing_engine, video_rendering_engine, initialized

    try:
        model_dir = params.get("model_dir", MODEL_DIR)
        video_model_dir = params.get("video_model_dir", VIDEO_MODEL_DIR)
        i2v_model_dir = params.get("i2v_model_dir", I2V_MODEL_DIR)
        cpu_offload = params.get("cpu_offload", True)

        logger.info(f"Initializing with model_dir={model_dir}, video_model_dir={video_model_dir}, i2v_model_dir={i2v_model_dir}")

        model_loader = ModelLoader(
            model_dir=model_dir,
            video_model_dir=video_model_dir,
            i2v_model_dir=i2v_model_dir,
            cpu_offload=cpu_offload,
        )
        generation_engine = GenerationEngine(model_loader)
        image_processing_engine = ImageProcessingEngine()
        video_rendering_engine = VideoRenderingEngine(model_loader)

        initialized = True

        # Return health check status
        status = get_environment_status(model_dir, video_model_dir, i2v_model_dir, PRIVATE_OUTPUTS_DIR)
        return Success(status)

    except Exception as e:
        logger.error(f"Initialization failed: {e}\n{traceback.format_exc()}")
        return Error(-32000, f"Initialization failed: {e}")


@method
def health_check(params: dict) -> Result:
    """Return system health status"""
    if not initialized:
        return Error(-32000, "Not initialized. Call initialize first.")

    try:
        status = get_environment_status(
            model_loader.model_dir,
            model_loader.video_model_dir,
            model_loader.i2v_model_dir,
            PRIVATE_OUTPUTS_DIR
        )
        return Success(status)
    except Exception as e:
        logger.error(f"Health check failed: {e}\n{traceback.format_exc()}")
        return Error(-32000, f"Health check failed: {e}")


@method
def list_models(params: dict) -> Result:
    """List available models with details"""
    if not initialized:
        return Error(-32000, "Not initialized. Call initialize first.")

    try:
        models = model_loader.list_models()
        return Success(models)
    except Exception as e:
        logger.error(f"List models failed: {e}\n{traceback.format_exc()}")
        return Error(-32000, f"List models failed: {e}")


@method
def generate_image(params: dict) -> Result:
    """Generate image from text prompt"""
    if not initialized:
        return Error(-32000, "Not initialized. Call initialize first.")

    try:
        required = ["prompt", "width", "height", "steps", "guidance", "cpu_offload"]
        for r in required:
            if r not in params:
                return Error(-32602, f"Missing required parameter: {r}")

        result = generation_engine.generate_image(
            prompt=params["prompt"],
            negative_prompt=params.get("negative_prompt"),
            width=params["width"],
            height=params["height"],
            steps=params["steps"],
            guidance=params["guidance"],
            seed=params.get("seed"),
            cpu_offload=params["cpu_offload"],
        )
        return Success(result)
    except Exception as e:
        logger.error(f"Generate image failed: {e}\n{traceback.format_exc()}")
        return Error(-32000, f"Generate image failed: {e}")


@method
def img2img_edit(params: dict) -> Result:
    """Edit image using Img2Img"""
    if not initialized:
        return Error(-32000, "Not initialized. Call initialize first.")

    try:
        required = ["source_image_path", "prompt", "strength", "steps", "guidance", "cpu_offload"]
        for r in required:
            if r not in params:
                return Error(-32602, f"Missing required parameter: {r}")

        result = generation_engine.img2img_edit(
            source_image_path=params["source_image_path"],
            prompt=params["prompt"],
            strength=params["strength"],
            steps=params["steps"],
            guidance=params["guidance"],
            seed=params.get("seed"),
            cpu_offload=params["cpu_offload"],
        )
        return Success(result)
    except Exception as e:
        logger.error(f"Img2Img edit failed: {e}\n{traceback.format_exc()}")
        return Error(-32000, f"Img2Img edit failed: {e}")


@method
def upscale(params: dict) -> Result:
    """Upscale image"""
    if not initialized:
        return Error(-32000, "Not initialized. Call initialize first.")

    try:
        required = ["source_image_path", "scale_factor"]
        for r in required:
            if r not in params:
                return Error(-32602, f"Missing required parameter: {r}")

        result = image_processing_engine.upscale(
            source_image_path=params["source_image_path"],
            scale_factor=params["scale_factor"],
        )
        return Success(result)
    except Exception as e:
        logger.error(f"Upscale failed: {e}\n{traceback.format_exc()}")
        return Error(-32000, f"Upscale failed: {e}")


@method
def restore(params: dict) -> Result:
    """Restore old image"""
    if not initialized:
        return Error(-32000, "Not initialized. Call initialize first.")

    try:
        required = ["source_image_path"]
        for r in required:
            if r not in params:
                return Error(-32602, f"Missing required parameter: {r}")

        result = image_processing_engine.restore(
            source_image_path=params["source_image_path"],
        )
        return Success(result)
    except Exception as e:
        logger.error(f"Restore failed: {e}\n{traceback.format_exc()}")
        return Error(-32000, f"Restore failed: {e}")


@method
def edit(params: dict) -> Result:
    """Edit image with manual parameters"""
    if not initialized:
        return Error(-32000, "Not initialized. Call initialize first.")

    try:
        required = ["source_image_path", "brightness", "contrast", "color", "sharpness", "flip_horizontal", "rotate_deg"]
        for r in required:
            if r not in params:
                return Error(-32602, f"Missing required parameter: {r}")

        result = image_processing_engine.edit(
            source_image_path=params["source_image_path"],
            brightness=params["brightness"],
            contrast=params["contrast"],
            color=params["color"],
            sharpness=params["sharpness"],
            flip_horizontal=params["flip_horizontal"],
            rotate_deg=params["rotate_deg"],
        )
        return Success(result)
    except Exception as e:
        logger.error(f"Edit failed: {e}\n{traceback.format_exc()}")
        return Error(-32000, f"Edit failed: {e}")


@method
def smart_enhance(params: dict) -> Result:
    """Smart AI enhance using Img2Img"""
    if not initialized:
        return Error(-32000, "Not initialized. Call initialize first.")

    try:
        required = ["source_image_path", "strength", "steps", "guidance", "cpu_offload"]
        for r in required:
            if r not in params:
                return Error(-32602, f"Missing required parameter: {r}")

        result = generation_engine.smart_enhance(
            source_image_path=params["source_image_path"],
            prompt=params.get("prompt"),
            strength=params["strength"],
            steps=params["steps"],
            guidance=params["guidance"],
            seed=params.get("seed"),
            cpu_offload=params["cpu_offload"],
        )
        return Success(result)
    except Exception as e:
        logger.error(f"Smart enhance failed: {e}\n{traceback.format_exc()}")
        return Error(-32000, f"Smart enhance failed: {e}")


@method
def generate_video(params: dict) -> Result:
    """Generate video from text"""
    if not initialized:
        return Error(-32000, "Not initialized. Call initialize first.")

    try:
        required = ["prompt", "width", "height", "steps", "guidance", "cpu_offload", "num_frames", "fps"]
        for r in required:
            if r not in params:
                return Error(-32602, f"Missing required parameter: {r}")

        result = video_rendering_engine.generate_video(
            prompt=params["prompt"],
            width=params["width"],
            height=params["height"],
            steps=params["steps"],
            guidance=params["guidance"],
            seed=params.get("seed"),
            cpu_offload=params["cpu_offload"],
            num_frames=params["num_frames"],
            fps=params["fps"],
        )
        return Success(result)
    except Exception as e:
        logger.error(f"Generate video failed: {e}\n{traceback.format_exc()}")
        return Error(-32000, f"Generate video failed: {e}")


@method
def animate_image(params: dict) -> Result:
    """Animate image to video"""
    if not initialized:
        return Error(-32000, "Not initialized. Call initialize first.")

    try:
        required = ["source_image_path", "steps", "guidance", "cpu_offload", "num_frames", "fps"]
        for r in required:
            if r not in params:
                return Error(-32602, f"Missing required parameter: {r}")

        result = video_rendering_engine.animate_image(
            source_image_path=params["source_image_path"],
            prompt=params.get("prompt"),
            steps=params["steps"],
            guidance=params["guidance"],
            seed=params.get("seed"),
            cpu_offload=params["cpu_offload"],
            num_frames=params["num_frames"],
            fps=params["fps"],
        )
        return Success(result)
    except Exception as e:
        logger.error(f"Animate image failed: {e}\n{traceback.format_exc()}")
        return Error(-32000, f"Animate image failed: {e}")


@method
def stress_test_5min(params: dict) -> Result:
    """Run 5-minute stress test"""
    if not initialized:
        return Error(-32000, "Not initialized. Call initialize first.")

    try:
        required = ["prompt", "width", "height", "steps", "guidance", "cpu_offload", "fps"]
        for r in required:
            if r not in params:
                return Error(-32602, f"Missing required parameter: {r}")

        result = video_rendering_engine.stress_test_5min(
            prompt=params["prompt"],
            width=params["width"],
            height=params["height"],
            steps=params["steps"],
            guidance=params["guidance"],
            seed=params.get("seed"),
            cpu_offload=params["cpu_offload"],
            fps=params["fps"],
        )
        return Success(result)
    except Exception as e:
        logger.error(f"Stress test failed: {e}\n{traceback.format_exc()}")
        return Error(-32000, f"Stress test failed: {e}")


if __name__ == "__main__":
    logger.info("Starting NIZARAI JSON-RPC server on stdio")

    for request_line in sys.stdin:
        if not request_line.strip():
            continue

        response = dispatch(request_line)

        if response:
            sys.stdout.write(response + "\n")
            sys.stdout.flush()