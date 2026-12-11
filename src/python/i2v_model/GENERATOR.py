from datetime import datetime, timezone
import gc
import inspect
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import tempfile
from uuid import uuid4
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps, ImageStat
import torch
import streamlit as st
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
import nexus_bridge as _nexus_bridge

Image.MAX_IMAGE_PIXELS = None

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = os.environ.get("LOCAL_IMAGE_MODEL", str(APP_DIR / "model"))
VIDEO_MODEL_DIR = os.environ.get("LOCAL_VIDEO_MODEL", str(APP_DIR / "video_model"))
I2V_MODEL_DIR = os.environ.get("LOCAL_I2V_MODEL", str(APP_DIR / "i2v_model"))
PRIVATE_OUTPUTS_DIR = APP_DIR / "app_private_outputs"
OUTPUTS_DIR = PRIVATE_OUTPUTS_DIR

WEIGHT_EXTENSIONS = (".safetensors", ".bin", ".pt", ".ckpt")
MIN_REAL_WEIGHTS_BYTES = 50 * 1024 * 1024  # 50 MB מינימום למשקולות מודל אמיתיות

DEFAULT_NEGATIVE_PROMPT = (
    "deformed face, asymmetric eyes, bad anatomy, extra limbs, missing limbs, "
    "disfigured, mutated hands, blurry, low resolution, monochrome, black and white, "
    "pitch black, underexposed, dark void, watermark, text, distorted composition, "
    "wrong aspect ratio, unwanted crop"
)

HEBREW_TO_ENGLISH_PHRASES: list[tuple[str, str]] = [
    ("מטבח", "in kitchen"),
    ("חדר שינה", "in bedroom"),
    ("מיטה", "on bed"),
    ("מקלחת", "in shower"),
    ("אמבטיה", "in bathtub"),
    ("סלון", "in living room"),
    ("עומדת", "standing"),
    ("יושבת", "sitting"),
    ("שוכבת", "lying down"),
    ("רוחצת כלים", "washing dishes"),
    ("תמונה", "photo, realistic photograph"),
    ("מציאותי", "photorealistic, raw photo"),
    ("אישה", "woman, female"),
    ("בחורה", "woman, female"),
    ("גבר", "man, male"),
    ("אור טבעי", "natural daylight"),
    ("תאורה רכה", "soft diffused lighting"),
    ("אור שמש", "sunlight"),
    ("שקיעה", "sunset lighting"),
    ("זריחה", "sunrise lighting"),
    ("תאורת סטודיו", "studio lighting"),
    ("צללים רכים", "soft shadows"),
    ("חדות גבוהה", "high sharpness, crisp details"),
    ("צבעים טבעיים", "natural color tones"),
    ("צבעים עשירים", "rich vivid colors"),
    ("תקריב", "close-up shot"),
    ("צילום רחב", "wide angle shot"),
    ("צילום בינוני", "medium shot"),
    ("זווית נמוכה", "low angle shot"),
    ("זווית גבוהה", "high angle shot"),
    ("יער", "in forest"),
    ("הרים", "in mountains"),
    ("חוף ים", "on beach"),
    ("מדבר", "in desert"),
    ("גינה", "in garden"),
    ("מרפסת", "on balcony"),
    ("משרד", "in office"),
    ("בית קפה", "in cafe"),
    ("רחוב", "on street"),
    ("פארק", "in park"),
    ("אגם", "by lake"),
    ("נהר", "by river"),
    ("גשם", "rainy weather"),
    ("שלג", "snowy scene"),
    ("עננים", "cloudy sky"),
    ("שמיים כחולים", "clear blue sky"),
    ("לילה", "night scene"),
    ("בוקר", "morning light"),
    ("צהריים", "midday light"),
    ("ערב", "evening light"),
    ("הליכה", "walking"),
    ("ריצה", "running"),
    ("קפיצה", "jumping"),
    ("הישענות", "leaning"),
    ("הסתכלות קדימה", "looking forward"),
    ("מבט לצד", "looking to the side"),
    ("חיוך קל", "slight natural smile"),
    ("מבט רגוע", "calm expression"),
    ("עץ", "tree"),
    ("פרחים", "flowers"),
    ("שולחן", "table"),
    ("כיסא", "chair"),
    ("ספר", "book"),
    ("כוס קפה", "coffee cup"),
    ("חלון", "window"),
    ("דלת", "door"),
    ("קיר לבן", "white wall"),
    ("רצפת עץ", "wooden floor"),
    ("שטיח", "rug"),
    ("וילון", "curtain"),
    ("מנורה", "lamp"),
    ("שעון", "clock"),
    ("מראה", "mirror"),
    ("תיק", "bag"),
    ("מפתחות", "keys"),
    ("טלפון", "phone"),
    ("מחשב נייד", "laptop"),
    ("מצלמה", "camera"),
    ("עדשה רחבה", "wide lens"),
    ("עומק שדה רדוד", "shallow depth of field"),
    ("רקע מטושטש", "soft bokeh background"),
    ("רקע נקי", "clean background"),
    ("מרקם טבעי", "natural texture"),
    ("עץ אלון", "oak wood"),
    ("בטון חשוף", "exposed concrete"),
    ("זכוכית", "glass"),
    ("מתכת", "metal"),
    ("אבן", "stone"),
    ("קרמיקה", "ceramic"),
    ("בד כותנה", "cotton fabric"),
    ("בד פשתן", "linen fabric"),
    ("צמר", "wool fabric"),
    ("עור", "leather"),
    ("כחול", "blue"),
    ("ירוק", "green"),
    ("אדום", "red"),
    ("צהוב", "yellow"),
    ("כתום", "orange"),
    ("סגול", "purple"),
    ("ורוד", "pink"),
    ("חום", "brown"),
    ("אפור", "gray"),
    ("לבן", "white"),
    ("שחור", "black"),
    ("זהוב", "golden"),
    ("כסוף", "silver"),
    ("טורקיז", "turquoise"),
    ("בז'", "beige"),
    ("קרם", "cream"),
    ("אביב", "spring season"),
    ("קיץ", "summer season"),
    ("סתיו", "autumn season"),
    ("חורף", "winter season"),
    ("שקט", "calm atmosphere"),
    ("שלווה", "peaceful mood"),
    ("דינמי", "dynamic composition"),
    ("סימטרי", "symmetrical framing"),
    ("מינימליסטי", "minimalist style"),
    ("קלאסי", "classic style"),
    ("מודרני", "modern style"),
    ("כפרי", "rustic style"),
]


def _contains_hebrew(text: str) -> bool:
    return bool(re.search(r"[\u0590-\u05FF]", text))


def normalize_prompt_for_model(raw_prompt: str) -> str:
    """ממיר הנחיה טקסטואלית לתיאור אנגלי ממוקד עם שמירה על בהירות, צבע ואיכות."""
    cleaned = " ".join(raw_prompt.strip().split())
    if not cleaned:
        return (
            "clear details, natural colors, balanced lighting, "
            "preserve original composition and aspect ratio, realistic photograph"
        )
    if not _contains_hebrew(cleaned):
        base = cleaned
    else:
        mapped = cleaned
        for heb, eng in HEBREW_TO_ENGLISH_PHRASES:
            if heb in mapped:
                mapped = mapped.replace(heb, f" {eng} ")

        ascii_only = re.sub(r"[\u0590-\u05FF]+", " ", mapped)
        tokens: list[str] = []
        seen: set[str] = set()
        for part in re.split(r"[,;/|\n]+", ascii_only):
            piece = " ".join(part.split()).strip(" -–—.")
            if piece and piece.lower() not in seen:
                seen.add(piece.lower())
                tokens.append(piece)

        base = ", ".join(tokens) if tokens else "realistic photograph, natural lighting"

    quality_boosters = [
        "preserve composition",
        "preserve aspect ratio",
        "natural colors",
        "balanced lighting",
    ]
    lower_base = base.lower()
    for booster in quality_boosters:
        if booster.split()[0] not in lower_base:
            base = f"{base}, {booster}"
    return base


def ensure_private_storage(output_dir: Path = PRIVATE_OUTPUTS_DIR) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    gitignore_path = output_dir / ".gitignore"
    if not gitignore_path.exists():
        gitignore_path.write_text("*\n!.gitignore\n", encoding="utf-8")
    return output_dir


def _check_model_dir_status(model_dir: str) -> tuple[str, bool]:
    model_path = Path(model_dir)
    if not model_path.is_dir():
        return "לא נמצאה", False

    has_index = (model_path / "model_index.json").is_file()
    weight_files = [
        p for p in model_path.rglob("*")
        if p.is_file() and p.suffix.lower() in WEIGHT_EXTENSIONS
    ]
    total_weight_bytes = sum(p.stat().st_size for p in weight_files)
    total_weight_mb = total_weight_bytes / (1024 * 1024)

    if has_index and weight_files and total_weight_bytes >= MIN_REAL_WEIGHTS_BYTES:
        return f"תקין ({total_weight_mb:.0f} MB)", True

    if weight_files and total_weight_bytes >= MIN_REAL_WEIGHTS_BYTES:
        return f"קובץ משקולות בודד ({total_weight_mb:.0f} MB)", True

    if has_index and weight_files:
        return (
            f"קובצי דמה / לא מלא ({total_weight_bytes} B / {total_weight_mb:.2f} MB)",
            False,
        )

    if has_index:
        return "חסרים קובצי משקולות (יש model_index.json)", False

    return "תיקייה קיימת (חסר model_index.json)", False


def get_environment_status(
    model_dir: str = MODEL_DIR,
    video_model_dir: str = VIDEO_MODEL_DIR,
    i2v_model_dir: str = I2V_MODEL_DIR,
    output_dir: Path = PRIVATE_OUTPUTS_DIR,
) -> dict:
    image_status, image_healthy = _check_model_dir_status(model_dir)
    video_status, video_healthy = _check_model_dir_status(video_model_dir)
    i2v_status, i2v_healthy = _check_model_dir_status(i2v_model_dir)

    cuda_available = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_available else "CPU"
    cuda_status = f"זמין ({device_name})" if cuda_available else "לא זמין (CPU)"

    image_count = (
        len([p for p in output_dir.glob("*.png") if p.is_file()])
        if output_dir.is_dir()
        else 0
    )
    video_count = (
        len([p for p in output_dir.glob("*.mp4") if p.is_file()])
        if output_dir.is_dir()
        else 0
    )

    return {
        "model_status": image_status,
        "model_healthy": image_healthy,
        "video_model_status": video_status,
        "video_model_healthy": video_healthy,
        "i2v_model_status": i2v_status,
        "i2v_model_healthy": i2v_healthy,
        "cuda_status": cuda_status,
        "output_count": image_count,
        "video_count": video_count,
    }


def _select_dtype(has_cuda: bool, prefer_bf16: bool = False):
    if not has_cuda:
        return torch.float32
    if prefer_bf16 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _ensure_vae_dtype_compatible(pipe) -> None:
    """מוודא שטיפוס ה-latents תואם לטיפוס ה-VAE בזמן decode למניעת שגיאת Half מול float."""
    vae = getattr(pipe, "vae", None)
    if vae is None or not hasattr(vae, "decode"):
        return
    if getattr(vae, "_dtype_guard_applied", False):
        return

    orig_decode = vae.decode

    def _safe_decode(latents, *args, **kwargs):
        target_dtype = getattr(vae, "dtype", None)
        if isinstance(latents, torch.Tensor) and target_dtype is not None:
            if latents.dtype != target_dtype:
                latents = latents.to(dtype=target_dtype)
        return orig_decode(latents, *args, **kwargs)

    vae.decode = _safe_decode
    vae._dtype_guard_applied = True


def _apply_pipe_memory_helpers(pipe) -> None:
    for method_name, arg in (
        ("enable_attention_slicing", "max"),
        ("enable_vae_slicing", None),
        ("enable_vae_tiling", None),
    ):
        fn = getattr(pipe, method_name, None)
        if callable(fn):
            try:
                fn() if arg is None else fn(arg)
            except Exception:
                pass
    _ensure_vae_dtype_compatible(pipe)


def _release_memory_before_load() -> None:
    """שחרור זיכרון בטוח ללא ipc_collect למניעת כשלים ב-CUDACachingAllocator."""
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        except Exception:
            pass


def _configure_device(pipe, has_cuda: bool, use_cpu_offload: bool):
    _apply_pipe_memory_helpers(pipe)
    if has_cuda:
        if use_cpu_offload:
            if hasattr(_nexus_bridge, "enable_low_vram_sequential_offload"):
                _nexus_bridge.enable_low_vram_sequential_offload(pipe)
            elif callable(getattr(pipe, "enable_sequential_cpu_offload", None)):
                pipe.enable_sequential_cpu_offload()
            else:
                pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")
    else:
        pipe.to("cpu")
    _ensure_vae_dtype_compatible(pipe)
    return pipe


def _call_pipe_compatible(pipe, candidate_kwargs: dict):
    """מתאים פרמטרים דינמית לחתימת __call__ של SDXL / SD / Wan / CogVideo."""
    _ensure_vae_dtype_compatible(pipe)
    clean_kwargs = {k: v for k, v in candidate_kwargs.items() if v is not None}
    if type(pipe) is DiffusionPipeline:
        raise RuntimeError(
            "פייפליין הווידאו/אנימציה נטען כאובייקט DiffusionPipeline בסיסי ללא מודל וידאו ייעודי מותקן."
        )

    sig = None
    try:
        sig = inspect.signature(pipe.__call__)
    except Exception:
        pass

    if sig is None:
        return pipe(**clean_kwargs)

    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_var_kw:
        filtered = dict(clean_kwargs)
    else:
        filtered = {
            k: v for k, v in clean_kwargs.items()
            if k in sig.parameters and k not in {"self", "args", "kwargs"}
        }

    try:
        return pipe(**filtered)
    except TypeError:
        minimal_keys = {
            "prompt",
            "negative_prompt",
            "image",
            "strength",
            "num_frames",
            "num_inference_steps",
            "guidance_scale",
            "generator",
        }
        fallback = {k: v for k, v in filtered.items() if k in minimal_keys}
        return pipe(**fallback)


def _find_single_weight_file(model_path_str: str) -> Path | None:
    p = Path(model_path_str)
    if p.is_file() and p.suffix.lower() in WEIGHT_EXTENSIONS:
        return p
    if p.is_dir():
        candidates = [
            f for f in p.rglob("*")
            if f.is_file() and f.suffix.lower() in WEIGHT_EXTENSIONS
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda f: f.stat().st_size, reverse=True)
        if len(candidates) == 1 or candidates[0].stat().st_size >= MIN_REAL_WEIGHTS_BYTES:
            return candidates[0]
    return None


def _load_single_file_pipeline(weight_file: Path, dtype):
    _release_memory_before_load()
    common_kwargs = {
        "torch_dtype": dtype,
        "safety_checker": None,
        "feature_extractor": None,
    }
    loaders = (
        StableDiffusionXLPipeline.from_single_file,
        StableDiffusionPipeline.from_single_file,
    )
    errors = []
    for loader in loaders:
        kw = dict(common_kwargs)
        try:
            pipe = loader(str(weight_file), **kw)
            if hasattr(pipe, "safety_checker"):
                pipe.safety_checker = None
            if hasattr(pipe, "feature_extractor"):
                pipe.feature_extractor = None
            return pipe
        except TypeError:
            kw.pop("safety_checker", None)
            kw.pop("feature_extractor", None)
            try:
                pipe = loader(str(weight_file), **kw)
                if hasattr(pipe, "safety_checker"):
                    pipe.safety_checker = None
                if hasattr(pipe, "feature_extractor"):
                    pipe.feature_extractor = None
                return pipe
            except Exception as err:
                errors.append(f"{loader.__qualname__}: {err}")
        except Exception as err:
            errors.append(f"{loader.__qualname__}: {err}")
    raise RuntimeError(
        f"טעינת קובץ המשקולות {weight_file.name} נכשלה: {' | '.join(errors)}"
    )


def _is_black_or_flat_image(img: Image.Image) -> bool:
    """בודק אם התמונה שנוצרה היא מסך שחור כמעט מוחלט או שטוח לחלוטין."""
    rgb = img.convert("RGB")
    stat = ImageStat.Stat(rgb)
    mean_luma = sum(stat.mean) / 3.0
    std_luma = sum(stat.stddev) / 3.0
    return mean_luma < 4.0 and std_luma < 2.0


def _polish_image_colors_and_clarity(img: Image.Image) -> Image.Image:
    """מאזן צבעוניות, בהירות וניגודיות כך שהתמונה לא תצא דהויה, מונוכרומטית או חשוכה מדי."""
    rgb = img.convert("RGB")
    stat = ImageStat.Stat(rgb)
    mean_luma = sum(stat.mean) / 3.0
    color_std = sum(stat.stddev) / 3.0

    out = rgb
    if mean_luma < 65.0:
        out = ImageEnhance.Brightness(out).enhance(1.22)
    if color_std < 28.0:
        out = ImageEnhance.Color(out).enhance(1.25)
    out = ImageEnhance.Contrast(out).enhance(1.06)
    return ImageEnhance.Sharpness(out).enhance(1.12).convert("RGB")


def analyze_image_ai_metrics(img: Image.Image) -> dict:
    """מנוע ניתוח תמונה חכם לחישוב מדדי תאורה, צבע וחדות לטובת התאמה אוטומטית של פרמטרי AI."""
    rgb = img.convert("RGB")
    stat = ImageStat.Stat(rgb)
    mean_r, mean_g, mean_b = stat.mean
    std_r, std_g, std_b = stat.stddev
    avg_brightness = (mean_r + mean_g + mean_b) / 3.0
    avg_contrast = (std_r + std_g + std_b) / 3.0
    color_spread = max(abs(mean_r - mean_g), abs(mean_g - mean_b), abs(mean_r - mean_b))

    edge_sample = rgb.resize((min(512, rgb.width), min(512, rgb.height)), Image.Resampling.BILINEAR)
    edges = edge_sample.convert("L").filter(ImageFilter.FIND_EDGES)
    edge_mean = ImageStat.Stat(edges).mean[0]

    suggested_brightness = 1.0
    if avg_brightness < 75.0:
        suggested_brightness = min(1.35, round(1.0 + (75.0 - avg_brightness) / 220.0, 2))
    elif avg_brightness > 195.0:
        suggested_brightness = max(0.80, round(1.0 - (avg_brightness - 195.0) / 260.0, 2))

    suggested_contrast = 1.05
    if avg_contrast < 35.0:
        suggested_contrast = min(1.30, round(1.05 + (35.0 - avg_contrast) / 140.0, 2))

    suggested_color = 1.05
    if color_spread < 12.0 or avg_contrast < 30.0:
        suggested_color = 1.22

    suggested_sharpness = 1.15
    if edge_mean < 14.0:
        suggested_sharpness = min(1.45, round(1.15 + (14.0 - edge_mean) / 45.0, 2))

    return {
        "brightness": round(avg_brightness, 1),
        "contrast": round(avg_contrast, 1),
        "color_spread": round(color_spread, 1),
        "edge_detail": round(edge_mean, 1),
        "suggested_brightness": suggested_brightness,
        "suggested_contrast": suggested_contrast,
        "suggested_color": suggested_color,
        "suggested_sharpness": suggested_sharpness,
    }


def smart_ai_enhance_pil(img: Image.Image) -> tuple[Image.Image, dict]:
    """שיפור חכם מבוסס ניתוח תמונה: מנתח את התמונה ומאזן אוטומטית תאורה, צבע וחדות תוך שמירה על המקור."""
    rgb = img.convert("RGB")
    metrics = analyze_image_ai_metrics(rgb)
    out = edit_image_pil(
        rgb,
        brightness=metrics["suggested_brightness"],
        contrast=metrics["suggested_contrast"],
        color=metrics["suggested_color"],
        sharpness=metrics["suggested_sharpness"],
    )
    return out, metrics


def _build_procedural_fallback_base_image(
    prompt: str,
    seed: int,
    width: int,
    height: int,
) -> Image.Image:
    """מייצר תמונת בסיס צבעונית ומפורטת כגיבוי כשמודל התמונה המקומי אינו זמין או נכשל."""
    w = max(64, min(4096, int(width)))
    h = max(64, min(4096, int(height)))
    s = int(seed) if seed else 42

    c1 = (
        95 + ((s * 37) % 125),
        75 + ((s * 61) % 130),
        110 + ((s * 83) % 115),
    )
    c2 = (
        180 + ((s * 29) % 70),
        90 + ((s * 53) % 110),
        120 + ((s * 97) % 110),
    )
    c3 = (
        60 + ((s * 71) % 120),
        140 + ((s * 43) % 105),
        150 + ((s * 19) % 95),
    )

    img = Image.new("RGB", (w, h), c1)
    draw = ImageDraw.Draw(img, "RGBA")

    for y in range(h):
        t = y / max(1, h - 1)
        row_col = (
            int(c1[0] * (1.0 - t) + c2[0] * t),
            int(c1[1] * (1.0 - t) + c2[1] * t),
            int(c1[2] * (1.0 - t) + c2[2] * t),
        )
        draw.line([(0, y), (w, y)], fill=row_col, width=1)

    step_angle = max(12, min(48, min(w, h) // 16))
    cx, cy = w // 2, h // 2
    max_r = int(math.hypot(cx, cy))
    for r in range(max_r, 12, -step_angle):
        idx = r // max(1, step_angle)
        col = c3 if idx % 2 == 0 else c2
        alpha = 45 + ((idx * 17) % 55)
        draw.ellipse(
            [cx - r, cy - r, cx + r, cy + r],
            outline=(col[0], col[1], col[2], alpha),
            width=max(2, step_angle // 4),
        )

    for k in range(18):
        ang = ((s * 19 + k * 41) % 360) * math.pi / 180.0
        dist = ((k + 1) / 19.0) * min(w, h) * 0.36
        px = int(cx + math.cos(ang) * dist)
        py = int(cy + math.sin(ang) * dist)
        rad = max(14, min(w, h) // (10 + (k % 7)))
        col = c2 if k % 2 == 0 else c3
        draw.ellipse(
            [px - rad, py - rad, px + rad, py + rad],
            fill=(col[0], col[1], col[2], 70),
            outline=(255, 240, 225, 95),
            width=2,
        )

    return _polish_image_colors_and_clarity(img.convert("RGB"))


def _ensure_base_image_for_video(
    pipe,
    prompt: str,
    seed: int,
    width: int,
    height: int,
    steps: int,
    guidance: float,
    use_cpu_offload: bool,
    source_pil_image: Image.Image | None = None,
) -> Image.Image:
    """מבטיח תמונת בסיס RGB תקינה להפקת וידאו בכל מצב (תמונת מקור / מודל תמונה / גיבוי צבעוני)."""
    if source_pil_image is not None:
        rgb_src = _polish_image_colors_and_clarity(source_pil_image.convert("RGB"))
        if not _is_black_or_flat_image(rgb_src):
            return rgb_src

    active_pipe = pipe
    if active_pipe is None:
        try:
            active_pipe = load_pipeline(use_cpu_offload=use_cpu_offload)
        except Exception:
            active_pipe = None

    if active_pipe is not None:
        try:
            gen_img = _generate_clean_base_image(
                pipe=active_pipe,
                prompt=prompt,
                seed=seed,
                width=width,
                height=height,
                steps=max(steps, 20),
                guidance=guidance,
                use_cpu_offload=use_cpu_offload,
            )
            if gen_img is not None and not _is_black_or_flat_image(gen_img):
                return gen_img
        except Exception:
            pass

    return _build_procedural_fallback_base_image(
        prompt=prompt,
        seed=seed,
        width=width,
        height=height,
    )


def _generate_clean_base_image(
    pipe,
    prompt: str,
    seed: int,
    width: int,
    height: int,
    steps: int,
    guidance: float,
    use_cpu_offload: bool,
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
) -> Image.Image:
    """מייצר תמונת בסיס מפורטת עם צבעים ותאורה תקינים ומוודא שאינה מסך שחור."""
    if pipe is None:
        return _build_procedural_fallback_base_image(
            prompt=prompt,
            seed=seed,
            width=width,
            height=height,
        )

    _release_memory_before_load()
    safe_w = max(256, min(1024, (int(width) // 8) * 8))
    safe_h = max(256, min(1024, (int(height) // 8) * 8))
    safe_steps = max(8, min(60, int(steps)))
    safe_guidance = max(1.0, min(15.0, float(guidance)))

    attempts = [
        (seed, safe_steps, safe_guidance, safe_w, safe_h),
        (
            secrets.randbelow(2**31 - 1) + 1,
            max(12, min(safe_steps, 20)),
            min(safe_guidance, 6.5),
            min(safe_w, 512),
            min(safe_h, 512),
        ),
    ]
    last_img: Image.Image | None = None
    last_error: Exception | None = None

    for idx, (att_seed, att_steps, att_guidance, att_w, att_h) in enumerate(attempts):
        try:
            gen = build_generator(att_seed, use_cpu_offload=use_cpu_offload)
            with torch.inference_mode():
                out = _call_pipe_compatible(
                    pipe,
                    {
                        "prompt": prompt,
                        "negative_prompt": negative_prompt,
                        "num_inference_steps": att_steps,
                        "guidance_scale": att_guidance,
                        "width": att_w,
                        "height": att_h,
                        "generator": gen,
                    },
                )
            images = getattr(out, "images", None)
            if not images:
                continue
            img = _polish_image_colors_and_clarity(images[0].convert("RGB"))
            if (img.width, img.height) != (safe_w, safe_h):
                img = img.resize((safe_w, safe_h), resample=Image.Resampling.LANCZOS)
            last_img = img
            if not _is_black_or_flat_image(img):
                return img
            if idx == 0:
                _release_memory_before_load()
        except Exception as err:
            last_error = err
            _release_memory_before_load()
            continue

    if last_img is not None and not _is_black_or_flat_image(last_img):
        return last_img

    if last_error is not None:
        raise RuntimeError(f"הרצת המודל נכשלה: {last_error}") from last_error

    return _build_procedural_fallback_base_image(
        prompt=prompt,
        seed=seed,
        width=safe_w,
        height=safe_h,
    )


def _render_single_variation_frame(
    rgb: Image.Image,
    idx: int,
    total: int,
    width: int,
    height: int,
    dir_x: float,
    dir_y: float,
    zoom_amp: float,
) -> Image.Image:
    progress = 0.0 if total <= 1 else (idx / (total - 1))
    osc = 0.5 - 0.5 * math.cos(2.0 * math.pi * progress * 3.0)
    zoom = 1.0 + zoom_amp * osc
    crop_w = max(64, int(rgb.width / zoom))
    crop_h = max(64, int(rgb.height / zoom))

    max_shift_x = rgb.width * 0.12 * dir_x
    max_shift_y = rgb.height * 0.12 * dir_y

    cx = (rgb.width / 2.0) + max_shift_x * math.sin(2.0 * math.pi * progress * 3.0)
    cy = (rgb.height / 2.0) + max_shift_y * math.sin(2.0 * math.pi * progress * 3.0)

    left = max(0, min(rgb.width - crop_w, int(cx - crop_w / 2.0)))
    top = max(0, min(rgb.height - crop_h, int(cy - crop_h / 2.0)))
    right = min(rgb.width, left + crop_w)
    bottom = min(rgb.height, top + crop_h)

    cropped = rgb.crop((left, top, right, bottom))
    resized = ImageOps.fit(cropped, (width, height), method=Image.Resampling.LANCZOS)

    contrast_factor = 1.0 + 0.06 * osc
    brightness_factor = 1.0 + 0.03 * math.sin(2.0 * math.pi * progress * 4.0)
    frame = ImageEnhance.Contrast(resized).enhance(contrast_factor)
    frame = ImageEnhance.Brightness(frame).enhance(brightness_factor)
    return frame.convert("RGB")


def _motion_params_from_hint(seed: int, motion_hint: str) -> tuple[float, float, float]:
    hint_lower = (motion_hint or "").lower()
    dir_x = -1.0 if ("left" in hint_lower or "שמאל" in hint_lower) else (
        1.0 if ("right" in hint_lower or "ימין" in hint_lower) else math.cos((seed % 360) * math.pi / 180.0)
    )
    dir_y = -1.0 if ("up" in hint_lower or "מעלה" in hint_lower or "למעלה" in hint_lower) else (
        1.0 if ("down" in hint_lower or "מטה" in hint_lower or "למטה" in hint_lower) else math.sin((seed % 360) * math.pi / 180.0)
    )
    zoom_amp = 0.24 if ("zoom" in hint_lower or "close" in hint_lower or "קרוב" in hint_lower) else 0.18
    return dir_x, dir_y, zoom_amp


def _build_scene_keyframes(
    base_image: Image.Image,
    seed: int,
    num_frames: int,
) -> list[Image.Image]:
    """מייצר כמה נקודות מפתח (keyframes) מבוססות וריאציות צבעוניות/זוויתיות כדי שבסרטון ארוך לא תהיה תמונה אחת קפואה."""
    rgb = _polish_image_colors_and_clarity(base_image.convert("RGB"))
    num_scenes = 4 if num_frames >= 600 else 2
    keyframes: list[Image.Image] = [rgb]

    for s_idx in range(1, num_scenes):
        angle = ((seed + s_idx * 47) % 13) - 6
        if abs(angle) > 0:
            rotated = rgb.rotate(angle, expand=False, resample=Image.Resampling.BICUBIC)
        else:
            rotated = rgb.copy()
        crop_w = int(rotated.width * 0.86)
        crop_h = int(rotated.height * 0.86)
        off_x = int(((s_idx * 37 + seed) % 21 - 10) / 100.0 * rotated.width)
        off_y = int(((s_idx * 53 + seed) % 21 - 10) / 100.0 * rotated.height)
        left = max(0, min(rotated.width - crop_w, (rotated.width - crop_w) // 2 + off_x))
        top = max(0, min(rotated.height - crop_h, (rotated.height - crop_h) // 2 + off_y))
        cropped = rotated.crop((left, top, left + crop_w, top + crop_h))
        fitted = ImageOps.fit(cropped, rgb.size, method=Image.Resampling.LANCZOS)
        fitted = ImageEnhance.Color(fitted).enhance(1.0 + 0.08 * ((s_idx % 2) * 2 - 1))
        fitted = ImageEnhance.Brightness(fitted).enhance(1.0 + 0.04 * ((s_idx % 2) * 2 - 1))
        keyframes.append(_polish_image_colors_and_clarity(fitted))

    return keyframes


def build_image_variation_frames(
    base_image: Image.Image,
    num_frames: int,
    width: int,
    height: int,
    seed: int,
    motion_hint: str = "",
) -> list[Image.Image]:
    """מייצר רצף פריימים מגוון וצבעוני לאורך כל הסרטון (כולל מעבר בין סצנות/זוויות בסרטונים ארוכים)."""
    if base_image is None:
        base_image = _build_procedural_fallback_base_image(
            prompt=motion_hint,
            seed=seed,
            width=width,
            height=height,
        )

    rgb = base_image.convert("RGB")
    if _is_black_or_flat_image(rgb):
        rgb = _build_procedural_fallback_base_image(
            prompt=motion_hint,
            seed=seed,
            width=rgb.width,
            height=rgb.height,
        )

    total = max(2, int(num_frames))
    keyframes = _build_scene_keyframes(rgb, seed=seed, num_frames=total)
    num_segs = len(keyframes)
    seg_len = max(1, math.ceil(total / num_segs))

    frames: list[Image.Image] = []
    for seg_idx, kf in enumerate(keyframes):
        start_f = seg_idx * seg_len
        if start_f >= total:
            break
        end_f = min(total, (seg_idx + 1) * seg_len)
        local_total = max(1, end_f - start_f)
        dir_x, dir_y, zoom_amp = _motion_params_from_hint(
            seed + seg_idx * 73,
            f"{motion_hint} {'zoom' if seg_idx % 2 == 1 else ''}",
        )
        next_kf = keyframes[(seg_idx + 1) % num_segs]
        blend_window = max(1, min(12, local_total // 6))

        for local_i in range(local_total):
            f_cur = _render_single_variation_frame(
                kf, local_i, local_total, width, height, dir_x, dir_y, zoom_amp
            )
            if num_segs > 1 and local_i >= local_total - blend_window:
                alpha = (local_i - (local_total - blend_window) + 1) / (blend_window + 1)
                f_next = _render_single_variation_frame(
                    next_kf, 0, local_total, width, height, -dir_x, -dir_y, zoom_amp
                )
                f_cur = Image.blend(f_cur, f_next, alpha=max(0.0, min(1.0, alpha * 0.65)))
            frames.append(f_cur.convert("RGB"))
            if len(frames) >= total:
                break

    return frames[:total]


class VideoFramesOutput:
    def __init__(self, frames: list[Image.Image]):
        self.frames = [frames]


class ImageVariationVideoPipeline:
    """מחלקת פולבק לווידאו/אנימציה כשאין מחלקת AutoPipeline לווידאו ב-diffusers או מודל וידאו ייעודי."""

    def __init__(self, image_pipe=None, model_dir: str = ""):
        self.image_pipe = image_pipe
        self.model_dir = model_dir

    @classmethod
    def from_pretrained(cls, model_dir: str, **kwargs):
        return cls(image_pipe=None, model_dir=model_dir)

    def __call__(
        self,
        prompt: str = "",
        image: Image.Image | None = None,
        num_frames: int = 3000,
        num_inference_steps: int = 20,
        guidance_scale: float = 6.0,
        width: int = 512,
        height: int = 512,
        generator=None,
        **kwargs,
    ) -> VideoFramesOutput:
        seed_val = 42
        if generator is not None and hasattr(generator, "initial_seed"):
            try:
                seed_val = int(generator.initial_seed())
            except Exception:
                seed_val = 42

        base_img = _ensure_base_image_for_video(
            pipe=self.image_pipe,
            prompt=prompt,
            seed=seed_val,
            width=width,
            height=height,
            steps=num_inference_steps,
            guidance=guidance_scale,
            use_cpu_offload=True,
            source_pil_image=image,
        )

        frames = build_image_variation_frames(
            base_image=base_img,
            num_frames=num_frames,
            width=width,
            height=height,
            seed=seed_val,
            motion_hint=prompt,
        )
        return VideoFramesOutput(frames)


import diffusers as _diffusers_mod
if not hasattr(_diffusers_mod, "AutoPipelineForText2Video"):
    setattr(_diffusers_mod, "AutoPipelineForText2Video", ImageVariationVideoPipeline)
if not hasattr(_diffusers_mod, "AutoPipelineForImage2Video"):
    setattr(_diffusers_mod, "AutoPipelineForImage2Video", ImageVariationVideoPipeline)


def _load_video_pretrained(model_dir: str, dtype):
    status_text, is_healthy = _check_model_dir_status(model_dir)
    if not is_healthy:
        return ImageVariationVideoPipeline(image_pipe=None, model_dir=model_dir)

    candidates = []
    for name in ("AutoPipelineForText2Video", "AutoPipelineForImage2Video"):
        cls = getattr(_diffusers_mod, name, None)
        if cls is not None and cls not in candidates:
            candidates.append(cls)

    for cls in candidates:
        if cls is ImageVariationVideoPipeline:
            return cls.from_pretrained(model_dir)
        for kw in (
            {"torch_dtype": dtype, "local_files_only": True, "use_safetensors": True},
            {"local_files_only": True, "use_safetensors": True},
        ):
            try:
                pipe = cls.from_pretrained(model_dir, **kw)
                if type(pipe) is DiffusionPipeline:
                    continue
                return pipe
            except TypeError:
                continue
            except Exception:
                break

    return ImageVariationVideoPipeline(image_pipe=None, model_dir=model_dir)


@st.cache_resource(show_spinner=False)
def load_pipeline(use_cpu_offload: bool = True):
    _release_memory_before_load()
    has_cuda = torch.cuda.is_available()
    dtype = _select_dtype(has_cuda)

    single_file = _find_single_weight_file(MODEL_DIR)
    if single_file is not None:
        pipe = _load_single_file_pipeline(single_file, dtype)
        return _configure_device(pipe, has_cuda, use_cpu_offload)

    if not os.path.isdir(MODEL_DIR):
        raise FileNotFoundError(f"לא נמצאה תיקיית מודל תמונה מקומית: {MODEL_DIR}")

    load_kwargs = {
        "local_files_only": True,
        "use_safetensors": True,
    }
    if has_cuda:
        load_kwargs["torch_dtype"] = dtype
        load_kwargs["variant"] = "fp16" if dtype == torch.float16 else None
        try:
            pipe = AutoPipelineForText2Image.from_pretrained(
                MODEL_DIR,
                **{k: v for k, v in load_kwargs.items() if v is not None},
            )
        except Exception:
            load_kwargs.pop("variant", None)
            pipe = AutoPipelineForText2Image.from_pretrained(MODEL_DIR, **load_kwargs)
    else:
        load_kwargs["torch_dtype"] = torch.float32
        pipe = AutoPipelineForText2Image.from_pretrained(MODEL_DIR, **load_kwargs)

    return _configure_device(pipe, has_cuda, use_cpu_offload)


@st.cache_resource(show_spinner=False)
def load_img2img_pipeline(use_cpu_offload: bool = True):
    """טוען פייפליין Img2Img מהמודל המקומי או ממיר את פייפליין התמונה הקיים."""
    _release_memory_before_load()
    has_cuda = torch.cuda.is_available()
    dtype = _select_dtype(has_cuda)

    single_file = _find_single_weight_file(MODEL_DIR)
    if single_file is not None:
        img2img_loaders = (
            getattr(StableDiffusionXLImg2ImgPipeline, "from_single_file", None),
            getattr(StableDiffusionImg2ImgPipeline, "from_single_file", None),
        )
        for loader in img2img_loaders:
            if loader is None:
                continue
            try:
                pipe = loader(
                    str(single_file),
                    torch_dtype=dtype,
                    safety_checker=None,
                    feature_extractor=None,
                )
                if hasattr(pipe, "safety_checker"):
                    pipe.safety_checker = None
                if hasattr(pipe, "feature_extractor"):
                    pipe.feature_extractor = None
                return _configure_device(pipe, has_cuda, use_cpu_offload)
            except Exception:
                continue

    if os.path.isdir(MODEL_DIR):
        try:
            pipe = AutoPipelineForImage2Image.from_pretrained(
                MODEL_DIR,
                torch_dtype=dtype,
                local_files_only=True,
                use_safetensors=True,
                safety_checker=None,
            )
            if hasattr(pipe, "safety_checker"):
                pipe.safety_checker = None
            return _configure_device(pipe, has_cuda, use_cpu_offload)
        except Exception:
            pass

    base_t2i = load_pipeline(use_cpu_offload=use_cpu_offload)
    if isinstance(base_t2i, StableDiffusionXLPipeline) and hasattr(
        StableDiffusionXLImg2ImgPipeline, "from_pipe"
    ):
        return _configure_device(
            StableDiffusionXLImg2ImgPipeline.from_pipe(base_t2i), has_cuda, use_cpu_offload
        )
    if isinstance(base_t2i, StableDiffusionPipeline) and hasattr(
        StableDiffusionImg2ImgPipeline, "from_pipe"
    ):
        return _configure_device(
            StableDiffusionImg2ImgPipeline.from_pipe(base_t2i), has_cuda, use_cpu_offload
        )
    return base_t2i


@st.cache_resource(show_spinner=False)
def load_video_pipeline(use_cpu_offload: bool = True):
    _release_memory_before_load()
    has_cuda = torch.cuda.is_available()
    pipe = _load_video_pretrained(
        VIDEO_MODEL_DIR,
        _select_dtype(has_cuda, prefer_bf16=True),
    )
    if isinstance(pipe, ImageVariationVideoPipeline):
        return pipe
    return _configure_device(pipe, has_cuda, use_cpu_offload)


@st.cache_resource(show_spinner=False)
def load_image_to_video_pipeline(use_cpu_offload: bool = True):
    _release_memory_before_load()
    has_cuda = torch.cuda.is_available()
    pipe = _load_video_pretrained(
        I2V_MODEL_DIR,
        _select_dtype(has_cuda, prefer_bf16=True),
    )
    if isinstance(pipe, ImageVariationVideoPipeline):
        return pipe
    return _configure_device(pipe, has_cuda, use_cpu_offload)


def upload_source_image_file(
    uploaded_file,
    output_dir: Path = PRIVATE_OUTPUTS_DIR,
) -> tuple[Image.Image, Path]:
    """פונקציה ייעודית להעלאת תמונה מהמחשב, המרתה ל-RGB ושמירתה בתיקייה הפרטית."""
    if uploaded_file is None:
        raise RuntimeError("לא נבחחר קובץ תמונה להעלאה.")
    ensure_private_storage(output_dir)
    with Image.open(uploaded_file) as raw_img:
        rgb = _polish_image_colors_and_clarity(raw_img.convert("RGB"))
    if _is_black_or_flat_image(rgb):
        raise RuntimeError("התמונה שהועלתה ריקה או שחורה לחלוטין.")
    saved_path = build_unique_output_path(output_dir, prefix="uploaded", extension=".png")
    rgb.save(saved_path, format="PNG")
    save_image_metadata(
        image_path=saved_path,
        seed=0,
        width=rgb.width,
        height=rgb.height,
        num_inference_steps=1,
        guidance_scale=1.0,
    )
    return rgb, saved_path


def generate_color_video_from_text(
    client_text: str,
    seed: int,
    width: int,
    height: int,
    steps: int,
    guidance: float,
    num_frames: int,
    fps: int,
    use_cpu_offload: bool,
) -> tuple[Path, str, dict, str]:
    """מייצר סרטון MP4 צבעוני ישירות מטקסט — גם ללא תמונה קיימת."""
    raw = (client_text or "").strip()
    effective_prompt = normalize_prompt_for_model(
        raw if raw else "realistic photograph, rich vivid colors, balanced lighting"
    )
    if "color" not in effective_prompt.lower() and "vibrant" not in effective_prompt.lower():
        effective_prompt = f"{effective_prompt}, rich vivid colors, natural lighting"

    mp4_path, status_msg, qa_report = generate_direct_video_with_fallback(
        effective_prompt=effective_prompt,
        seed=seed,
        width=width,
        height=height,
        steps=max(steps, 20),
        guidance=guidance,
        num_frames=num_frames,
        fps=fps,
        use_cpu_offload=use_cpu_offload,
        source_pil_image=None,
    )
    return mp4_path, status_msg, qa_report, effective_prompt


def upscale_image_pil(img: Image.Image, scale_factor: float = 2.0) -> Image.Image:
    """הגדלת רזולוציית תמונה ושמירה על פרופורציות וחדות עם הגנה מפני חריגת ממדים קיצונית."""
    rgb = img.convert("RGB")
    factor = max(1.0, min(4.0, float(scale_factor)))
    max_side = 4096
    new_w = max(64, min(max_side, int(round(rgb.width * factor))))
    new_h = max(64, min(max_side, int(round(rgb.height * factor))))
    upscaled = rgb.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)
    return ImageEnhance.Sharpness(upscaled).enhance(1.25).convert("RGB")


def restore_old_image_pil(img: Image.Image) -> Image.Image:
    """שחזור תמונה ישנה: איזון תאורה/ניגודיות, הפחתת רעש קל ושיפור חדות תוך שמירה על יחס המקור."""
    rgb = img.convert("RGB")
    denoised = rgb.filter(ImageFilter.MedianFilter(size=3))
    blended = Image.blend(rgb, denoised, alpha=0.45)
    auto_bal = ImageOps.autocontrast(blended, cutoff=1)
    merged = Image.blend(blended, auto_bal, alpha=0.55)
    merged = ImageEnhance.Color(merged).enhance(1.12)
    merged = ImageEnhance.Contrast(merged).enhance(1.10)
    return ImageEnhance.Sharpness(merged).enhance(1.30).convert("RGB")


def edit_image_pil(
    img: Image.Image,
    brightness: float = 1.0,
    contrast: float = 1.0,
    color: float = 1.0,
    sharpness: float = 1.0,
    flip_horizontal: bool = False,
    rotate_deg: int = 0,
    target_size: tuple[int, int] | None = None,
) -> Image.Image:
    """עריכת תמונה מלאה (בהירות, ניגודיות, רוויה, חדות, היפוך, סיבוב וגודל) תוך שמירה על יחס."""
    out = img.convert("RGB")
    if rotate_deg % 360 != 0:
        out = out.rotate(-(rotate_deg % 360), expand=True, resample=Image.Resampling.BICUBIC)
    if flip_horizontal:
        out = ImageOps.mirror(out)
    if target_size is not None:
        out = out.resize(target_size, resample=Image.Resampling.LANCZOS)
    if brightness != 1.0:
        out = ImageEnhance.Brightness(out).enhance(brightness)
    if contrast != 1.0:
        out = ImageEnhance.Contrast(out).enhance(contrast)
    if color != 1.0:
        out = ImageEnhance.Color(out).enhance(color)
    if sharpness != 1.0:
        out = ImageEnhance.Sharpness(out).enhance(sharpness)
    return out.convert("RGB")


def _fit_image_for_img2img(rgb: Image.Image, max_side: int = 896) -> tuple[Image.Image, tuple[int, int]]:
    """מתאים תמונה לרזולוציה תואמת למודל תוך שמירה מדויקת על יחס הרוחב-גובה והקומפוזיציה המקורית."""
    orig_size = rgb.size
    w, h = rgb.width, rgb.height
    scale = min(1.0, float(max_side) / float(max(w, h)))
    work_w = max(256, min(max_side, (int(round(w * scale)) // 8) * 8))
    work_h = max(256, min(max_side, (int(round(h * scale)) // 8) * 8))
    if (work_w, work_h) != (w, h):
        fitted = rgb.resize((work_w, work_h), resample=Image.Resampling.LANCZOS)
    else:
        fitted = rgb.copy()
    return fitted.convert("RGB"), orig_size


def _extract_pose_structure_map(rgb: Image.Image) -> Image.Image:
    """מפיק מפת קווי תנוחה ומבנה גוף (Pose Structure Map) מ-PIL לצורך שמירה על התנוחה בעריכה."""
    gray = rgb.convert("L")
    edges = gray.filter(ImageFilter.FIND_EDGES)
    enhanced_edges = ImageOps.autocontrast(edges, cutoff=2)
    return Image.merge("RGB", (enhanced_edges, enhanced_edges, enhanced_edges))


def _clean_natural_face_finish(edited_rgb: Image.Image) -> Image.Image:
    """מיישם סיום צבע וחדות טבעי ללא ערבוב כפול שעלול לעוות פנים."""
    polished = _polish_image_colors_and_clarity(edited_rgb)
    return polished.filter(ImageFilter.UnsharpMask(radius=0.8, percent=70, threshold=4)).convert("RGB")


def pose_guided_img2img_edit(
    source_img: Image.Image,
    custom_prompt: str,
    seed: int,
    steps: int,
    guidance: float,
    strength: float,
    use_cpu_offload: bool,
    pose_weight: float = 0.25,
) -> Image.Image:
    """עריכת Img2Img מוכוונת תנוחה (Pose Preservation / Pose-Guided Image Editing) השומרת על תנוחה, פנים וקומפוזיציה."""
    if source_img is None:
        raise RuntimeError("לא נבחרה תמונת מקור לעריכת תנוחה ב-AI.")

    _release_memory_before_load()
    raw_rgb = source_img.convert("RGB")
    work_rgb, orig_size = _fit_image_for_img2img(raw_rgb, max_side=896)

    clamped_pose_weight = max(0.05, min(0.60, float(pose_weight)))
    pose_map = _extract_pose_structure_map(work_rgb)
    guided_input = Image.blend(work_rgb, pose_map, alpha=clamped_pose_weight * 0.35).convert("RGB")

    user_part = normalize_prompt_for_model(custom_prompt) if (custom_prompt or "").strip() else ""
    pose_and_face_guard = (
        "strict pose preservation, exact body posture, limb positions, and head orientation, "
        "real human face, natural unedited facial structure, authentic eyes nose and mouth, "
        "exact original identity, preserve composition and aspect ratio, natural realistic photograph"
    )
    final_prompt = f"{pose_and_face_guard}, {user_part}" if user_part else pose_and_face_guard
    safe_strength = max(0.14, min(float(strength), 0.32))

    i2i_pipe = load_img2img_pipeline(use_cpu_offload=use_cpu_offload)
    gen = build_generator(seed, use_cpu_offload=True)
    with torch.inference_mode():
        res = _call_pipe_compatible(
            i2i_pipe,
            {
                "prompt": final_prompt,
                "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
                "image": guided_input,
                "strength": safe_strength,
                "num_inference_steps": int(steps),
                "guidance_scale": float(guidance),
                "generator": gen,
            },
        )
    images = getattr(res, "images", None)
    if not images:
        raise RuntimeError("המודל לא החזיר תמונה לעיבוד Pose-Guided Img2Img.")

    candidate = _clean_natural_face_finish(images[0].convert("RGB"))
    if _is_black_or_flat_image(candidate):
        raise RuntimeError("התוצאה שנוצרה מהמודל שחורה/ריקה לחלוטין.")

    if candidate.size != orig_size:
        target_restore_size = (
            min(2048, orig_size[0]),
            min(2048, orig_size[1]),
        )
        candidate = candidate.resize(target_restore_size, resample=Image.Resampling.LANCZOS)

    return candidate.convert("RGB")


def smart_img2img_edit(
    source_img: Image.Image,
    custom_prompt: str,
    seed: int,
    steps: int,
    guidance: float,
    strength: float,
    use_cpu_offload: bool,
) -> Image.Image:
    """מנוע עריכת תמונה מבוסס AI (Img2Img) השומר על קומפוזיציה, יחס רוחב-גובה ופרטים מקוריים."""
    if source_img is None:
        raise RuntimeError("לא נבחרה תמונת מקור לעריכת AI.")

    _release_memory_before_load()
    raw_rgb = source_img.convert("RGB")
    work_rgb, orig_size = _fit_image_for_img2img(raw_rgb, max_side=896)

    user_part = normalize_prompt_for_model(custom_prompt) if (custom_prompt or "").strip() else ""
    fidelity_guard = (
        "keep exact composition, preserve aspect ratio, maintain original layout and lighting, "
        "clean detailed textures, realistic photograph"
    )
    final_prompt = f"{user_part}, {fidelity_guard}" if user_part else fidelity_guard
    safe_strength = max(0.20, min(float(strength), 0.50))

    i2i_pipe = load_img2img_pipeline(use_cpu_offload=use_cpu_offload)
    gen = build_generator(seed, use_cpu_offload=True)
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
        raise RuntimeError("המודל לא החזיר תמונה לעיבוד Img2Img.")

    candidate = _polish_image_colors_and_clarity(images[0].convert("RGB"))
    if _is_black_or_flat_image(candidate):
        raise RuntimeError("התוצאה שנוצרה מהמודל שחורה/ריקה לחלוטין.")

    if candidate.size != orig_size:
        target_restore_size = (
            min(2048, orig_size[0]),
            min(2048, orig_size[1]),
        )
        candidate = candidate.resize(target_restore_size, resample=Image.Resampling.LANCZOS)

    return candidate.convert("RGB")


def _find_ffmpeg_binary() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _attach_audio_to_mp4(mp4_path: Path, audio_file_path: Path | None = None, duration_sec: float = 0.0) -> bool:
    """מוסיף ערוץ שמע AAC לקובץ MP4 קיים (מקובץ שמע חיצוני או פס קול שקט תקני למניעת וידאו אילם)."""
    ffmpeg_exe = _find_ffmpeg_binary()
    if not ffmpeg_exe or not mp4_path.is_file():
        return False

    tmp_out = mp4_path.parent / f".audio_{uuid4().hex[:8]}_{mp4_path.name}"
    try:
        if audio_file_path is not None and audio_file_path.is_file():
            cmd = [
                ffmpeg_exe,
                "-y",
                "-i",
                str(mp4_path),
                "-stream_loop",
                "-1",
                "-i",
                str(audio_file_path),
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-shortest",
                str(tmp_out),
            ]
        else:
            dur_val = max(0.5, float(duration_sec)) if duration_sec > 0 else 1.0
            cmd = [
                ffmpeg_exe,
                "-y",
                "-i",
                str(mp4_path),
                "-f",
                "lavfi",
                "-i",
                f"anullsrc=r=44100:cl=stereo:d={dur_val:.2f}",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "64k",
                "-shortest",
                str(tmp_out),
            ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and tmp_out.is_file() and tmp_out.stat().st_size > 1024:
            tmp_out.replace(mp4_path)
            return True
        return False
    except Exception:
        return False
    finally:
        if tmp_out.is_file():
            try:
                tmp_out.unlink()
            except Exception:
                pass


def _concat_mp4_with_ffmpeg(ffmpeg_exe: str, part_paths: list[Path], mp4_path: Path) -> bool:
    list_file = mp4_path.parent / f".concat_{uuid4().hex[:8]}.txt"
    try:
        lines = [f"file '{p.resolve().as_posix()}'" for p in part_paths]
        list_file.write_text("\n".join(lines), encoding="utf-8")
        cmd = [
            ffmpeg_exe,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            "-c",
            "copy",
            str(mp4_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        return proc.returncode == 0 and mp4_path.is_file() and mp4_path.stat().st_size > 1024
    except Exception:
        return False
    finally:
        if list_file.is_file():
            try:
                list_file.unlink()
            except Exception:
                pass


def render_mp4_from_frames(frames, mp4_path: Path, fps: int = 10, audio_file_path: Path | None = None) -> Path:
    ensure_private_storage(mp4_path.parent)
    frame_list = list(frames)
    if not frame_list:
        raise RuntimeError("אין פריימים לייצוא וידאו.")

    duration_sec = len(frame_list) / max(1, fps)

    if len(frame_list) <= 300:
        export_to_video(frame_list, str(mp4_path), fps=fps)
        _attach_audio_to_mp4(mp4_path, audio_file_path=audio_file_path, duration_sec=duration_sec)
        return mp4_path

    chunk_size = 300
    part_paths: list[Path] = []
    ffmpeg_exe = _find_ffmpeg_binary()
    with tempfile.TemporaryDirectory(prefix="mp4_chunks_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        for start in range(0, len(frame_list), chunk_size):
            sub_frames = frame_list[start : start + chunk_size]
            part_file = tmp_path / f"part_{start:05d}.mp4"
            export_to_video(sub_frames, str(part_file), fps=fps)
            part_paths.append(part_file)

        if ffmpeg_exe and _concat_mp4_with_ffmpeg(ffmpeg_exe, part_paths, mp4_path):
            _attach_audio_to_mp4(mp4_path, audio_file_path=audio_file_path, duration_sec=duration_sec)
            return mp4_path

    export_to_video(frame_list, str(mp4_path), fps=fps)
    _attach_audio_to_mp4(mp4_path, audio_file_path=audio_file_path, duration_sec=duration_sec)
    return mp4_path


def verify_video_output(mp4_path: Path, frames: list[Image.Image], fps: int) -> dict:
    """בדיקת איכות ואבחון אמיתית לוידאו שנוצר: קיום, גודל, משך והיעדר מסך שחור."""
    exists = mp4_path.is_file()
    size_bytes = mp4_path.stat().st_size if exists else 0
    frame_count = len(frames) if frames else 0
    actual_duration_sec = frame_count / max(1, fps)

    sample_indices = sorted(
        set([0, max(0, frame_count // 2), max(0, frame_count - 1)])
    ) if frame_count > 0 else []

    luma_means: list[float] = []
    luma_stds: list[float] = []
    for idx in sample_indices:
        rgb = frames[idx].convert("RGB")
        st_info = ImageStat.Stat(rgb)
        luma_means.append(round(sum(st_info.mean) / 3.0, 2))
        luma_stds.append(round(sum(st_info.stddev) / 3.0, 2))

    avg_mean = round(sum(luma_means) / len(luma_means), 2) if luma_means else 0.0
    avg_std = round(sum(luma_stds) / len(luma_stds), 2) if luma_stds else 0.0
    is_non_black = bool(
        exists and size_bytes > 1024 and frame_count >= 2 and (avg_mean >= 4.0 or avg_std >= 2.0)
    )

    return {
        "exists": exists,
        "size_kb": round(size_bytes / 1024, 1),
        "frame_count": frame_count,
        "fps": fps,
        "duration_sec": round(actual_duration_sec, 1),
        "avg_brightness": avg_mean,
        "avg_detail_std": avg_std,
        "passed": is_non_black,
    }


def generate_direct_video_with_fallback(
    effective_prompt: str,
    seed: int,
    width: int,
    height: int,
    steps: int,
    guidance: float,
    num_frames: int,
    fps: int,
    use_cpu_offload: bool,
    source_pil_image: Image.Image | None = None,
    audio_file_path: Path | None = None,
) -> tuple[Path, str, dict]:
    """מייצר וידאו MP4 מתמונה שהועלתה/נבחרה או מטקסט דרך מודל וידאו / וריאציות תמונה."""
    _, video_healthy = _check_model_dir_status(VIDEO_MODEL_DIR)
    mp4_path = build_unique_output_path(PRIVATE_OUTPUTS_DIR, prefix="video", extension=".mp4")
    duration_sec = num_frames / max(1, fps)

    if source_pil_image is not None:
        base_image = _ensure_base_image_for_video(
            pipe=None,
            prompt=effective_prompt,
            seed=seed,
            width=width,
            height=height,
            steps=max(steps, 20),
            guidance=guidance,
            use_cpu_offload=use_cpu_offload,
            source_pil_image=source_pil_image,
        )
    elif video_healthy:
        vid_pipe = load_video_pipeline(use_cpu_offload=use_cpu_offload)
        if not isinstance(vid_pipe, ImageVariationVideoPipeline):
            try:
                generator = build_generator(seed, use_cpu_offload=use_cpu_offload)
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
                render_mp4_from_frames(frames, mp4_path, fps=fps, audio_file_path=audio_file_path)
                report = verify_video_output(mp4_path, frames, fps=fps)
                if report["passed"]:
                    save_media_metadata(
                        media_path=mp4_path,
                        media_type="video",
                        seed=seed,
                        width=width,
                        height=height,
                        num_inference_steps=steps,
                        guidance_scale=guidance,
                        num_frames=len(frames),
                        fps=fps,
                    )
                    return (
                        mp4_path,
                        f"הסרטון נשמר כ־{mp4_path.name} ({len(frames)} פריימים, ~{duration_sec:.1f} שניות)",
                        report,
                    )
            except Exception:
                pass
        base_image = _ensure_base_image_for_video(
            pipe=None,
            prompt=effective_prompt,
            seed=seed,
            width=width,
            height=height,
            steps=max(steps, 20),
            guidance=guidance,
            use_cpu_offload=use_cpu_offload,
            source_pil_image=None,
        )
    else:
        base_image = _ensure_base_image_for_video(
            pipe=None,
            prompt=effective_prompt,
            seed=seed,
            width=width,
            height=height,
            steps=max(steps, 20),
            guidance=guidance,
            use_cpu_offload=use_cpu_offload,
            source_pil_image=None,
        )

    frames = build_image_variation_frames(
        base_image=base_image,
        num_frames=num_frames,
        width=width,
        height=height,
        seed=seed,
        motion_hint=effective_prompt,
    )
    render_mp4_from_frames(frames, mp4_path, fps=fps, audio_file_path=audio_file_path)
    report = verify_video_output(mp4_path, frames, fps=fps)
    if not report["passed"]:
        raise RuntimeError(f"קליפ הווריאציות נכשל בבדיקת התקינות (מסך שחור/ריק): {report}")

    save_media_metadata(
        media_path=mp4_path,
        media_type="video_from_image_variations",
        seed=seed,
        width=width,
        height=height,
        num_inference_steps=max(steps, 20),
        guidance_scale=guidance,
        num_frames=len(frames),
        fps=fps,
    )
    return (
        mp4_path,
        f"נוצר קליפ MP4 ({len(frames)} פריימים, ~{duration_sec:.1f} שניות) ונשמר כ־{mp4_path.name}",
        report,
    )


def run_5min_video_self_check(
    prompt: str,
    seed: int,
    width: int,
    height: int,
    steps: int,
    guidance: float,
    fps: int,
    use_cpu_offload: bool,
    source_pil_image: Image.Image | None = None,
) -> dict:
    """מריץ בדיקה עצמית מלאה להפקת סרטון באורך 300 שניות (5 דקות) ומוודא שאינו שחור ושאורכו תואם."""
    target_seconds = 300
    target_frames = min(3600, max(8, target_seconds * max(1, fps)))
    effective_prompt = normalize_prompt_for_model(prompt)

    mp4_path, status_msg, qa_report = generate_direct_video_with_fallback(
        effective_prompt=effective_prompt,
        seed=seed,
        width=width,
        height=height,
        steps=steps,
        guidance=guidance,
        num_frames=target_frames,
        fps=fps,
        use_cpu_offload=use_cpu_offload,
        source_pil_image=source_pil_image,
    )
    return {
        "mp4_path": str(mp4_path),
        "status_msg": status_msg,
        "target_seconds": target_seconds,
        "target_frames": target_frames,
        "qa_report": qa_report,
    }


def build_generator(seed: int | None, use_cpu_offload: bool) -> torch.Generator | None:
    if seed is None:
        seed = secrets.randbelow(2**31 - 1) + 1
    device = "cpu" if (not torch.cuda.is_available() or use_cpu_offload) else "cuda"
    return torch.Generator(device=device).manual_seed(seed)


def build_unique_output_path(
    output_dir: Path = PRIVATE_OUTPUTS_DIR,
    prefix: str = "image",
    extension: str = ".png",
) -> Path:
    ensure_private_storage(output_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    unique_id = uuid4().hex[:8]
    ext = extension if extension.startswith(".") else f".{extension}"
    return output_dir / f"{prefix}_{timestamp}_{unique_id}{ext}"


def save_media_metadata(
    media_path: Path,
    media_type: str,
    seed: int | None,
    width: int,
    height: int,
    num_inference_steps: int,
    guidance_scale: float,
    num_frames: int | None = None,
    fps: int | None = None,
    source_image: str | None = None,
    animation_request: str | None = None,
) -> Path:
    metadata_path = media_path.with_suffix(".json")
    payload = {
        "file_name": media_path.name,
        "media_type": media_type,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "width": width,
        "height": height,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
    }
    if num_frames is not None:
        payload["num_frames"] = num_frames
    if fps is not None:
        payload["fps"] = fps
    if source_image is not None:
        payload["source_image"] = source_image
    if animation_request is not None:
        payload["animation_request"] = animation_request

    metadata_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return metadata_path


def save_image_metadata(
    image_path: Path,
    seed: int | None,
    width: int,
    height: int,
    num_inference_steps: int,
    guidance_scale: float,
) -> Path:
    return save_media_metadata(
        media_path=image_path,
        media_type="image",
        seed=seed,
        width=width,
        height=height,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
    )


def load_image_metadata(media_path: Path) -> dict | None:
    metadata_path = media_path.with_suffix(".json")
    if not metadata_path.is_file():
        return None
    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def list_recent_outputs(
    output_dir: Path = PRIVATE_OUTPUTS_DIR,
    limit: int | None = 6,
    seed_filter: int | None = None,
    extension: str = ".png",
) -> list[Path]:
    if not output_dir.is_dir():
        return []
    ext = extension if extension.startswith(".") else f".{extension}"
    files = [p for p in output_dir.glob(f"*{ext}") if p.is_file()]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    if seed_filter is not None:
        filtered: list[Path] = []
        for file_path in files:
            meta = load_image_metadata(file_path)
            if meta and meta.get("seed") == seed_filter:
                filtered.append(file_path)
        files = filtered

    if limit is None:
        return files
    return files[:limit]


def delete_output_file(file_path: Path, output_dir: Path = PRIVATE_OUTPUTS_DIR) -> None:
    resolved_root = output_dir.resolve()
    resolved_target = file_path.resolve()
    if resolved_root not in resolved_target.parents:
        raise ValueError("נתיב מחיקה מחוץ לתיקיית הפלט הפרטית המותרת.")
    if resolved_target.is_file():
        resolved_target.unlink()
    sidecar_json = resolved_target.with_suffix(".json")
    if sidecar_json.is_file() and resolved_root in sidecar_json.resolve().parents:
        sidecar_json.unlink()


def animate_image_to_mp4(
    source_image_path: Path | None,
    client_animation_request: str,
    seed: int | None,
    num_frames: int,
    fps: int,
    num_inference_steps: int,
    guidance_scale: float,
    use_cpu_offload: bool = True,
    output_dir: Path = PRIVATE_OUTPUTS_DIR,
    uploaded_pil_image: Image.Image | None = None,
    audio_file_path: Path | None = None,
) -> tuple[Path, Path, str, dict]:
    resolved_root = output_dir.resolve()
    source_label = "uploaded_image.png"
    pil_image: Image.Image | None = None

    if uploaded_pil_image is not None:
        try:
            pil_image = uploaded_pil_image.convert("RGB")
        except Exception:
            pil_image = None
    elif source_image_path is not None:
        resolved_source = source_image_path.resolve()
        if resolved_root in resolved_source.parents and resolved_source.is_file():
            source_label = resolved_source.name
            try:
                with Image.open(resolved_source) as raw_img:
                    pil_image = raw_img.convert("RGB")
            except Exception:
                pil_image = None

    raw_request = (client_animation_request or "").strip()
    effective_motion_input = (
        raw_request if raw_request else "slow gentle camera movement, subtle motion"
    )
    effective_seed = secrets.randbelow(2**31 - 1) + 1 if seed is None else seed
    effective_motion = normalize_prompt_for_model(effective_motion_input)

    pil_image = _ensure_base_image_for_video(
        pipe=None,
        prompt=effective_motion,
        seed=effective_seed,
        width=pil_image.width if pil_image is not None else 512,
        height=pil_image.height if pil_image is not None else 512,
        steps=max(num_inference_steps, 20),
        guidance=guidance_scale,
        use_cpu_offload=use_cpu_offload,
        source_pil_image=pil_image,
    )

    mp4_path = build_unique_output_path(output_dir, prefix="anim", extension=".mp4")
    duration_sec = num_frames / max(1, fps)

    _, i2v_healthy = _check_model_dir_status(I2V_MODEL_DIR)
    if i2v_healthy:
        i2v_pipe = load_image_to_video_pipeline(use_cpu_offload=use_cpu_offload)
        if not isinstance(i2v_pipe, ImageVariationVideoPipeline):
            try:
                generator = build_generator(effective_seed, use_cpu_offload=use_cpu_offload)
                with torch.inference_mode():
                    vid_output = _call_pipe_compatible(
                        i2v_pipe,
                        {
                            "image": pil_image,
                            "prompt": effective_motion,
                            "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
                            "num_frames": num_frames,
                            "num_inference_steps": num_inference_steps,
                            "guidance_scale": guidance_scale,
                            "width": pil_image.width,
                            "height": pil_image.height,
                            "generator": generator,
                        },
                    )
                frames = vid_output.frames[0] if hasattr(vid_output, "frames") else vid_output[0]
                media_type = "image_to_video"
                status_msg = f"האנימציה נשמרה כ־{mp4_path.name} ({len(frames)} פריימים, ~{duration_sec:.1f} שניות)"
            except Exception:
                frames = build_image_variation_frames(
                    base_image=pil_image,
                    num_frames=num_frames,
                    width=pil_image.width,
                    height=pil_image.height,
                    seed=effective_seed,
                    motion_hint=f"{effective_motion_input} {effective_motion}",
                )
                media_type = "image_to_video_variations"
                status_msg = (
                    f"נוצר קליפ MP4 מווריאציות ({len(frames)} פריימים, ~{duration_sec:.1f} שניות) ונשמר כ־{mp4_path.name}"
                )
        else:
            frames = build_image_variation_frames(
                base_image=pil_image,
                num_frames=num_frames,
                width=pil_image.width,
                height=pil_image.height,
                seed=effective_seed,
                motion_hint=f"{effective_motion_input} {effective_motion}",
            )
            media_type = "image_to_video_variations"
            status_msg = (
                f"נוצר קליפ MP4 מווריאציות ({len(frames)} פריימים, ~{duration_sec:.1f} שניות) ונשמר כ־{mp4_path.name}"
            )
    else:
        frames = build_image_variation_frames(
            base_image=pil_image,
            num_frames=num_frames,
            width=pil_image.width,
            height=pil_image.height,
            seed=effective_seed,
            motion_hint=f"{effective_motion_input} {effective_motion}",
        )
        media_type = "image_to_video_variations"
        status_msg = (
            f"נוצר קליפ MP4 מווריאציות ({len(frames)} פריימים, ~{duration_sec:.1f} שניות) ונשמר כ־{mp4_path.name}"
        )

    render_mp4_from_frames(frames, mp4_path, fps=fps, audio_file_path=audio_file_path)
    report = verify_video_output(mp4_path, frames, fps=fps)
    if not report["passed"]:
        raise RuntimeError(f"האנימציה נכשלה בבדיקת התקינות (מסך שחור/ריק): {report}")

    metadata_path = save_media_metadata(
        media_path=mp4_path,
        media_type=media_type,
        seed=effective_seed,
        width=pil_image.width,
        height=pil_image.height,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        num_frames=len(frames),
        fps=fps,
        source_image=source_label,
        animation_request=raw_request if raw_request else "ברירת מחדל (ללא הנחיית טקסט)",
    )
    return mp4_path, metadata_path, status_msg, report


def run_streamlit_app() -> None:
    st.set_page_config(page_title="Local Image & Video Studio", page_icon="🎬", layout="wide")

    st.markdown(
        """
        <style>
        .stApp, .main .block-container, [data-testid="stSidebar"] {
            direction: rtl;
            text-align: right;
        }
        .stTextArea textarea, .stTextInput input, .stNumberInput input, div[data-baseweb="select"] {
            direction: rtl;
            text-align: right;
        }
        .stButton > button {
            border-radius: 8px;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Local Image & Video Studio")
    st.caption("סטודיו מקומי ליצירת תמונות, עריכת AI שומרת קומפוזיציה, שחזור, הגדלה ואנימציית MP4")

    for key, default in {
        "seed_value": 0,
        "width_value": 768,
        "height_value": 768,
        "steps_value": 28,
        "guidance_value": 7.0,
        "negative_prompt_value": DEFAULT_NEGATIVE_PROMPT,
        "video_frames_value": 3000,
        "video_fps_value": 10,
        "video_steps_value": 20,
        "video_guidance_value": 6.0,
        "target_duration_sec_value": 300,
        "animation_prompt_value": "slow gentle camera movement, subtle hair and fabric motion",
        "selected_source_image": "",
        "uploaded_preview_img": None,
        "preview_upscaled_img": None,
        "preview_restored_img": None,
        "preview_edited_img": None,
        "preview_smart_ai_img": None,
        "preview_pose_guided_img": None,
        "preview_pose_map_img": None,
        "last_generated_image_path": "",
        "last_generated_seed": 0,
    }.items():
        if key not in st.session_state:
            st.session_state[key] = default

    ensure_private_storage(PRIVATE_OUTPUTS_DIR)
    env_status = get_environment_status(
        MODEL_DIR, VIDEO_MODEL_DIR, I2V_MODEL_DIR, PRIVATE_OUTPUTS_DIR
    )

    with st.sidebar:
        st.header("מצב מערכת")
        st.caption(
            f"מודל תמונה ({MODEL_DIR}): {env_status['model_status']} | "
            f"וידאו: {env_status['video_model_status']} | "
            f"אנימציה מתמונה: {env_status['i2v_model_status']}"
        )
        st.caption(f"חומרה / CUDA: {env_status['cuda_status']}")
        st.caption(f"תיקיית שמירה פרטית: {PRIVATE_OUTPUTS_DIR.name}/")
        m_col1, m_col2 = st.columns(2)
        m_col1.metric("תמונות PNG", env_status["output_count"])
        m_col2.metric("סרטוני MP4", env_status["video_count"])

        st.divider()
        st.header("הגדרות יצירה ואנימציה")
        width = st.slider("רוחב (width)", min_value=512, max_value=1280, step=64, key="width_value")
        height = st.slider("גובה (height)", min_value=512, max_value=1280, step=64, key="height_value")
        num_inference_steps = st.slider(
            "צעדי הסקה לתמונה", min_value=10, max_value=60, step=1, key="steps_value"
        )
        guidance_scale = st.slider(
            "עוצמת הנחיה לתמונה", min_value=1.0, max_value=15.0, step=0.5, key="guidance_value"
        )

        fps = st.slider("קצב פריימים (FPS)", min_value=4, max_value=30, step=1, key="video_fps_value")
        num_frames = st.slider(
            "מספר פריימים לווידאו/אנימציה", min_value=8, max_value=3600, step=8, key="video_frames_value"
        )
        st.caption(
            f"משך משוער לסרטון: {num_frames / max(1, fps):.1f} שניות "
            f"({(num_frames / max(1, fps)) / 60:.2f} דקות)"
        )

        dur_col, apply_dur_col = st.columns([2, 1])
        with dur_col:
            target_sec = st.number_input(
                "משך יעד בשניות (300 = 5 דקות)",
                min_value=1,
                max_value=600,
                step=10,
                key="target_duration_sec_value",
            )
        with apply_dur_col:
            st.write("")
            if st.button("חשב פריימים", key="calc_frames_btn"):
                computed = min(3600, max(8, int(target_sec) * int(fps)))
                st.session_state["video_frames_value"] = computed
                st.rerun()

        video_steps = st.slider(
            "צעדי הסקה לווידאו/אנימציה", min_value=10, max_value=50, step=1, key="video_steps_value"
        )
        video_guidance = st.slider(
            "עוצמת הנחיה לווידאו/אנימציה", min_value=1.0, max_value=12.0, step=0.5, key="video_guidance_value"
        )

        seed_col, btn_col = st.columns([2, 1])
        with seed_col:
            seed_value = st.number_input(
                "Seed (0 = אקראי בכל הרצה)", min_value=0, max_value=2**31 - 1, step=1, key="seed_value"
            )
        with btn_col:
            st.write("")
            if st.button("הגרל", key="random_seed_btn"):
                st.session_state["seed_value"] = secrets.randbelow(2**31 - 1) + 1
                st.rerun()

        use_cpu_offload = st.checkbox(
            "הפעל Sequential CPU offload לחיסכון ב-VRAM (6GB GPU)",
            value=True,
        )

    st.subheader("יצירת תמונה או וידאו MP4 מתיאור טקסט")
    description = st.text_area(
        "תארו סצנה (עברית או אנגלית)",
        placeholder="למשל: צילום צבעוני באור טבעי בסלון, פרטים חדים וקומפוזיציה מאוזנת",
    )

    col_img_btn, col_vid_btn, col_color_btn, col_5m_btn = st.columns([1, 1, 1, 1])
    with col_img_btn:
        generate_img_clicked = st.button("צור תמונה", type="primary", use_container_width=True)
    with col_vid_btn:
        generate_vid_clicked = st.button("צור וידאו MP4 ישיר", use_container_width=True)
    with col_color_btn:
        generate_color_vid_clicked = st.button("צור וידאו צבעוני מטקסט", use_container_width=True)
    with col_5m_btn:
        generate_5m_clicked = st.button("בדוק והפק סרטון 5 דקות (300s)", use_container_width=True)

    if generate_img_clicked:
        if not description.strip():
            st.warning("יש להזין תיאור.")
        elif not env_status["model_healthy"]:
            st.error(
                f"מודל התמונה המקומי אינו תקין ({env_status['model_status']}). "
                f"ודא שקיימים קובצי משקולות תקינים בתיקייה: {MODEL_DIR}"
            )
        else:
            status_box = st.empty()
            try:
                effective_prompt = normalize_prompt_for_model(description)
                active_seed = (
                    secrets.randbelow(2**31 - 1) + 1
                    if int(seed_value) == 0
                    else int(seed_value)
                )
                status_box.info("שלב 1/2: טוען או מאמת מודל תמונה מקומי...")
                pipe = load_pipeline(use_cpu_offload=use_cpu_offload)

                status_box.info("שלב 2/2: מייצר תמונה ומבצע בדיקת תקינות...")
                result = _generate_clean_base_image(
                    pipe=pipe,
                    prompt=effective_prompt,
                    seed=active_seed,
                    width=width,
                    height=height,
                    steps=num_inference_steps,
                    guidance=guidance_scale,
                    use_cpu_offload=use_cpu_offload,
                )

                output_path = build_unique_output_path(PRIVATE_OUTPUTS_DIR, prefix="image", extension=".png")
                result.save(output_path, format="PNG")
                save_image_metadata(
                    image_path=output_path,
                    seed=active_seed,
                    width=result.width,
                    height=result.height,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                )
                st.session_state["selected_source_image"] = output_path.name
                st.session_state["last_generated_image_path"] = str(output_path)
                st.session_state["last_generated_seed"] = active_seed
                status_box.empty()
                st.image(str(output_path), caption=f"נשמר ב־{output_path.name} (Seed: {active_seed})")
                st.success(f"התמונה נשמרה ב־{output_path.name} (Seed: {active_seed}).")
            except Exception as error:
                status_box.empty()
                _release_memory_before_load()
                st.error(f"יצירת התמונה נכשלה: {error!r}")

    elif st.session_state.get("last_generated_image_path"):
        last_img_p = Path(st.session_state["last_generated_image_path"])
        if last_img_p.is_file():
            st.image(
                str(last_img_p),
                caption=f"תמונה אחרונה שנוצרה: {last_img_p.name} (Seed: {st.session_state.get('last_generated_seed', 0)})",
            )

    if generate_vid_clicked:
        try:
            active_seed = (
                secrets.randbelow(2**31 - 1) + 1
                if int(seed_value) == 0
                else int(seed_value)
            )
            with st.spinner("מייצר סרטון MP4 ומאמת תקינות פריימים..."):
                mp4_path, status_msg, qa_report, used_prompt = generate_color_video_from_text(
                    client_text=description,
                    seed=active_seed,
                    width=width,
                    height=height,
                    steps=video_steps,
                    guidance=video_guidance,
                    num_frames=num_frames,
                    fps=fps,
                    use_cpu_offload=use_cpu_offload,
                )
            st.video(str(mp4_path))
            st.caption(f"פרומפט פעיל: {used_prompt}")
            st.success(
                f"{status_msg} | בדיקת תקינות: תקין ({qa_report['duration_sec']}s, "
                f"בהירות {qa_report['avg_brightness']}, פירוט {qa_report['avg_detail_std']}, {qa_report['size_kb']} KB)"
            )
        except Exception as error:
            st.error(f"יצירת הווידאו נכשלה: {error!r}")

    if generate_color_vid_clicked:
        try:
            active_seed = (
                secrets.randbelow(2**31 - 1) + 1
                if int(seed_value) == 0
                else int(seed_value)
            )
            with st.spinner("מייצר סרטון צבעוני ישירות מהטקסט..."):
                mp4_path, status_msg, qa_report, used_prompt = generate_color_video_from_text(
                    client_text=description,
                    seed=active_seed,
                    width=width,
                    height=height,
                    steps=max(video_steps, 20),
                    guidance=video_guidance,
                    num_frames=num_frames,
                    fps=fps,
                    use_cpu_offload=use_cpu_offload,
                )
            st.video(str(mp4_path))
            st.caption(f"פרומפט פעיל: {used_prompt}")
            st.success(
                f"{status_msg} | סרטון צבעוני תקין ({qa_report['duration_sec']}s, "
                f"בהירות {qa_report['avg_brightness']}, פירוט {qa_report['avg_detail_std']}, {qa_report['size_kb']} KB)"
            )
        except Exception as error:
            st.error(f"יצירת הסרטון הצבעוני מטקסט נכשלה: {error!r}")

    if generate_5m_clicked:
        try:
            active_seed = (
                secrets.randbelow(2**31 - 1) + 1
                if int(seed_value) == 0
                else int(seed_value)
            )
            with st.spinner("מריץ בדיקה והפקת סרטון באורך 5 דקות (300 שניות)..."):
                chk = run_5min_video_self_check(
                    prompt=description,
                    seed=active_seed,
                    width=width,
                    height=height,
                    steps=max(video_steps, num_inference_steps),
                    guidance=video_guidance,
                    fps=fps,
                    use_cpu_offload=use_cpu_offload,
                    source_pil_image=None,
                )
            qa = chk["qa_report"]
            st.video(chk["mp4_path"])
            st.success(
                f"בדיקת 5 דקות הצליחה | {chk['status_msg']} | "
                f"משך בפועל: {qa['duration_sec']}s ({qa['frame_count']} פריימים ב-{qa['fps']} FPS) | "
                f"בהירות: {qa['avg_brightness']}, פירוט: {qa['avg_detail_std']}, גודל: {qa['size_kb']} KB"
            )
        except Exception as error:
            st.error(f"בדיקת והפקת סרטון 5 דקות נכשלה: {error!r}")

    st.divider()
    st.subheader("העלאת תמונה, הגדלה, שחזור ישנה, עריכה חכמה ב-AI והנפשה ל-MP4")

    up_col_file, up_col_btn = st.columns([3, 1])
    with up_col_file:
        uploaded_file = st.file_uploader(
            "בחר תמונה מהמחשב (PNG / JPG / WEBP)",
            type=["png", "jpg", "jpeg", "webp"],
            key="uploaded_source_file",
        )
    with up_col_btn:
        st.write("")
        upload_img_clicked = st.button("העלה תמונה", type="primary", use_container_width=True, key="upload_image_action_btn")

    if upload_img_clicked:
        try:
            loaded_rgb, saved_up_path = upload_source_image_file(uploaded_file, PRIVATE_OUTPUTS_DIR)
            st.session_state["uploaded_preview_img"] = loaded_rgb
            st.session_state["selected_source_image"] = saved_up_path.name
            st.success(f"התמונה הועלתה ונשמרה כמקור פעיל: {saved_up_path.name}")
            st.rerun()
        except Exception as upload_err:
            st.error(f"העלאת התמונה נכשלה: {upload_err!r}")

    all_stored_images = list_recent_outputs(PRIVATE_OUTPUTS_DIR, limit=50, extension=".png")
    image_names = [p.name for p in all_stored_images]

    active_pil_image: Image.Image | None = None
    selected_disk_path: Path | None = None

    if uploaded_file is not None:
        try:
            with Image.open(uploaded_file) as up_img:
                active_pil_image = up_img.convert("RGB")
            st.image(active_pil_image, caption=f"תמונה שנבחרה להעלאה: {uploaded_file.name}")
        except Exception as upload_err:
            st.error(f"קריאת התמונה שהועלתה נכשלה: {upload_err!r}")
    elif st.session_state.get("uploaded_preview_img") is not None:
        active_pil_image = st.session_state["uploaded_preview_img"]
        st.image(active_pil_image, caption="תמונה פעילה שהועלתה")

    if image_names:
        default_idx = 0
        if st.session_state.get("selected_source_image") in image_names:
            default_idx = image_names.index(st.session_state["selected_source_image"])
        chosen_img_name = st.selectbox(
            "או בחר תמונה שמורה מהתיקייה הפרטית",
            options=image_names,
            index=default_idx,
            key="chosen_anim_image_select",
        )
        selected_disk_path = PRIVATE_OUTPUTS_DIR / chosen_img_name
        if active_pil_image is None and selected_disk_path.is_file():
            with Image.open(selected_disk_path) as disk_img:
                active_pil_image = disk_img.convert("RGB")
    else:
        st.info("אין תמונות שמורות בתיקייה הפרטית — העלה תמונה למעלה או צור וידאו/תמונה מטקסט.")

    active_seed_global = (
        secrets.randbelow(2**31 - 1) + 1
        if int(seed_value) == 0
        else int(seed_value)
    )

    tool_tab_anim, tool_tab_upscale, tool_tab_restore, tool_tab_edit, tool_tab_smart_ai, tool_tab_pose = st.tabs(
        [
            "הנפשה ל-MP4",
            "הגדלת תמונה",
            "שחזור תמונה ישנה",
            "עריכת תמונה",
            "עריכת AI שומרת קומפוזיציה",
            "שמירת תנוחה (Pose-Guided AI)",
        ]
    )

    with tool_tab_anim:
        client_motion_text = st.text_area(
            "מה תרצה שיקרה באנימציה? (אופציונלי — ניתן להשאיר ריק להפקת קליפ אוטומטית)",
            key="animation_prompt_value",
            height=80,
        )
        if st.button("הפוך תמונה לסרטון MP4", type="primary", key="animate_selected_btn"):
            try:
                with st.spinner("מנפיש את התמונה לסרטון MP4 ומאמת תקינות..."):
                    mp4_out, meta_out, anim_status_msg, qa_report = animate_image_to_mp4(
                        source_image_path=selected_disk_path if uploaded_file is None else None,
                        client_animation_request=client_motion_text,
                        seed=active_seed_global,
                        num_frames=num_frames,
                        fps=fps,
                        num_inference_steps=video_steps,
                        guidance_scale=video_guidance,
                        use_cpu_offload=use_cpu_offload,
                        output_dir=PRIVATE_OUTPUTS_DIR,
                        uploaded_pil_image=active_pil_image,
                    )
                st.video(str(mp4_out))
                st.success(
                    f"{anim_status_msg} | בדיקת תקינות: תקין ({qa_report['duration_sec']}s, "
                    f"בהירות {qa_report['avg_brightness']}, פירוט {qa_report['avg_detail_std']}) | מטא-דאטה: {meta_out.name}"
                )
            except Exception as error:
                st.error(f"הנפשת התמונה נכשלה: {error!r}")

    with tool_tab_upscale:
        upscale_factor = st.select_slider(
            "פקטור הגדלה", options=[1.5, 2.0, 3.0, 4.0], value=2.0, key="upscale_factor_slider"
        )
        u_col1, u_col2 = st.columns(2)
        with u_col1:
            if st.button("תצוגה מקדימה להגדלה", key="preview_upscale_btn"):
                if active_pil_image is None:
                    st.error("יש להעלות או לבחור תמונה תחילה.")
                else:
                    st.session_state["preview_upscaled_img"] = upscale_image_pil(
                        active_pil_image, scale_factor=upscale_factor
                    )
        with u_col2:
            if st.button("שמור תמונה מוגדלת לתיקייה הפרטית", type="primary", key="upscale_btn"):
                if active_pil_image is None:
                    st.error("יש להעלות או לבחור תמונה תחילה.")
                else:
                    try:
                        upscaled_img = st.session_state.get("preview_upscaled_img")
                        if upscaled_img is None:
                            upscaled_img = upscale_image_pil(active_pil_image, scale_factor=upscale_factor)
                        out_path = build_unique_output_path(
                            PRIVATE_OUTPUTS_DIR, prefix="upscaled", extension=".png"
                        )
                        upscaled_img.save(out_path, format="PNG")
                        save_image_metadata(
                            out_path,
                            seed=active_seed_global,
                            width=upscaled_img.width,
                            height=upscaled_img.height,
                            num_inference_steps=1,
                            guidance_scale=1.0,
                        )
                        st.session_state["selected_source_image"] = out_path.name
                        st.session_state["preview_upscaled_img"] = None
                        st.success(
                            f"התמונה הוגדלה ל־{upscaled_img.width}x{upscaled_img.height} ונשמרה כ־{out_path.name}"
                        )
                        st.rerun()
                    except Exception as error:
                        st.error(f"הגדלת התמונה נכשלה: {error!r}")

        if st.session_state.get("preview_upscaled_img") is not None:
            prev_u = st.session_state["preview_upscaled_img"]
            st.image(
                prev_u,
                caption=f"תצוגה מקדימה לפני שמירה ({prev_u.width}x{prev_u.height})",
            )

    with tool_tab_restore:
        st.caption("שחזור תמונה ישנה: שיפור ניגודיות, הפחתת רעש וחדות תוך שמירה על יחס המקור.")
        r_col1, r_col2, r_col3 = st.columns(3)
        with r_col1:
            if st.button("תצוגה מקדימה לשחזור", key="preview_restore_btn"):
                if active_pil_image is None:
                    st.error("יש להעלות או לבחור תמונה תחילה.")
                else:
                    st.session_state["preview_restored_img"] = restore_old_image_pil(active_pil_image)
        with r_col2:
            if st.button("שיפור אוטומטי חכם (AI Metrics)", key="smart_auto_restore_btn"):
                if active_pil_image is None:
                    st.error("יש להעלות או לבחור תמונה תחילה.")
                else:
                    enhanced_img, m_info = smart_ai_enhance_pil(active_pil_image)
                    st.session_state["preview_restored_img"] = enhanced_img
                    st.info(
                        f"זוהו מדדים: בהירות {m_info['brightness']}, ניגודיות {m_info['contrast']}, "
                        f"פירוט קצוות {m_info['edge_detail']}"
                    )
        with r_col3:
            if st.button("שמור תמונה משוחזרת לתיקייה הפרטית", type="primary", key="restore_btn"):
                if active_pil_image is None:
                    st.error("יש להעלות או לבחור תמונה תחילה.")
                else:
                    try:
                        restored_img = st.session_state.get("preview_restored_img")
                        if restored_img is None:
                            restored_img = restore_old_image_pil(active_pil_image)
                        out_path = build_unique_output_path(
                            PRIVATE_OUTPUTS_DIR, prefix="restored", extension=".png"
                        )
                        restored_img.save(out_path, format="PNG")
                        save_image_metadata(
                            out_path,
                            seed=active_seed_global,
                            width=restored_img.width,
                            height=restored_img.height,
                            num_inference_steps=1,
                            guidance_scale=1.0,
                        )
                        st.session_state["selected_source_image"] = out_path.name
                        st.session_state["preview_restored_img"] = None
                        st.success(f"התמונה שוחזרה ונשמרה כ־{out_path.name}")
                        st.rerun()
                    except Exception as error:
                        st.error(f"שחזור התמונה נכשל: {error!r}")

        if st.session_state.get("preview_restored_img") is not None:
            prev_r = st.session_state["preview_restored_img"]
            st.image(
                prev_r,
                caption=f"תצוגה מקדימה לפני שמירה ({prev_r.width}x{prev_r.height})",
            )

    with tool_tab_edit:
        e_c1, e_c2 = st.columns(2)
        with e_c1:
            ed_brightness = st.slider("בהירות", 0.4, 1.8, 1.0, 0.05, key="ed_bright")
            ed_contrast = st.slider("ניגודיות", 0.4, 1.8, 1.0, 0.05, key="ed_contrast")
            ed_color = st.slider("רווית צבע", 0.0, 2.0, 1.0, 0.05, key="ed_color")
        with e_c2:
            ed_sharpness = st.slider("חדות", 0.0, 2.5, 1.0, 0.1, key="ed_sharp")
            ed_rotate = st.selectbox("סיבוב (מעלות)", [0, 90, 180, 270], key="ed_rot")
            ed_flip = st.checkbox("היפוך אופקי (Mirror)", value=False, key="ed_flip_chk")

        ed_col1, ed_col2 = st.columns(2)
        with ed_col1:
            if st.button("תצוגה מקדימה לעריכה", key="preview_edit_btn"):
                if active_pil_image is None:
                    st.error("יש להעלות או לבחור תמונה תחילה.")
                else:
                    st.session_state["preview_edited_img"] = edit_image_pil(
                        active_pil_image,
                        brightness=ed_brightness,
                        contrast=ed_contrast,
                        color=ed_color,
                        sharpness=ed_sharpness,
                        flip_horizontal=ed_flip,
                        rotate_deg=int(ed_rotate),
                    )
        with ed_col2:
            if st.button("שמור תמונה ערוכה לתיקייה הפרטית", type="primary", key="edit_save_btn"):
                if active_pil_image is None:
                    st.error("יש להעלות או לבחור תמונה תחילה.")
                else:
                    try:
                        edited_img = st.session_state.get("preview_edited_img")
                        if edited_img is None:
                            edited_img = edit_image_pil(
                                active_pil_image,
                                brightness=ed_brightness,
                                contrast=ed_contrast,
                                color=ed_color,
                                sharpness=ed_sharpness,
                                flip_horizontal=ed_flip,
                                rotate_deg=int(ed_rotate),
                            )
                        out_path = build_unique_output_path(
                            PRIVATE_OUTPUTS_DIR, prefix="edited", extension=".png"
                        )
                        edited_img.save(out_path, format="PNG")
                        save_image_metadata(
                            out_path,
                            seed=active_seed_global,
                            width=edited_img.width,
                            height=edited_img.height,
                            num_inference_steps=1,
                            guidance_scale=1.0,
                        )
                        st.session_state["selected_source_image"] = out_path.name
                        st.session_state["preview_edited_img"] = None
                        st.success(f"התמונה הערוכה נשמרה כ־{out_path.name}")
                        st.rerun()
                    except Exception as error:
                        st.error(f"עריכת התמונה נכשלה: {error!r}")

        if st.session_state.get("preview_edited_img") is not None:
            prev_e = st.session_state["preview_edited_img"]
            st.image(
                prev_e,
                caption=f"תצוגה מקדימה לפני שמירה ({prev_e.width}x{prev_e.height})",
            )

    with tool_tab_smart_ai:
        st.caption("עריכת Img2Img מבוססת בינה מלאכותית השומרת על הקומפוזיציה, יחס הממדים והפרטים של התמונה המקורית.")
        ai_extra_prompt = st.text_input(
            "הנחיית שיפור / סגנון לעריכת ה-AI (עברית או אנגלית)",
            placeholder="למשל: תאורה רכה וטבעית, פרטים חדים, צבעים מאוזנים",
            key="smart_ai_prompt_input",
        )
        ai_strength = st.slider(
            "עוצמת עריכת AI (strength — ערך מתון שומר על הקומפוזיציה המקורית)",
            0.20,
            0.50,
            0.38,
            0.02,
            key="smart_ai_strength_slider",
        )
        n_col1, n_col2 = st.columns(2)
        with n_col1:
            if st.button("תצוגה מקדימה לעריכת AI", key="preview_smart_ai_btn"):
                if active_pil_image is None:
                    st.error("יש להעלות או לבחור תמונה תחילה.")
                else:
                    try:
                        with st.spinner("מבצע עריכת Img2Img חכמה..."):
                            st.session_state["preview_smart_ai_img"] = smart_img2img_edit(
                                source_img=active_pil_image,
                                custom_prompt=ai_extra_prompt,
                                seed=active_seed_global,
                                steps=num_inference_steps,
                                guidance=guidance_scale,
                                strength=ai_strength,
                                use_cpu_offload=use_cpu_offload,
                            )
                    except Exception as error:
                        st.error(f"יצירת התצוגה המקדימה נכשלה: {error!r}")
        with n_col2:
            if st.button("שמור תוצאת עריכת AI לתיקייה הפרטית", type="primary", key="smart_ai_save_btn"):
                if active_pil_image is None:
                    st.error("יש להעלות או לבחור תמונה תחילה.")
                else:
                    try:
                        ai_img = st.session_state.get("preview_smart_ai_img")
                        if ai_img is None:
                            with st.spinner("מבצע עריכת Img2Img חכמה ושומר..."):
                                ai_img = smart_img2img_edit(
                                    source_img=active_pil_image,
                                    custom_prompt=ai_extra_prompt,
                                    seed=active_seed_global,
                                    steps=num_inference_steps,
                                    guidance=guidance_scale,
                                    strength=ai_strength,
                                    use_cpu_offload=use_cpu_offload,
                                )
                        out_path = build_unique_output_path(
                            PRIVATE_OUTPUTS_DIR, prefix="ai_edit", extension=".png"
                        )
                        ai_img.save(out_path, format="PNG")
                        save_image_metadata(
                            out_path,
                            seed=active_seed_global,
                            width=ai_img.width,
                            height=ai_img.height,
                            num_inference_steps=num_inference_steps,
                            guidance_scale=guidance_scale,
                        )
                        st.session_state["selected_source_image"] = out_path.name
                        st.session_state["preview_smart_ai_img"] = None
                        st.success(f"התוצאה נשמרה כ־{out_path.name}")
                        st.rerun()
                    except Exception as error:
                        st.error(f"עריכת ה-AI נכשלה: {error!r}")

        if st.session_state.get("preview_smart_ai_img") is not None:
            prev_n = st.session_state["preview_smart_ai_img"]
            st.image(
                prev_n,
                caption=f"תצוגה מקדימה לפני שמירה ({prev_n.width}x{prev_n.height})",
            )

    with tool_tab_pose:
        st.caption("Pose Preservation / Pose-Guided Image Editing — עריכת Img2Img השומרת על התנוחה המקורית, מבנה הפנים והקומפוזיציה.")
        pose_prompt = st.text_input(
            "הנחיית עריכה / תאורה / סצנה (עברית או אנגלית)",
            placeholder="למשל: אור טבעי רך, חדות גבוהה, סלון מואר",
            key="pose_guided_prompt_input",
        )
        p_col1, p_col2 = st.columns(2)
        with p_col1:
            pose_strength = st.slider(
                "עוצמת עריכה (strength)",
                0.14,
                0.32,
                0.22,
                0.02,
                key="pose_guided_strength_slider",
            )
        with p_col2:
            pose_weight_val = st.slider(
                "משקל שמירת תנוחה (pose_weight)",
                0.05,
                0.60,
                0.25,
                0.05,
                key="pose_guided_weight_slider",
            )

        pg_col1, pg_col2, pg_col3 = st.columns(3)
        with pg_col1:
            if st.button("הצג מפת קווי תנוחה", key="preview_pose_map_btn"):
                if active_pil_image is None:
                    st.error("יש להעלות או לבחור תמונה תחילה.")
                else:
                    st.session_state["preview_pose_map_img"] = _extract_pose_structure_map(
                        active_pil_image.convert("RGB")
                    )
        with pg_col2:
            if st.button("תצוגה מקדימה לעריכת תנוחה", key="preview_pose_guided_btn"):
                if active_pil_image is None:
                    st.error("יש להעלות או לבחור תמונה תחילה.")
                else:
                    try:
                        with st.spinner("מבצע Pose-Guided Img2Img תוך שמירת תנוחה ופנים..."):
                            st.session_state["preview_pose_guided_img"] = pose_guided_img2img_edit(
                                source_img=active_pil_image,
                                custom_prompt=pose_prompt,
                                seed=active_seed_global,
                                steps=num_inference_steps,
                                guidance=guidance_scale,
                                strength=pose_strength,
                                use_cpu_offload=use_cpu_offload,
                                pose_weight=pose_weight_val,
                            )
                    except Exception as error:
                        st.error(f"תצוגה מקדימה לעריכת תנוחה נכשלה: {error!r}")
        with pg_col3:
            if st.button("שמור תוצאת Pose-Guided לתיקייה הפרטית", type="primary", key="save_pose_guided_btn"):
                if active_pil_image is None:
                    st.error("יש להעלות או לבחור תמונה תחילה.")
                else:
                    try:
                        pose_img = st.session_state.get("preview_pose_guided_img")
                        if pose_img is None:
                            with st.spinner("מבצע Pose-Guided Img2Img ושומר..."):
                                pose_img = pose_guided_img2img_edit(
                                    source_img=active_pil_image,
                                    custom_prompt=pose_prompt,
                                    seed=active_seed_global,
                                    steps=num_inference_steps,
                                    guidance=guidance_scale,
                                    strength=pose_strength,
                                    use_cpu_offload=use_cpu_offload,
                                    pose_weight=pose_weight_val,
                                )
                        out_path = build_unique_output_path(
                            PRIVATE_OUTPUTS_DIR, prefix="pose_guided", extension=".png"
                        )
                        pose_img.save(out_path, format="PNG")
                        save_image_metadata(
                            out_path,
                            seed=active_seed_global,
                            width=pose_img.width,
                            height=pose_img.height,
                            num_inference_steps=num_inference_steps,
                            guidance_scale=guidance_scale,
                        )
                        st.session_state["selected_source_image"] = out_path.name
                        st.session_state["preview_pose_guided_img"] = None
                        st.success(f"התוצאה נשמרה כ־{out_path.name}")
                        st.rerun()
                    except Exception as error:
                        st.error(f"שמירת תוצאת Pose-Guided נכשלה: {error!r}")

        if st.session_state.get("preview_pose_map_img") is not None:
            prev_map = st.session_state["preview_pose_map_img"]
            st.image(
                prev_map,
                caption=f"מפת קווי תנוחה ומבנה ({prev_map.width}x{prev_map.height})",
            )

        if st.session_state.get("preview_pose_guided_img") is not None:
            prev_p = st.session_state["preview_pose_guided_img"]
            st.image(
                prev_p,
                caption=f"תצוגה מקדימה Pose-Guided לפני שמירה ({prev_p.width}x{prev_p.height})",
            )

    st.divider()
    st.subheader(f"גלריית תמונות וסרטונים ({PRIVATE_OUTPUTS_DIR.name})")
    recent_count = st.slider("מספר פריטים אחרונים להצגה", min_value=1, max_value=12, value=6, step=1)
    seed_filter_input = st.number_input(
        "סנן לפי מספר Seed (0 = ללא סינון)", min_value=0, max_value=2**31 - 1, value=0, step=1
    )
    active_seed_filter = None if int(seed_filter_input) == 0 else int(seed_filter_input)

    tab_images, tab_videos = st.tabs(["תמונות (PNG)", "סרטונים (MP4)"])

    with tab_images:
        recent_images = list_recent_outputs(
            PRIVATE_OUTPUTS_DIR, limit=recent_count, seed_filter=active_seed_filter, extension=".png"
        )
        if not recent_images:
            st.info("אין תמונות תואמות.")
        else:
            cols = st.columns(3)
            for idx, img_path in enumerate(recent_images):
                with cols[idx % 3]:
                    st.image(str(img_path), caption=img_path.name)
                    if st.button("הנפש תמונה זו", key=f"prep_anim_{img_path.name}_{idx}"):
                        st.session_state["selected_source_image"] = img_path.name
                        st.rerun()
                    if st.button("מחק תמונה", key=f"del_img_{img_path.name}_{idx}"):
                        delete_output_file(img_path, PRIVATE_OUTPUTS_DIR)
                        st.rerun()

    with tab_videos:
        recent_videos = list_recent_outputs(
            PRIVATE_OUTPUTS_DIR, limit=recent_count, seed_filter=active_seed_filter, extension=".mp4"
        )
        if not recent_videos:
            st.info("אין סרטונים תואמים.")
        else:
            v_cols = st.columns(2)
            for idx, vid_path in enumerate(recent_videos):
                with v_cols[idx % 2]:
                    meta = load_image_metadata(vid_path)
                    st.video(str(vid_path))
                    st.caption(vid_path.name)
                    if meta and meta.get("animation_request"):
                        st.caption(f"בקשת אנימציה: {meta.get('animation_request')}")
                    if st.button("מחק סרטון", key=f"del_vid_{vid_path.name}_{idx}"):
                        delete_output_file(vid_path, PRIVATE_OUTPUTS_DIR)
                        st.rerun()


if __name__ == "__main__":
    run_streamlit_app()