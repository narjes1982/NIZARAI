# NIZARAI — Design Document

**Date:** 2026-12-07
**Status:** Approved — ready for implementation
**Path:** `E:\NIZARAI`

---

## 1. Intent & Why

Build a professional, native Windows desktop application (`E:\NIZARAI`) that wraps the existing `GENERATOR.py` inference engine as a first-class local AI studio. No mock code, no external path dependencies, no Streamlit — a real Tauri 2 + React + TypeScript frontend with a Rust backend that manages the Python subprocess via JSON-RPC, SQLite for persistence, and full Hebrew/RTL support.

---

## 2. Goals, Non-Goals, Anti-Goals

### Goals
- **Real desktop app** — installs/runs on Windows, no browser required
- **Direct GENERATOR.py integration** — the Python engine runs as a managed subprocess, receives JSON-RPC calls, returns results
- **Model discovery** — auto-scan model directories (`MODEL_DIR`, `VIDEO_MODEL_DIR`, `I2V_MODEL_DIR`) and populate UI dropdowns
- **Full feature parity** with the Streamlit UI: text→image, img2img, upscale, restore, smart AI edit (img2img), text→video, image→video, 5-min stress test, gallery with metadata
- **Hebrew/RTL first** — every screen, input, and label RTL by default
- **Private outputs folder** — `app_private_outputs/` with `.gitignore`, metadata sidecars (`.json`)
- **GPU-aware** — CUDA detection, VRAM offload toggle, bfloat16 when supported

### Non-Goals
- Cloud sync, multi-user, auth
- Model training / fine-tuning
- Web deployment

### Anti-Goals (what would make this a failure)
- Any mock/stub code in the shipped product
- Broken subprocess communication (timeouts, orphaned processes)
- Hardcoded paths that don't resolve on another machine
- UI that doesn't actually call the Python engine

---

## 3. Constraints

| Constraint | Detail |
|------------|--------|
| **Platform** | Windows 10/11 (primary), Linux/macOS later |
| **Python** | 3.10+ (existing `GENERATOR.py` deps: torch, diffusers, PIL, streamlit-only-for-config) |
| **Rust** | 1.78+ (Tauri 2 minimum) |
| **Node** | 20+ (Vite, React 18, TypeScript) |
| **GPU** | NVIDIA CUDA 12.x preferred; CPU fallback works |
| **Model dirs** | Configurable via env vars (`LOCAL_IMAGE_MODEL`, `LOCAL_VIDEO_MODEL`, `LOCAL_I2V_MODEL`) with defaults under project |

---

## 4. Approaches Considered

| Approach | Description | Trade-offs | Decision |
|----------|-------------|------------|----------|
| **A: Tauri 2 + Subprocess RPC (chosen)** | Rust side spawns `python -m src.python.inference_engine_b` as long-lived subprocess, JSON-RPC over stdin/stdout | ✅ Native, no WebView2 baggage, full filesystem access, direct process control | **Selected** |
| B: Tauri + Sidecar binary | Compile Python to standalone executable (PyOxidizer/Nuitka) | ❌ Complex, fragile, large binary, harder to update models | Rejected |
| C: Electron + Python child_process | Electron main process manages Python | ❌ Larger bundle, more memory, no Rust safety | Rejected |
| D: Keep Streamlit + Tauri WebView | Embed Streamlit in Tauri WebView | ❌ Not a real desktop app, WebView limitations, no native menus | Rejected |

**Why A wins:** The user explicitly approved "Approach A — Native Desktop with Subprocess RPC." It gives full control, native performance, and clean separation between UI and inference.

---

## 5. Architecture (Chosen Approach)

```
┌─────────────────────────────────────────────────────────────────┐
│                      NIZARAI (Tauri 2 App)                      │
├─────────────────────────────────────────────────────────────────┤
│  Frontend (React + TypeScript + Tailwind + Vite)               │
│  ├── Dashboard / System Status                                 │
│  ├── Text → Image                                              │
│  ├── Img2Img (Smart AI Edit)                                   │
│  ├── Upscale / Restore / Edit                                  │
│  ├── Text → Video / Image → Video                              │
│  ├── 5-min Stress Test                                         │
│  └── Gallery (Images + Videos + Metadata)                      │
├─────────────────────────────────────────────────────────────────┤
│  Backend (Rust / Tauri 2)                                      │
│  ├── Process Manager  ←→  JSON-RPC over stdin/stdout           │
│  ├── SQLite (assets, metadata, settings, generation history)   │
│  ├── File System (model scanning, output management)           │
│  ├── Settings (env vars, paths, GPU toggles)                   │
│  └── Native Menus / Tray / Notifications                       │
├─────────────────────────────────────────────────────────────────┤
│  Inference Engine (Python Subprocess)                          │
│  ├── src/python/inference_engine_b.py  (GENERATOR.py renamed)  │
│  ├── JSON-RPC server (stdio transport)                         │
│  ├── Model loading (SDXL, SD, Wan, CogVideo, fallbacks)        │
│  ├── Generation (txt2img, img2img, video, variations)          │
│  ├── Image processing (upscale, restore, edit, smart enhance)  │
│  └── Video rendering (ffmpeg concat, audio attach)             │
└─────────────────────────────────────────────────────────────────┘
```

### JSON-RPC Protocol (stdio)

```json
// Request
{"jsonrpc": "2.0", "id": 1, "method": "generate_image", "params": {"prompt": "...", "seed": 42, "width": 768, "height": 768, "steps": 28, "guidance": 7.0, "use_cpu_offload": true}}

// Response
{"jsonrpc": "2.0", "id": 1, "result": {"image_path": "...", "seed": 42, "metadata": {...}}}

// Error
{"jsonrpc": "2.0", "id": 1, "error": {"code": -32000, "message": "CUDA OOM", "data": {...}}}
```

**Methods:** `health_check`, `list_models`, `generate_image`, `img2img_edit`, `upscale`, `restore`, `smart_enhance`, `generate_video`, `animate_image`, `stress_test_5min`, `get_system_status`

---

## 6. Project Structure

```
E:\NIZARAI\
├── src/
│   ├── frontend/                    # React + TypeScript + Vite
│   │   ├── src/
│   │   │   ├── components/          # UI components (RTL-ready)
│   │   │   ├── pages/               # Page-level components
│   │   │   ├── hooks/               # React hooks (useInference, useGallery, etc.)
│   │   │   ├── services/            # Tauri invoke wrappers, RPC client
│   │   │   ├── stores/              # Zustand/Redux for state
│   │   │   ├── types/               # TypeScript interfaces matching RPC
│   │   │   ├── utils/               # Helpers (Hebrew, formatting, etc.)
│   │   │   ├── App.tsx
│   │   │   └── main.tsx
│   │   ├── index.html
│   │   ├── package.json
│   │   ├── tsconfig.json
│   │   ├── vite.config.ts
│   │   └── tailwind.config.js
│   │
│   ├── python/                      # Inference engine (subprocess)
│   │   ├── inference_engine_b.py    # GENERATOR.py → renamed, stripped of Streamlit
│   │   ├── rpc_server.py            # JSON-RPC stdio server
│   │   ├── model_loader.py          # Model discovery & loading
│   │   ├── generation.py            # Core generation functions
│   │   ├── image_processing.py      # Upscale, restore, edit, smart enhance
│   │   ├── video_rendering.py       # Frame → MP4, ffmpeg, audio
│   │   ├── utils.py                 # Shared helpers
│   │   └── requirements.txt
│   │
│   └── tauri/                       # Rust backend
│       ├── src/
│       │   ├── main.rs
│       │   ├── process_manager.rs   # Spawns/manages Python subprocess
│       │   ├── rpc_client.rs        # JSON-RPC client (stdio)
│       │   ├── database.rs          # SQLite (sqlx)
│       │   ├── models.rs            # Model scanning & metadata
│       │   ├── settings.rs          # Persisted settings
│       │   ├── commands.rs          # Tauri invoke commands
│       │   └── error.rs
│       ├── Cargo.toml
│       └── tauri.conf.json
│
├── docs/
│   └── superpowers/specs/2026-12-07-nizarai-design.md
│
├── .gitignore
├── README.md
└── package.json (root, for Tauri CLI)
```

---

## 7. Key Implementation Decisions

| Area | Decision | Rationale |
|------|----------|-----------|
| **Python entry point** | `python -m src.python.rpc_server` | Module execution, clean imports |
| **RPC transport** | stdio (stdin/stdout) | No port conflicts, simple, Tauri-friendly |
| **Process lifecycle** | One long-lived subprocess, restart on crash | Model loading is expensive; keep warm |
| **Model discovery** | Rust scans dirs → sends list to Python on startup | Single source of truth, fast UI |
| **Outputs** | `app_private_outputs/` with `.gitignore` + `.json` sidecars | Matches GENERATOR.py behavior exactly |
| **Hebrew/RTL** | Tailwind `dir="rtl"` on `<html>`, RTL-aware components | Native feel |
| **GPU detection** | Python reports `torch.cuda.is_available()` + device name | Accurate, no duplication |
| **Settings persistence** | SQLite (sqlx) + Tauri `AppHandle::path_resolver` | Structured, queryable, survives updates |

---

## 8. What's Left to the Builder

1. **Scaffold the monorepo** — root `package.json`, Tauri config, Vite + React + TS setup
2. **Rust backend** — process manager, RPC client, SQLite schema, Tauri commands
3. **Python engine** — extract GENERATOR.py logic into clean modules, add JSON-RPC server
4. **Frontend** — pages, components, hooks, RTL styling, gallery, all buttons wired
5. **Integration tests** — health check, model list, generate image, generate video, gallery CRUD
6. **Build & package** — `tauri build` → MSI/installer for Windows

---

## 9. Approval

**User approved this design on 2026-12-07.** Next step: invoke `superpowers:writing-plans` to create the implementation plan.