# NIZARAI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a professional native Windows desktop app (`E:\NIZARAI`) wrapping the GENERATOR.py inference engine via Tauri 2 + React + TypeScript frontend and Rust backend with JSON-RPC subprocess management.

**Architecture:** Tauri 2 app with three layers — React/TypeScript/Tailwind frontend, Rust/Tauri backend managing SQLite + Python subprocess via JSON-RPC over stdio, and a cleaned-up Python inference engine (GENERATOR.py split into modules) running as a long-lived subprocess.

**Tech Stack:** Tauri 2, Rust 1.78+, Node 20+, React 18, TypeScript, Vite, Tailwind CSS, SQLite (sqlx), Python 3.10+, torch, diffusers, PIL, ffmpeg

**Spec:** `docs/superpowers/specs/2026-12-07-nizarai-design.md`

## Global Constraints

- Platform: Windows 10/11 primary; Linux/macOS later
- Python 3.10+, Rust 1.78+, Node 20+
- No mock/stub code in shipped product
- All paths configurable via env vars (`LOCAL_IMAGE_MODEL`, `LOCAL_VIDEO_MODEL`, `LOCAL_I2V_MODEL`) with defaults under project
- Hebrew/RTL first — `dir="rtl"` on `<html>`, RTL-aware components
- Private outputs: `app_private_outputs/` with `.gitignore` + `.json` metadata sidecars
- One long-lived Python subprocess, restart on crash; JSON-RPC over stdio
- CUDA detection + VRAM offload toggle + bfloat16 when supported

## Review Focus

| Input / Condition | Expected Behavior | Test Location |
|-------------------|-------------------|---------------|
| Python subprocess crashes mid-generation | Rust restarts it, retries request once, surfaces error to UI if retry fails | Task 3 (process_manager) + Task 8 (integration) |
| Model directory missing / empty / dummy weights | UI shows "לא נמצאה" / "קובצי דמה" status, generation buttons disabled for that model type | Task 2 (model scanning) + Task 6 (frontend status) |
| CUDA OOM during generation | Python returns structured error, UI shows actionable message ("נסה CPU offload" / "הקטן רזולוציה") | Task 4 (RPC error handling) + Task 7 (frontend error UX) |
| Very long video (3000+ frames) | Chunked ffmpeg concat works, audio attached, no memory leak, progress reported | Task 5 (video rendering) + Task 8 (stress test) |
| Hebrew/RTL input in prompts | Normalized to English phrases correctly, generation works, UI remains RTL | Task 6 (prompt normalization) + Task 7 (RTL layout) |

---

### Task 1: Scaffold Monorepo & Tooling

**Files:**
- Create: `package.json` (root)
- Create: `pnpm-workspace.yaml` (optional, or npm workspaces)
- Create: `src/tauri/Cargo.toml`
- Create: `src/tauri/tauri.conf.json`
- Create: `src/frontend/package.json`
- Create: `src/frontend/tsconfig.json`
- Create: `src/frontend/vite.config.ts`
- Create: `src/frontend/tailwind.config.js`
- Create: `src/frontend/index.html`
- Create: `src/frontend/src/main.tsx`
- Create: `src/frontend/src/App.tsx`
- Create: `src/python/requirements.txt`
- Create: `.gitignore`
- Create: `README.md`

**Interfaces:**
- Produces: Working `npm install && npm run tauri dev` skeleton (empty window)

- [ ] **Step 1: Write root `package.json` with Tauri CLI scripts**
- [ ] **Step 2: Create Tauri config (`tauri.conf.json`) with identifier `com.nizarai.app`, window config, `frontendDist: "../frontend/dist"`**
- [ ] **Step 3: Create minimal Rust `Cargo.toml` with tauri, serde, tokio, sqlx, anyhow dependencies**
- [ ] **Step 4: Create frontend `package.json` with React 18, TypeScript, Vite, Tailwind, Zustand, @tauri-apps/api**
- [ ] **Step 5: Create `vite.config.ts` with React plugin, path aliases, build output to `../tauri/dist`**
- [ ] **Step 6: Create `tailwind.config.js` with `dir: "rtl"` default, Hebrew font (Assistant/Rubik), content paths**
- [ ] **Step 7: Create minimal `App.tsx` with RTL `dir="rtl"` on html, Hebrew UI skeleton**
- [ ] **Step 8: Run `npm install` (root + frontend), `cargo check` (tauri), `npm run dev` — verify empty window opens**

---

### Task 2: Rust Backend — Model Scanning, SQLite, Settings

**Files:**
- Create: `src/tauri/src/models.rs`
- Create: `src/tauri/src/database.rs`
- Create: `src/tauri/src/settings.rs`
- Create: `src/tauri/src/error.rs`
- Create: `src/tauri/src/commands.rs`
- Modify: `src/tauri/src/main.rs` (wire commands)
- Test: `src/tauri/tests/model_scanning_test.rs` (unit)

**Interfaces:**
- Consumes: Tauri `AppHandle` for paths
- Produces:
  - `scan_model_dirs() -> Result<ModelStatus>` — called by frontend on startup
  - `get_settings() / update_settings(Settings)` — persisted SQLite
  - `list_assets() -> Vec<Asset>` — gallery data

- [ ] **Step 1: Define `ModelStatus`, `ModelInfo`, `Settings`, `Asset` structs in `models.rs` (serde + sqlx)**
- [ ] **Step 2: Implement `scan_model_dir(path: &Path) -> ModelInfo` — checks `model_index.json`, weight files, size ≥ 50MB**
- [ ] **Step 3: Implement `scan_model_dirs()` Tauri command — reads env vars or defaults, returns all three model statuses**
- [ ] **Step 3b: Write unit test for `scan_model_dir` with temp dirs (missing, dummy, real)**
- [ ] **Step 4: Create SQLite schema in `database.rs` — tables: `settings`, `assets`, `generation_history` (sqlx migrations)**
- [ ] **Step 5: Implement `Settings` CRUD with `AppHandle::path_resolver().app_data_dir()`**
- [ ] **Step 6: Implement `Asset` CRUD (gallery) — metadata from `.json` sidecars**
- [ ] **Step 7: Register all commands in `commands.rs`, wire in `main.rs`**
- [ ] **Step 8: `cargo test` — all model scanning + DB tests pass**

---

### Task 3: Rust Backend — Python Process Manager + JSON-RPC Client

**Files:**
- Create: `src/tauri/src/process_manager.rs`
- Create: `src/tauri/src/rpc_client.rs`
- Modify: `src/tauri/src/commands.rs` (add generation commands)
- Modify: `src/tauri/src/main.rs` (spawn process on startup)
- Test: `src/tauri/tests/process_manager_test.rs`

**Interfaces:**
- Consumes: `Settings` (python path, model dirs, cpu_offload), `AppHandle`
- Produces:
  - `rpc_call(method: &str, params: Value) -> Result<Value>` — used by all generation commands
  - Process lifecycle: spawn on startup, restart on crash (max 3 retries), shutdown on app exit

- [ ] **Step 1: Define JSON-RPC types in `rpc_client.rs` — `Request`, `Response`, `Error` (serde)**
- [ ] **Step 2: Implement `RpcClient` with stdin/stdout framing (newline-delimited JSON), request/response correlation by `id`**
- [ ] **Step 3: Implement `ProcessManager::spawn()` — `Command::new("python").args(["-m", "src.python.rpc_server"])` with piped stdin/stdout/stderr**
- [ ] **Step 4: Implement `health_check()` RPC call on startup; retry spawn up to 3 times with backoff**
- [ ] **Step 5: Implement `rpc_call` with 300s timeout (generation), 30s timeout (status); auto-retry once on process death**
- [ ] **Step 6: Add Tauri commands: `generate_image`, `img2img_edit`, `upscale`, `restore`, `smart_enhance`, `generate_video`, `animate_image`, `stress_test_5min`, `get_system_status` — all delegate to `rpc_call`**
- [ ] **Step 7: Write unit test — mock subprocess that echoes JSON-RPC, verify request/response correlation**
- [ ] **Step 8: `cargo test` — process manager + RPC tests pass**

---

### Task 4: Python Inference Engine — JSON-RPC Server + Model Loader

**Files:**
- Create: `src/python/rpc_server.py`
- Create: `src/python/model_loader.py`
- Create: `src/python/utils.py`
- Modify: `src/python/requirements.txt`
- Test: `src/python/tests/test_rpc_server.py`

**Interfaces:**
- Consumes: stdin/stdout JSON-RPC, model dirs from RPC `initialize` call
- Produces: JSON-RPC responses for all methods; loads models on demand, caches in memory

- [ ] **Step 1: Write `rpc_server.py` — stdio loop, `jsonrpc` 2.0 compliance, method dispatch table**
- [ ] **Step 2: Implement `initialize(params)` — receives model dirs, CUDA preference, returns `health_check` result**
- [ ] **Step 3: Implement `model_loader.py` — `load_pipeline()`, `load_img2img_pipeline()`, `load_video_pipeline()`, `load_i2v_pipeline()` with caching (lru_cache / module globals)**
- [ ] **Step 4: Port `_check_model_dir_status`, `_select_dtype`, `_configure_device`, `_find_single_weight_file` from GENERATOR.py**
- [ ] **Step 5: Implement `health_check()` — returns CUDA status, model statuses, output counts**
- [ ] **Step 6: Implement `list_models()` — returns detailed model info per directory**
- [ ] **Step 7: Write test — spawn server subprocess, send `initialize` + `health_check`, verify response structure**
- [ ] **Step 8: `pytest src/python/tests/` — all pass**

---

### Task 5: Python Inference Engine — Generation Methods (Image)

**Files:**
- Create: `src/python/generation.py`
- Create: `src/python/image_processing.py`
- Modify: `src/python/rpc_server.py` (register methods)
- Test: `src/python/tests/test_generation.py`

**Interfaces:**
- Consumes: RPC params matching frontend types
- Produces: `{"image_path": str, "seed": int, "metadata": dict}`

- [ ] **Step 1: Port `normalize_prompt_for_model`, `_generate_clean_base_image`, `build_generator` from GENERATOR.py → `generation.py`**
- [ ] **Step 2: Implement `generate_image(params)` RPC method — txt2img with all params (prompt, seed, width, height, steps, guidance, cpu_offload)**
- [ ] **Step 3: Implement `img2img_edit(params)` — smart_img2img_edit logic, fidelity guard prompt, strength clamp 0.2–0.5**
- [ ] **Step 4: Port `upscale_image_pil`, `restore_old_image_pil`, `edit_image_pil`, `smart_ai_enhance_pil`, `analyze_image_ai_metrics` → `image_processing.py`**
- [ ] **Step 5: Implement `upscale`, `restore`, `edit`, `smart_enhance` RPC methods**
- [ ] **Step 6: Implement `save_media_metadata` + `build_unique_output_path` — writes to `app_private_outputs/` with `.json` sidecar**
- [ ] **Step 7: Write tests with mocked pipelines (monkeypatch diffusers) — verify output paths, metadata structure**
- [ ] **Step 8: `pytest src/python/tests/test_generation.py` — all pass**

---

### Task 6: Python Inference Engine — Video Generation + Rendering

**Files:**
- Create: `src/python/video_rendering.py`
- Modify: `src/python/generation.py` (video methods)
- Modify: `src/python/rpc_server.py` (register methods)
- Test: `src/python/tests/test_video.py`

**Interfaces:**
- Consumes: RPC params (prompt, seed, width, height, steps, guidance, num_frames, fps, cpu_offload, source_image?)
- Produces: `{"video_path": str, "frame_count": int, "duration_sec": float, "qa_report": dict}`

- [ ] **Step 1: Port `build_image_variation_frames`, `_render_single_variation_frame`, `_build_scene_keyframes`, `_motion_params_from_hint` → `video_rendering.py`**
- [ ] **Step 2: Port `render_mp4_from_frames`, `_concat_mp4_with_ffmpeg`, `_attach_audio_to_ffmpeg`, `verify_video_output` → `video_rendering.py`**
- [ ] **Step 3: Implement `generate_video(params)` — text→video with fallback to variations (matches GENERATOR.py `generate_direct_video_with_fallback`)**
- [ ] **Step 4: Implement `animate_image(params)` — image→video (matches `animate_image_to_mp4`)**
- [ ] **Step 5: Implement `stress_test_5min(params)` — 300s / 3000 frames, returns QA report**
- [ ] **Step 6: Write tests — mock ffmpeg, verify chunked concat logic, QA report structure**
- [ ] **Step 7: `pytest src/python/tests/test_video.py` — all pass**

---

### Task 7: Frontend — Core UI Pages & State

**Files:**
- Create: `src/frontend/src/types/rpc.ts` (TypeScript interfaces matching RPC)
- Create: `src/frontend/src/services/tauri.ts` (invoke wrappers)
- Create: `src/frontend/src/stores/useAppStore.ts` (Zustand: settings, models, assets, generation state)
- Create: `src/frontend/src/components/` — `Layout.tsx`, `Sidebar.tsx`, `ModelStatusCard.tsx`, `PromptInput.tsx`, `ParameterPanel.tsx`, `ProgressModal.tsx`, `ErrorToast.tsx`, `AssetCard.tsx`, `AssetGrid.tsx`
- Create: `src/frontend/src/pages/` — `Dashboard.tsx`, `TextToImage.tsx`, `Img2Img.tsx`, `UpscaleRestore.tsx`, `EditImage.tsx`, `SmartAIEdit.tsx`, `TextToVideo.tsx`, `ImageToVideo.tsx`, `StressTest.tsx`, `Gallery.tsx`, `Settings.tsx`
- Create: `src/frontend/src/hooks/` — `useInference.ts`, `useGallery.ts`, `useModels.ts`
- Modify: `src/frontend/src/App.tsx` (routing)
- Modify: `src/frontend/src/main.tsx` (RTL dir, font)
- Test: `src/frontend/src/__tests__/` (component tests with Vitest + React Testing Library)

**Interfaces:**
- Consumes: Tauri commands from Tasks 2–3, RPC types from Task 4
- Produces: Fully wired UI — every button calls the correct command, loading states, error toasts, RTL layout

- [ ] **Step 1: Define TypeScript interfaces in `types/rpc.ts` matching Python RPC request/response exactly**
- [ ] **Step 2: Create `services/tauri.ts` — typed `invoke` wrappers for all commands**
- [ ] **Step 3: Implement `useAppStore` — settings, model status, assets, active generation, toasts**
- [ ] **Step 4: Build `Layout` + `Sidebar` with Hebrew labels, RTL flex, responsive**
- [ ] **Step 5: Build `Dashboard` — system status cards (model status, CUDA, output counts), refresh button**
- [ ] **Step 6: Build `TextToImage` — prompt textarea (RTL), parameter sliders, seed input, generate button → `generate_image` command, show result image + metadata**
- [ ] **Step 7: Build `Img2Img` + `SmartAIEdit` — image upload/selector, strength slider, prompt, generate → `img2img_edit` / `smart_enhance`**
- [ ] **Step 8: Build `UpscaleRestore` + `EditImage` — factor sliders, brightness/contrast/color/sharpness, rotate/flip, preview → save**
- [ ] **Step 9: Build `TextToVideo` + `ImageToVideo` — frame count, FPS, duration calculator, generate → `generate_video` / `animate_image`, video player**
- [ ] **Step 10: Build `StressTest` — 5-min test button, progress modal with live QA metrics**
- [ ] **Step 11: Build `Gallery` — tabs (images/videos), seed filter, AssetGrid with delete, click-to-animate**
- [ ] **Step 12: Build `Settings` — model dir pickers (Tauri dialog), CPU offload toggle, save → `update_settings`**
- [ ] **Step 13: Wire routing in `App.tsx`, global error boundary, toast system**
- [ ] **Step 14: `npm run test` (Vitest) — component tests pass**

---

### Task 8: Integration Tests & End-to-End Verification

**Files:**
- Create: `tests/e2e/` — Playwright tests
- Create: `src/tauri/tests/integration_test.rs` (Rust-side integration)

**Interfaces:**
- Consumes: Built app (Tauri dev or built binary)
- Produces: Verified working flows

- [ ] **Step 1: Write Rust integration test — spawn app, call `scan_model_dirs`, `health_check`, `generate_image` (with dummy model), verify asset in gallery**
- [ ] **Step 2: Write Playwright test — launch app, navigate Dashboard → TextToImage → generate → verify image appears in Gallery**
- [ ] **Step 3: Write Playwright test — Image→Video flow: upload image → animate → verify MP4 plays**
- [ ] **Step 4: Write Playwright test — StressTest 5-min (abbreviated: 10s) → verify QA report structure**
- [ ] **Step 5: Write Playwright test — RTL verification: Hebrew prompt input, RTL layout, no horizontal scroll**
- [ ] **Step 6: Run full test suite — `cargo test` + `npm run test` + `npx playwright test` — all pass**

---

### Task 9: Build, Package & Polish

**Files:**
- Modify: `src/tauri/tauri.conf.json` (bundle config, icon, identifier)
- Create: `.github/workflows/build.yml` (CI)
- Create: `src/frontend/public/icon.png` / `icon.ico`

**Interfaces:**
- Produces: Windows MSI installer, portable executable

- [ ] **Step 1: Configure `tauri.conf.json` bundle — MSI target, icon, publisher, version from `package.json`**
- [ ] **Step 2: Add app icon (PNG/ICO) to frontend public, reference in tauri.conf.json**
- [ ] **Step 3: Run `npm run tauri build` — verify MSI installs and runs on clean Windows**
- [ ] **Step 4: Add GitHub Actions workflow — build on Windows runner, upload MSI artifact**
- [ ] **Step 5: Smoke test installed app — model scan, generate image, generate video, gallery persist across restart**
- [ ] **Step 6: Final commit + tag `v1.0.0`**

---

## Execution Recommendation

**Plan complete and saved to `docs/superpowers/plans/2026-12-07-nizarai-implementation.md`.**

**Please review the plan. Which execution approach would you prefer?**

- **Subagent-driven** — A fresh subagent implements each task and a fresh reviewer checks it before the next one starts, then a whole-branch review at the end. Most thorough; costs a fresh context per task and per review.
- **Native** — I implement every task myself in this session, the way this harness runs work, then one fresh reviewer on the most capable model checks the whole branch. Cheapest and fastest; no independent review until the end.

**For this plan I recommend Subagent-driven, because the tasks have tight interface contracts (RPC types, Tauri commands, TypeScript interfaces) that must match exactly across Rust/Python/TypeScript boundaries — independent verification at each boundary catches mismatches early. Does the plan capture what you want, and which approach should we use?**