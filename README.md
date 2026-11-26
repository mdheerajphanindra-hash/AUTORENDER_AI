# AutoRender AI

AutoRender AI is a local Gradio application that turns a vehicle sketch into a photorealistic vehicle render. It extracts Canny edges from the uploaded image and supplies that edge map to pretrained Stable Diffusion 1.5 and ControlNet models stored on the local machine.

The project uses those models for inference; it does not train Stable Diffusion or ControlNet.

## Problem and objectives

Vehicle concepts are often drawn before a finished visual render is available. AutoRender AI provides a sketch-conditioned workflow for previewing a vehicle concept as an AI-generated image.

The implemented objectives are to:

- Accept a vehicle sketch and optional text prompt through a Gradio interface.
- Preserve sketch structure with OpenCV Canny edge detection and ControlNet.
- Let the user adjust inference steps, guidance scale, ControlNet strength, and generation seed.
- Display the sketch, its edge map, and the generated image, with a download action for the result.

## Technologies and models

| Technology | Role in the project |
|---|---|
| Python | Application and inference orchestration |
| Gradio | Web interface and callback wiring |
| PyTorch | GPU availability, inference context, and random generator |
| Diffusers | ControlNet and Stable Diffusion pipeline loading and inference |
| OpenCV | Grayscale conversion, Gaussian blur, and Canny edge detection |
| NumPy | Conversion of the PIL image to an array for OpenCV |
| Pillow | Sketch and generated image handling |

The renderer expects pretrained Stable Diffusion 1.5 and ControlNet Canny model files in local directories. The application does not download weights at runtime and does not include model weights in this project.

## Architecture

```mermaid
flowchart LR
    User[Vehicle sketch and settings] --> UI[Gradio interface in app.py]
    UI --> Process[process_sketch]
    Process --> Edges[detect_edges in src/image_processing.py]
    Edges --> Renderer[load_pipeline in src/renderer.py]
    Renderer --> Models[Local Stable Diffusion and ControlNet weights]
    Process --> Result[Generated PNG in outputs/latest_render.png]
    Result --> UI
```

## Workflow

1. The user uploads a sketch and sets the prompt and generation controls.
2. `app.py` validates the image, applies the built-in default prompt when the prompt field is empty, converts the sketch to RGB, and resizes it to 512 × 512 pixels.
3. `src/image_processing.py` converts the RGB image to grayscale, applies a 5 × 5 Gaussian blur, and runs Canny edge detection with thresholds 50 and 150. The edge map is returned as an RGB PIL image.
4. `app.py` obtains the cached inference pipeline from `src/renderer.py`. Pipeline loading checks for CUDA, reports the NVIDIA GPU, loads local FP16 weights, configures `UniPCMultistepScheduler`, and enables model CPU offloading.
5. The pipeline receives the prompt, negative prompt, edge map, seed, and selected inference settings. The generated image is saved to `outputs/latest_render.png` and returned with the previews, status text, and download path.

## Project structure

```text
AUTORENDER_AI/
├── app.py
├── design.py
├── test_model.py
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── image_processing.py
│   ├── renderer.py
│   └── ui_design.py
├── models/                  # Expected at runtime; not included in the repository
│   ├── stable-diffusion/
│   └── controlnet-canny/
├── uploads/                 # Created by app.py; currently empty
└── outputs/                 # Created by app.py; generated images go here
```

The `.venv/` directory contains the local Python environment, and `.gradio/` contains local Gradio data. These are local files and are not required in the GitHub repository.

`app.py` imports UI assets from the root-level `design.py`. The existing `src/ui_design.py` contains a near-copy of those assets, with minor whitespace differences, and is not imported by the application. Both files are retained in the current project.

The `models/` directories are referenced as paths relative to the working directory. They are not included in the repository and must be populated with compatible local model files before image generation can run.

## Important Python files

| File | Responsibility |
|---|---|
| `app.py` | Creates the Gradio interface, caches the inference pipeline, processes requests, saves output, and launches the server. |
| `design.py` | Defines the Gradio theme and the HTML, CSS, and JavaScript assets used by `app.py`. |
| `src/ui_design.py` | Retained near-copy of the UI assets; not referenced by current application imports. |
| `src/image_processing.py` | Implements RGB conversion and Canny edge preprocessing. |
| `src/renderer.py` | Loads and configures local pretrained model components for inference. |
| `test_model.py` | Standalone manual inference script using a fixed input path, prompt, and settings. |

### Important functions

- `app.get_pipeline()` loads the pipeline on the first request and reuses the module-level instance for later requests.
- `app.process_sketch(image, prompt, steps, guidance, control_strength, seed)` validates and resizes the sketch, creates the edge map, runs generation, saves the result, and returns the sketch, edge map, result, status, and output path in the order expected by the Gradio components. Processing failures are raised as Gradio errors.
- `src.image_processing.detect_edges(image)` converts a PIL image to RGB, grayscale, and a blurred image before applying Canny thresholds 50 and 150; it returns the edge map as an RGB PIL image.
- `src.renderer.load_pipeline()` checks CUDA availability, identifies the NVIDIA GPU, loads the local models in FP16, configures the UniPC scheduler, enables CPU offloading, and returns the configured pipeline.
- `design.build_autorender_theme()` constructs the Gradio `Soft` theme using the current fonts, palette, component styling, and shadows.

## Installation and setup

Use a compatible Python version. The following instructions are for Windows PowerShell.

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install PyTorch and TorchVision

This project currently requires an NVIDIA GPU with CUDA support.

The following command matches the configuration tested on the development laptop: PyTorch 2.11.0 and TorchVision 0.26.0 with CUDA 12.6.

```powershell
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu126
```

For computers with a different operating system, NVIDIA driver, or CUDA configuration, select a compatible PyTorch installation command from the official PyTorch website:

https://pytorch.org/get-started/locally/

### 3. Install the remaining project dependencies

After installing PyTorch and TorchVision, run:

```powershell
python -m pip install -r requirements.txt
```

The `requirements.txt` file contains the remaining project dependencies. PyTorch and TorchVision are installed separately to avoid forcing the same CUDA build on every computer.

### 4. Verify the installation

Run the following command:

```powershell
python -c "import torch, torchvision; print('PyTorch:', torch.__version__); print('Torchvision:', torchvision.__version__); print('CUDA available:', torch.cuda.is_available())"
```

The CUDA availability result should be `True` before running the application.

**Note:** The current renderer checks for CUDA and raises an error when CUDA is unavailable. CPU-only inference is not supported by the current implementation.

## Model files

Place the model files in the directories already configured in `src/renderer.py`:

```text
models/
├── stable-diffusion/       # Stable Diffusion 1.5
└── controlnet-canny/       # ControlNet Canny
```

Both loaders use `local_files_only=True`, so the directories must contain the required model files before the first generation request. The current renderer raises an error when CUDA is unavailable; model CPU offloading does not remove that CUDA availability check.

The model weights are not included in this GitHub repository. They must be obtained and placed in the expected local directories separately.

## Run the application

From the project root, activate the environment and run:

```powershell
python app.py
```

Open http://localhost:7860 on the same machine. Gradio is configured to bind to `0.0.0.0` on port `7860`. The application code does not start a public tunnel or establish a public deployment.

## Inputs and outputs

- **Input:** A vehicle sketch uploaded through the Gradio image component. The callback converts it to RGB and resizes it to 512 × 512. Although `app.py` creates an `uploads/` directory, it does not explicitly save uploaded images there.
- **Prompt:** A user-entered rendering prompt. When blank, the callback uses its built-in sports-car prompt. A fixed negative prompt is also passed to the model.
- **Controls:** Inference steps default to 15 (range 5–30), guidance scale to 7 (range 1–15), ControlNet strength to 0.8 (range 0.1–1.5), and seed to 42.
- **Application output:** The generated PNG is saved to `outputs/latest_render.png`; a later generation overwrites that path. The interface also shows the resized sketch, edge map, generated image, and processing status.
- **Standalone script output:** `test_model.py` expects `uploads/car_sketch.png` and saves a render to `outputs/first_render.png`.

## Limitations and future work

Current limitations:

- Generation requires an available CUDA-enabled NVIDIA GPU and compatible local model files.
- The inspected workspace does not currently contain the model directories or `uploads/car_sketch.png`, so full model inference is not available from this checkout as-is.
- The application resizes all sketches to 512 × 512 and overwrites the latest application render on each successful request.
- `test_model.py` is a manual inference script, not an automated test suite.
- The current pipeline disables the built-in safety checker. Additional safety measures would be needed before public deployment.

Possible future improvements, not implemented here, include consolidating the duplicate UI modules after choosing a canonical import path and adding automated tests for preprocessing and request wiring.