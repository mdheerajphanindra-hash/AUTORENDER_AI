
"""Load and configure AutoRender AI's local image-generation pipeline.

This module provides the model-loading boundary used by ``app.py`` and the
standalone ``test_model.py`` script. It loads the configured local ControlNet
and Stable Diffusion weights, sets the UniPC scheduler, and returns a pipeline
ready to accept edge-conditioned image-generation requests.
"""

# PyTorch and Diffusers model components
import torch
from diffusers import (
    ControlNetModel,
    StableDiffusionControlNetPipeline,
    UniPCMultistepScheduler
)

# Local pretrained model directories, relative to the application working directory
BASE_DIR = "models/stable-diffusion"
CONTROLNET_DIR = "models/controlnet-canny"


def load_pipeline():
    """Load the local FP16 ControlNet and Stable Diffusion inference pipeline.

    The function verifies CUDA availability, reports the selected NVIDIA GPU,
    loads both pretrained models from their configured local directories,
    installs a UniPCMultistepScheduler, and enables model CPU offloading.

    Returns:
        A configured ``StableDiffusionControlNetPipeline`` instance.

    Raises:
        RuntimeError: If CUDA is unavailable.
        OSError: If model files cannot be read from the configured directories.
        Exception: If PyTorch or Diffusers raises an error during setup.
    """

    # Verify CUDA availability and identify the selected GPU.
    print("Checking GPU...")

    if not torch.cuda.is_available():
        raise RuntimeError("NVIDIA GPU is not available!")

    print("GPU:", torch.cuda.get_device_name(0))

    dtype = torch.float16

    # Load the local ControlNet Canny weights in half precision.
    print("Loading ControlNet FP16...")

    controlnet = ControlNetModel.from_pretrained(
        CONTROLNET_DIR,
        torch_dtype=dtype,
        variant="fp16",
        use_safetensors=True,
        local_files_only=True
    )

    # Assemble the Stable Diffusion ControlNet pipeline and scheduler.
    print("Loading Stable Diffusion FP16...")

    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        BASE_DIR,
        controlnet=controlnet,
        torch_dtype=dtype,
        variant="fp16",
        use_safetensors=True,
        safety_checker=None,
        local_files_only=True
    )

    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config
    )

    # Reduce model residency on the GPU during inference.
    pipe.enable_model_cpu_offload()

    print("AutoRender AI pipeline loaded successfully!")

    return pipe
