
"""Preprocess vehicle sketches and derive Canny edge conditioning images.

The application calls :func:`detect_edges` after resizing an uploaded sketch.
This module converts the PIL input to RGB, uses NumPy and OpenCV for grayscale
conversion, blur, and Canny detection, then returns an RGB PIL edge map for
preview and ControlNet conditioning.
"""

# Image-processing dependencies
import cv2
import numpy as np
from PIL import Image


def detect_edges(image):
    """Convert a PIL sketch into an RGB Canny edge image.

    The input is converted to RGB, transformed to grayscale with OpenCV,
    blurred with a 5 × 5 Gaussian kernel, and processed by Canny using
    thresholds 50 and 150. The resulting edge map is converted back to RGB.

    Args:
        image: PIL image to process.

    Returns:
        A PIL image containing the three-channel Canny edge map.
    """

    # Convert PIL image to NumPy array
    image = np.array(image.convert("RGB"))

    # Convert RGB to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Reduce unwanted noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Apply Canny edge detection
    edges = cv2.Canny(
        blurred,
        threshold1=50,
        threshold2=150
    )

    # Convert edge map into RGB image
    edge_image = Image.fromarray(edges).convert("RGB")

    return edge_image
