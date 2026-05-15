"""
Quick test of the simple segmentation implementation.
Creates a synthetic test image and runs the segmentation.
"""

import numpy as np
import cv2
import tempfile
import os
from play_with_segmentation import Segmentation

# Create a temporary directory for test output
test_dir = tempfile.mkdtemp()

# Create a synthetic test image (512x512 grayscale)
# Background (darker): intensity ~100
# Foreground object (brighter circle): intensity ~200
img = np.ones((512, 512), dtype=np.uint8) * 100  # Dark background

# Draw a bright circle in the middle (simulating a drone)
center = (256, 256)
radius = 50
cv2.circle(img, center, radius, 200, -1)  # Fill circle with bright intensity

# Save test image
input_image = os.path.join(test_dir, "test_frame.png")
cv2.imwrite(input_image, img)

# Set up coordinates (inside and outside the circle)
xy_coordinates_foreground_object = [
    [256, 256],  # center of circle
    [250, 256],
    [260, 256]
]

xy_coordinates_background = [
    [100, 100],  # far corner (background)
    [100, 110],
    [110, 100]
]

# Output path
output_segmentation = os.path.join(test_dir, "test_segmentation.png")

# Test 1: With morphological cleanup
print("=" * 60)
print("Test 1: Simple segmentation WITH morphological cleanup")
print("=" * 60)
result1 = Segmentation(
    input_frame=input_image,
    output_segmentation_file_bw=output_segmentation,
    previous_frame=None,
    previous_frame_segmentation=None,
    bbox=None,
    xy_coordinates_foreground_object=xy_coordinates_foreground_object,
    xy_coordinates_background=xy_coordinates_background,
    alg_params={
        "method": "simple",
        "morphological_cleanup": True,
        "cleanup_kernel_size": 5
    },
    label="test_drone",
    maximum_object_size_in_pixels=10000,
    mimimum_object_size_in_pixels=5,
)

print(f"Status: {result1['message']}")
if result1['success']:
    print(f"✓ Segmentation successful!")
    print(f"  Output saved to: {result1['output_path']}")
    print(f"  FG mean intensity: {result1['fg_mean_intensity']:.1f}")
    print(f"  BG mean intensity: {result1['bg_mean_intensity']:.1f}")
    print(f"  FG pixels: {result1['foreground_pixels']}")

# Test 2: Without morphological cleanup
print("\n" + "=" * 60)
print("Test 2: Simple segmentation WITHOUT morphological cleanup")
print("=" * 60)
output_segmentation2 = os.path.join(test_dir, "test_segmentation_no_cleanup.png")
result2 = Segmentation(
    input_frame=input_image,
    output_segmentation_file_bw=output_segmentation2,
    previous_frame=None,
    previous_frame_segmentation=None,
    bbox=None,
    xy_coordinates_foreground_object=xy_coordinates_foreground_object,
    xy_coordinates_background=xy_coordinates_background,
    alg_params={
        "method": "simple",
        "morphological_cleanup": False
    },
    label="test_drone",
    maximum_object_size_in_pixels=10000,
    mimimum_object_size_in_pixels=5,
)

print(f"Status: {result2['message']}")
if result2['success']:
    print(f"✓ Segmentation successful!")
    print(f"  Output saved to: {result2['output_path']}")
    print(f"  FG pixels: {result2['foreground_pixels']}")

# Test 3: With bbox
print("\n" + "=" * 60)
print("Test 3: Simple segmentation with BBOX")
print("=" * 60)
output_segmentation3 = os.path.join(test_dir, "test_segmentation_bbox.png")
result3 = Segmentation(
    input_frame=input_image,
    output_segmentation_file_bw=output_segmentation3,
    previous_frame=None,
    previous_frame_segmentation=None,
    bbox=[200, 200, 350, 350],  # Limit to region around circle
    xy_coordinates_foreground_object=xy_coordinates_foreground_object,
    xy_coordinates_background=xy_coordinates_background,
    alg_params={
        "method": "simple",
        "morphological_cleanup": True,
        "cleanup_kernel_size": 3
    },
    label="test_drone",
    maximum_object_size_in_pixels=10000,
    mimimum_object_size_in_pixels=5,
)

print(f"Status: {result3['message']}")
if result3['success']:
    print(f"✓ Segmentation successful!")
    print(f"  Output saved to: {result3['output_path']}")
    print(f"  FG pixels: {result3['foreground_pixels']}")

print("\n" + "=" * 60)
print(f"All test files saved to: {test_dir}")
print("=" * 60)

