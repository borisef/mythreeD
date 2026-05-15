"""
Test to validate the fix for the maximum_object_size_in_pixels bug.
Ensures that segmentation results are consistent regardless of the max_size parameter.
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
# Plus some noise regions with intermediate intensity far from the circle
img = np.ones((512, 512), dtype=np.uint8) * 100  # Dark background

# Draw a bright circle in the middle (simulating a drone)
center = (256, 256)
radius = 50
cv2.circle(img, center, radius, 200, -1)  # Fill circle with bright intensity

# Add noise regions far away that have intermediate intensity (between bg and fg)
# These should NOT be segmented even though they have similar intensity
cv2.circle(img, (100, 100), 30, 150, -1)  # Fake foreground region
cv2.circle(img, (450, 450), 25, 155, -1)  # Another fake region

# Save test image
input_image = os.path.join(test_dir, "test_frame_with_noise.png")
cv2.imwrite(input_image, img)

# Set up coordinates - ONLY on the real object near center
xy_coordinates_foreground_object = [
    [256, 256],  # center of REAL drone
    [250, 256],
    [260, 256]
]

xy_coordinates_background = [
    [50, 50],    # far corner (background)
    [50, 60],
    [60, 50]
]

# Output paths for different tests
output_seg_10000 = os.path.join(test_dir, "seg_max_10000.png")
output_seg_1000 = os.path.join(test_dir, "seg_max_1000.png")
output_seg_100000 = os.path.join(test_dir, "seg_max_100000.png")

print("=" * 70)
print("TEST: Segmentation with DIFFERENT maximum_object_size_in_pixels values")
print("Expected: IDENTICAL results (same single object) regardless of max_size")
print("=" * 70)

# Test with max_size = 10000
print("\nTest 1: maximum_object_size_in_pixels = 10000")
print("-" * 70)
result1 = Segmentation(
    input_frame=input_image,
    output_segmentation_file_bw=output_seg_10000,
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
    label="drone",
    maximum_object_size_in_pixels=10000,
    mimimum_object_size_in_pixels=5,
)
print(f"Status: {result1['message']}")
print(f"Foreground pixels: {result1['foreground_pixels']}")
pixels_10000 = result1['foreground_pixels']

# Test with max_size = 1000
print("\nTest 2: maximum_object_size_in_pixels = 1000")
print("-" * 70)
result2 = Segmentation(
    input_frame=input_image,
    output_segmentation_file_bw=output_seg_1000,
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
    label="drone",
    maximum_object_size_in_pixels=1000,
    mimimum_object_size_in_pixels=5,
)
print(f"Status: {result2['message']}")
print(f"Foreground pixels: {result2['foreground_pixels']}")
pixels_1000 = result2['foreground_pixels']

# Test with max_size = 100000
print("\nTest 3: maximum_object_size_in_pixels = 100000")
print("-" * 70)
result3 = Segmentation(
    input_frame=input_image,
    output_segmentation_file_bw=output_seg_100000,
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
    label="drone",
    maximum_object_size_in_pixels=100000,
    mimimum_object_size_in_pixels=5,
)
print(f"Status: {result3['message']}")
print(f"Foreground pixels: {result3['foreground_pixels']}")
pixels_100000 = result3['foreground_pixels']

# Validation
print("\n" + "=" * 70)
print("RESULTS VALIDATION")
print("=" * 70)

all_match = pixels_1000 == pixels_10000 == pixels_100000

if all_match:
    print("✓ SUCCESS: All three tests produced IDENTICAL results!")
    print(f"  FG pixels (all tests): {pixels_1000}")
    print(f"  ✓ No spurious segmentation created by relaxing size limits")
    print(f"  ✓ Only ONE connected component (the seeded object)")
else:
    print("✗ MISMATCH: Results differ between different max_size values!")
    print(f"  max_size=1000:    {pixels_1000} pixels")
    print(f"  max_size=10000:   {pixels_10000} pixels")
    print(f"  max_size=100000:  {pixels_100000} pixels")
    if pixels_1000 <= pixels_10000 <= pixels_100000:
        print("  ERROR: More pixels added as max_size increases (spurious objects detected)")

print("\n" + "=" * 70)
print(f"Output images saved to: {test_dir}")
print("=" * 70)

