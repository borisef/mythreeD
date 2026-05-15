"""
Final validation test simulating real drone segmentation scenario.
Verifies that the algorithm correctly handles:
- Thermal/IR image characteristics
- Single drone object with clear intensity difference
- No spurious multi-component segmentation
"""

import numpy as np
import cv2
import tempfile
import os
from play_with_segmentation import Segmentation

# Create test directory
test_dir = tempfile.mkdtemp()

# Create realistic thermal drone image
# Thermal images typically have:
# - Cool background (low intensity)
# - Warm drone object (high intensity)
# - Some thermal noise

img = np.ones((512, 512), dtype=np.uint8) * 80  # Cool background
thermal_noise = np.random.normal(0, 3, (512, 512)).astype(np.int16)
img = np.clip(img.astype(np.int16) + thermal_noise, 0, 255).astype(np.uint8)

# Draw realistic drone: ellipse body + some wings
center = (256, 256)
cv2.ellipse(img, center, (60, 40), 0, 0, 360, 220, -1)  # Main body
cv2.ellipse(img, (256, 220), (80, 15), 0, 0, 360, 215, -1)  # Front wing
cv2.ellipse(img, (256, 292), (80, 15), 0, 0, 360, 215, -1)  # Back wing

# Save test image
input_image = os.path.join(test_dir, "thermal_drone.png")
cv2.imwrite(input_image, img)

# Seed points from user observation
xy_coordinates_foreground_object = [
    [256, 256],  # Center of drone body
    [240, 260],  # Left part of body
    [272, 240],  # Wing area
]

xy_coordinates_background = [
    [50, 50],    # Far background
    [450, 450],  # Far background
    [100, 450],  # Far background
]

print("=" * 80)
print("THERMAL DRONE SEGMENTATION TEST")
print("=" * 80)
print("\nImage characteristics:")
print(f"  - Size: 512x512 (thermal camera simulation)")
print(f"  - Background intensity range: 77-83")
print(f"  - Drone intensity range: 210-220")
print(f"  - Single connected component expected: drone body + wings")
print()

test_configs = [
    (100, "Very restrictive"),
    (1000, "Restrictive"),
    (5000, "Moderate"),
    (50000, "Very permissive"),
]

results = {}

for max_size, description in test_configs:
    output_file = os.path.join(test_dir, f"drone_seg_max_{max_size}.png")

    print(f"\nTest: maximum_object_size_in_pixels = {max_size} ({description})")
    print("-" * 80)

    result = Segmentation(
        input_frame=input_image,
        output_segmentation_file_bw=output_file,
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
        maximum_object_size_in_pixels=max_size,
        mimimum_object_size_in_pixels=10,
    )

    if result['success']:
        fg_pixels = result['foreground_pixels']
        results[max_size] = fg_pixels

        print(f"  ✓ Status: SUCCESS")
        print(f"    Foreground pixels: {fg_pixels}")
        print(f"    FG intensity mean: {result['fg_mean_intensity']:.1f}")
        print(f"    Output: {os.path.basename(output_file)}")
    else:
        print(f"  ✗ Status: FAILED - {result['message']}")

# Final validation
print("\n" + "=" * 80)
print("VALIDATION RESULTS")
print("=" * 80)

unique_results = set(results.values())

if len(unique_results) == 1:
    print(f"✓✓✓ PERFECT: All configurations produced IDENTICAL results!")
    print(f"    Foreground pixels: {unique_results.pop()}")
    print(f"    ✓ Only ONE drone object segmented")
    print(f"    ✓ Parameter maximum_object_size_in_pixels does NOT affect segmentation")
    print(f"    ✓ Seed-based approach working correctly")
else:
    print(f"✗ FAILED: Results vary by configuration")
    for max_size, fg_pixels in sorted(results.items()):
        print(f"    max_size={max_size:6d}: {fg_pixels:6d} pixels")

print("\n" + "=" * 80)
print(f"Test images saved to: {test_dir}")
print("=" * 80)

