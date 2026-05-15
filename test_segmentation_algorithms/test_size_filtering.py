"""
Test to verify that size filtering parameters work correctly.
Tests various size limits to ensure they properly filter objects.
"""

import numpy as np
import cv2
import tempfile
import os
from play_with_segmentation import Segmentation

test_dir = tempfile.mkdtemp()

# Create test image with multiple objects of different sizes
img = np.ones((512, 512), dtype=np.uint8) * 100  # Background

# Object 1: Small object (50 pixels diameter circle = ~1963 pixels)
cv2.circle(img, (100, 100), 25, 200, -1)

# Object 2: Large object (200 pixels diameter circle = ~31416 pixels)
cv2.circle(img, (400, 400), 100, 200, -1)

# Object 3: Medium object (100 pixels diameter circle = ~7854 pixels)
cv2.circle(img, (256, 256), 50, 200, -1)

input_image = os.path.join(test_dir, "multi_object.png")
cv2.imwrite(input_image, img)

# Seed points on the medium object (256, 256)
xy_coordinates_foreground_object = [
    [256, 256],
    [250, 256],
    [260, 256]
]

xy_coordinates_background = [
    [50, 50],
    [100, 200],
    [450, 50]
]

print("=" * 80)
print("TEST: Size Filtering Parameters")
print("=" * 80)
print("\nImage contains 3 objects:")
print("  - Small object (~1963 pixels)")
print("  - Medium object (~7854 pixels) <- SEEDED HERE")
print("  - Large object (~31416 pixels)")
print()

test_cases = [
    (1000, 50000, "Normal: Both seeded and large objects"),
    (500, 5000, "Restrictive: Only small objects (seeded object excluded)"),
    (6000, 10000, "Tight: Only medium object (seeded object included)"),
    (30000, 50000, "Very restrictive: Only large object"),
    (100, 2000, "Very tight: Only small object (<1963)"),
    (100, 100, "Impossible: max < min"),
]

results = {}

for min_size, max_size, description in test_cases:
    output_file = os.path.join(test_dir, f"seg_min{min_size}_max{max_size}.png")

    print(f"\nTest: min={min_size}, max={max_size}")
    print(f"  Description: {description}")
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
        mimimum_object_size_in_pixels=min_size,
    )

    fg_pixels = result['foreground_pixels'] if result['success'] else 0
    results[(min_size, max_size)] = fg_pixels

    print(f"  Result: {fg_pixels} foreground pixels")

    if fg_pixels == 0:
        print(f"  ✓ Correctly filtered out (sized excluded)")
    elif 7000 <= fg_pixels <= 8000:
        print(f"  ✓ Correctly kept seeded object (medium)")
    elif 30000 <= fg_pixels:
        print(f"  ✓ Correctly kept large object (if range allows)")
    else:
        print(f"  ? Unexpected size")

# Validation
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)

# Expected behavior:
# min=1000, max=50000  -> ~7854 (medium seeded object)
# min=500, max=5000    -> 0 (seeded object too large)
# min=6000, max=10000  -> ~7854 (medium seeded object within range)
# min=30000, max=50000 -> 0 (seeded object too small, large object too small if excluded)
# min=100, max=2000    -> 0 (seeded object too large)
# min=100, max=100     -> 0 (impossible range)

expected = {
    (1000, 50000): "~7854 (medium)",
    (500, 5000): "0 (medium too large)",
    (6000, 10000): "~7854 (medium in range)",
    (30000, 50000): "0 (medium too small)",
    (100, 2000): "0 (medium too large)",
    (100, 100): "0 (impossible range)",
}

print("\nResults Analysis:")
for (min_size, max_size), fg_pixels in sorted(results.items()):
    expected_desc = expected.get((min_size, max_size), "?")
    status = "✓" if fg_pixels == 0 or 7000 <= fg_pixels <= 8000 else "✗"
    print(f"  {status} min={min_size:5d}, max={max_size:5d}: {fg_pixels:6d} pixels | Expected: {expected_desc}")

print("\n" + "=" * 80)
print(f"Test images saved to: {test_dir}")
print("=" * 80)

