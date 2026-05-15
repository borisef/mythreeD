"""
Test with the EXACT parameters the user reported as not working.
User had: maximum_object_size_in_pixels = 50, mimimum_object_size_in_pixels = 100
Result was: 90 foreground pixels (not filtered)
Expected: 0 pixels (impossible range: need between 100 and 50 pixels)
"""

import numpy as np
import cv2
import tempfile
import os
from play_with_segmentation import Segmentation

test_dir = tempfile.mkdtemp()

# Create simple test image
img = np.ones((512, 512), dtype=np.uint8) * 100
cv2.circle(img, (256, 256), 50, 200, -1)  # ~7854 pixels

input_image = os.path.join(test_dir, "test_object.png")
cv2.imwrite(input_image, img)

xy_coordinates_foreground_object = [
    [256, 256],
    [250, 256],
    [260, 256]
]

xy_coordinates_background = [
    [50, 50],
    [100, 100],
    [450, 450]
]

print("=" * 80)
print("TEST: User's Exact Parameters")
print("=" * 80)
print("\nUser reported that size filtering had NO EFFECT")
print("Parameters: maximum_object_size_in_pixels = 50")
print("            mimimum_object_size_in_pixels = 100")
print("Expected: 0 pixels (impossible range: need 100-50 pixels)")
print("User got: 90 pixels (was it filtering? NO)")
print()

# Object size is ~7854 pixels, which is OUTSIDE the range [100, 50]
output_file = os.path.join(test_dir, "user_test.png")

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
    maximum_object_size_in_pixels=50,
    mimimum_object_size_in_pixels=100,
)

fg_pixels = result['foreground_pixels']

print(f"Result: {fg_pixels} foreground pixels")
print()

if fg_pixels == 0:
    print("✓✓✓ SUCCESS! Size filtering NOW WORKS!")
    print("    Object size ~7854 pixels is OUTSIDE range [100, 50]")
    print("    Result correctly filtered to 0 pixels")
else:
    print(f"✗ FAILED: Got {fg_pixels} pixels instead of 0")
    print("    Size filtering still not working")

print("\n" + "=" * 80)
print("Additional Test: Valid range")
print("=" * 80)

output_file2 = os.path.join(test_dir, "user_test_valid.png")

result2 = Segmentation(
    input_frame=input_image,
    output_segmentation_file_bw=output_file2,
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
    maximum_object_size_in_pixels=50000,
    mimimum_object_size_in_pixels=100,
)

fg_pixels2 = result2['foreground_pixels']

print(f"\nNow with valid range: max=50000, min=100")
print(f"Result: {fg_pixels2} foreground pixels")

if 7000 <= fg_pixels2 <= 8000:
    print("✓ SUCCESS! Object kept in valid range")
else:
    print(f"? Unexpected result: {fg_pixels2}")

print("\n" + "=" * 80)
print(f"Test images saved to: {test_dir}")
print("=" * 80)

