"""
Simple seed-based segmentation algorithm.
Uses foreground/background coordinate samples to classify pixels by intensity similarity.
"""

import cv2
import numpy as np
import os


def segment_simple(
    input_frame,
    output_segmentation_file_bw,
    previous_frame,
    previous_frame_segmentation,
    bbox,
    xy_coordinates_foreground_object,
    xy_coordinates_background,
    label,
    alg_params,
    maximum_object_size_in_pixels=1000,
    mimimum_object_size_in_pixels=5,
):
    """
    Simple seed-based segmentation using intensity similarity.

    Uses provided foreground and background coordinate samples to compute mean
    intensities, then classifies all pixels based on which seed group they're
    closer to. Applies morphological cleanup and identifies the connected component
    containing the foreground seed points - this ensures only ONE object is segmented
    (the one marked by seeds), regardless of other regions with similar intensity.

    Args:
        input_frame (str): Path to input image (will be converted to grayscale)
        output_segmentation_file_bw (str): Path where to save the binary segmentation mask
        previous_frame (str): Path to previous frame's image (unused in simple method)
        previous_frame_segmentation (str): Path to previous frame's segmentation (unused in simple method)
        bbox (list or None): [x_min, y_min, x_max, y_max] bbox, None for full image
        xy_coordinates_foreground_object (list): List of [x, y] foreground samples
        xy_coordinates_background (list): List of [x, y] background samples
        label (str): Object label (e.g., "drone") - for reference
        alg_params (dict): Algorithm parameters. Supported keys:
            - "method": "simple" (required)
            - "morphological_cleanup" (bool): Whether to apply erosion/dilation (default: True)
            - "cleanup_kernel_size" (int): Size of morphological kernel (default: 5)
            - "intensity_threshold" (float): Intensity difference threshold (default: None, uses closest mean)
        maximum_object_size_in_pixels (int): Maximum allowed object size
        mimimum_object_size_in_pixels (int): Minimum allowed object size

    Returns:
        dict: Result containing:
            - "success" (bool): Whether segmentation succeeded
            - "mask" (np.ndarray): Binary segmentation mask (0=background, 255=foreground)
            - "output_path" (str): Path where mask was saved
            - "message" (str): Status message

    Raises:
        ValueError: If input image cannot be loaded
    """

    try:
        # Load image
        img = cv2.imread(input_frame)
        if img is None:
            raise ValueError(f"Could not load image: {input_frame}")

        # Convert to grayscale (handles both 1-channel and 3-channel images)
        if len(img.shape) == 3:
            img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            img_gray = img

        # Apply bbox if provided, otherwise use full image
        x_min, y_min, x_max, y_max = 0, 0, img_gray.shape[1], img_gray.shape[0]
        if bbox and bbox != [0, 0, 0, 0]:
            x_min, y_min, x_max, y_max = bbox
            # Clamp to image bounds
            x_min = max(0, x_min)
            y_min = max(0, y_min)
            x_max = min(img_gray.shape[1], x_max)
            y_max = min(img_gray.shape[0], y_max)
            img_roi = img_gray[y_min:y_max, x_min:x_max]
            roi_offset = (x_min, y_min)
        else:
            img_roi = img_gray
            roi_offset = (0, 0)

        # Extract intensity values at foreground and background seed points
        fg_intensities = []
        for x, y in xy_coordinates_foreground_object:
            ix = x - roi_offset[0]
            iy = y - roi_offset[1]
            if 0 <= ix < img_roi.shape[1] and 0 <= iy < img_roi.shape[0]:
                fg_intensities.append(img_roi[iy, ix])

        bg_intensities = []
        for x, y in xy_coordinates_background:
            ix = x - roi_offset[0]
            iy = y - roi_offset[1]
            if 0 <= ix < img_roi.shape[1] and 0 <= iy < img_roi.shape[0]:
                bg_intensities.append(img_roi[iy, ix])

        # Compute mean intensities
        fg_mean = np.mean(fg_intensities) if fg_intensities else 128
        bg_mean = np.mean(bg_intensities) if bg_intensities else 128

        # Classify pixels: closer to fg_mean -> foreground, else background
        diff_to_fg = np.abs(img_roi.astype(float) - fg_mean)
        diff_to_bg = np.abs(img_roi.astype(float) - bg_mean)
        mask_roi = (diff_to_fg < diff_to_bg).astype(np.uint8) * 255

        # Optional: morphological cleanup
        apply_cleanup = alg_params.get("morphological_cleanup", True)
        if apply_cleanup:
            kernel_size = alg_params.get("cleanup_kernel_size", 5)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            # Closing to fill small holes
            mask_roi = cv2.morphologyEx(mask_roi, cv2.MORPH_CLOSE, kernel)
            # Opening to remove small noise
            mask_roi = cv2.morphologyEx(mask_roi, cv2.MORPH_OPEN, kernel)

        # Identify connected components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            mask_roi, connectivity=8
        )

        # CRUCIAL: Find which connected component contains the foreground seed points
        # This ensures we keep the object we actually seeded, not other regions with similar intensity
        seed_component_ids = set()
        for x, y in xy_coordinates_foreground_object:
            ix = x - roi_offset[0]
            iy = y - roi_offset[1]
            if 0 <= ix < labels.shape[1] and 0 <= iy < labels.shape[0]:
                component_id = labels[iy, ix]
                if component_id > 0:  # 0 is background
                    seed_component_ids.add(component_id)

        # Filter all components (both seeded and non-seeded) by size
        # For seeded components: size filtering acts as a safety check
        # For non-seeded components: size filtering helps reject false positives
        for label_id in range(1, num_labels):  # skip background (label 0)
            area = stats[label_id, cv2.CC_STAT_AREA]

            # Check if this component is a seeded one
            is_seeded = label_id in seed_component_ids

            # Apply size filtering
            should_remove = area < mimimum_object_size_in_pixels or area > maximum_object_size_in_pixels

            # Remove if fails size check
            if should_remove:
                mask_roi[labels == label_id] = 0
            # Keep if seeded and passes size check
            elif is_seeded:
                mask_roi[labels == label_id] = 255
            # Remove if NOT seeded (even if passes size check)
            else:
                mask_roi[labels == label_id] = 0

        # Restore to full image size if bbox was used
        if bbox and bbox != [0, 0, 0, 0]:
            mask_full = np.zeros_like(img_gray)
            mask_full[y_min:y_max, x_min:x_max] = mask_roi
            mask_final = mask_full
        else:
            mask_final = mask_roi

        # Create output directory if it doesn't exist
        output_dir = os.path.dirname(output_segmentation_file_bw)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        # Save segmentation mask
        cv2.imwrite(output_segmentation_file_bw, mask_final)

        # Count foreground pixels
        fg_pixels = np.sum(mask_final > 0)

        # Check if segmentation was successful (must have foreground pixels)
        if fg_pixels == 0:
            return {
                "success": False,
                "mask": mask_final,
                "output_path": output_segmentation_file_bw,
                "fg_mean_intensity": float(fg_mean),
                "bg_mean_intensity": float(bg_mean),
                "foreground_pixels": int(fg_pixels),
                "message": f"Segmentation failed: No foreground pixels found. FG: {fg_mean:.1f}, BG: {bg_mean:.1f}"
            }

        return {
            "success": True,
            "mask": mask_final,
            "output_path": output_segmentation_file_bw,
            "fg_mean_intensity": float(fg_mean),
            "bg_mean_intensity": float(bg_mean),
            "foreground_pixels": int(fg_pixels),
            "message": f"Segmentation successful. FG: {fg_mean:.1f}, BG: {bg_mean:.1f}, FG pixels: {fg_pixels}"
        }

    except Exception as e:
        return {
            "success": False,
            "mask": None,
            "output_path": None,
            "message": f"Segmentation failed: {str(e)}"
        }

