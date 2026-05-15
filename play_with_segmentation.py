
#all segmentation algorithms are in segmentation_algorithms folder
from segmentation_algorithms import segment_simple

#input image grayscale with 3 or 1 channels , with one object, correct segmentation should be one connected component
input_frame = "/home/borisef/data/drones_seg_images/20220121_131123_IR_H264/frame_0057.png"

# where to put result (black is backgound , white is object)
output_segmentation_file_bw = "/home/borisef/data/drones_seg_images/20220121_131123_IR_H264/segmentation/frame_0057.png"

# image of previous frame (may be None)
previous_frame = '/home/borisef/data/drones_seg_images/20220121_131123_IR_H264/frame_0056.png'

#segmentation output of previous frame (may be None)
previous_frame_segmentation  = '"/home/borisef/data/drones_seg_images/20220121_131123_IR_H264/segmentation/frame_0056.png"'

# bbox (if None it should be replaced by full image)
bbox = [0,0,512,512]

# list of SAMPLE of xy coordinates of foreground object (may be empty list)
xy_coordinates_foreground_object=[
    [229,183],
    [234,182],
    [236,186]]

# list of SAMPLE of xy coordinates of background (may be empty list)
xy_coordinates_background=[
    [223,176],
    [222,176],
    [223,175]]

#maximum_object_size_in_pixels (can be used by AI to filter out small objects that are not drones, or to filter out large objects that are not drones)
maximum_object_size_in_pixels = 2000

mimimum_object_size_in_pixels = 9

label = "drone"

#segmentation algorithm method and relevnat parameter, to be developed in the future, for now it is just a placeholder
#
alg_params = {"method":"simple", "param1": "any value"}

def Segmentation(
        input_frame,
        output_segmentation_file_bw,
        previous_frame,
        previous_frame_segmentation,
        bbox,
        xy_coordinates_foreground_object,
        xy_coordinates_background,
        alg_params,
        label = "drone",
        maximum_object_size_in_pixels=1000,
        mimimum_object_size_in_pixels = 5,
):
    # Main segmentation dispatcher function
    # Dispatches to the appropriate segmentation algorithm based on alg_params["method"]

    method = alg_params.get("method", "simple")

    if method == "simple":
        # Simple intensity-based seed segmentation
        return segment_simple(
            input_frame=input_frame,
            output_segmentation_file_bw=output_segmentation_file_bw,
            previous_frame=previous_frame,
            previous_frame_segmentation=previous_frame_segmentation,
            bbox=bbox,
            xy_coordinates_foreground_object=xy_coordinates_foreground_object,
            xy_coordinates_background=xy_coordinates_background,
            label=label,
            alg_params=alg_params,
            maximum_object_size_in_pixels=maximum_object_size_in_pixels,
            mimimum_object_size_in_pixels=mimimum_object_size_in_pixels,
        )
    else:
        return {
            "success": False,
            "mask": None,
            "output_path": None,
            "message": f"Unknown segmentation method: {method}"
        }

if __name__ == "__main__":

    #TODO: run segmentation algorithms

    result = Segmentation(
        input_frame=input_frame,
        output_segmentation_file_bw=output_segmentation_file_bw,
        previous_frame=previous_frame,
        previous_frame_segmentation=previous_frame_segmentation,
        bbox=bbox,
        xy_coordinates_foreground_object=xy_coordinates_foreground_object,
        xy_coordinates_background=xy_coordinates_background,
        alg_params=alg_params,
        label=label,
        maximum_object_size_in_pixels=maximum_object_size_in_pixels,
        mimimum_object_size_in_pixels=mimimum_object_size_in_pixels,
    )

    print(f"Segmentation Status: {result['message']}")
    if result['success']:
        print(f"Output saved to: {result['output_path']}")
        if 'fg_mean_intensity' in result:
            print(f"Foreground mean intensity: {result['fg_mean_intensity']:.1f}")
            print(f"Background mean intensity: {result['bg_mean_intensity']:.1f}")
            print(f"Foreground pixels: {result['foreground_pixels']}")
    else:
        print(f"Error: {result['message']}")

