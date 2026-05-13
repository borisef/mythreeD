import cv2
import os
import json

# Load template
template_path = "/home/borisef/projects/pytorch3D/templates/template.json"
with open(template_path, 'r') as f:
    template = json.load(f)

input_videos = [
    {'infile': '/home/borisef/data/drones_seg/20220121_131123_IR_H264.MOV',
     'out_size_HW':[512,512], 'rgb2gray': True, 'out_channels': 3,
     'target_fps': 10, 'output_folder': '/home/borisef/data/drones_seg_images/20220121_131123_IR_H264',
     'out_image_ext': 'png', "skip_first_frames": 10, "skip_last_frames": 10, "category_id": 1},

    {'infile': '/home/borisef/data/drones_seg/V_HELICOPTER_020.mp4',
     'out_size_HW': [512, 512], 'rgb2gray': True, 'out_channels': 3,
     'target_fps': 10, 'output_folder': '/home/borisef/data/drones_seg_images/V_HELICOPTER_020',
     'out_image_ext': 'png', "category_id": 1},
    {'infile': '/home/borisef/data/drones_seg/20190614_133207_IR_H264.MOV',
     'out_size_HW': [512, 512], 'rgb2gray': True, 'out_channels': 3,
     'target_fps': 10, 'output_folder': '/home/borisef/data/drones_seg_images/20190614_133207_IR_H264',
     'out_image_ext': 'png', "category_id": 1, "skip_first_frames":100},
    {'infile': '/home/borisef/data/drones_seg/20220121_131226_IR_H264.MOV',
     'out_size_HW': [512, 512], 'rgb2gray': True, 'out_channels': 3,
     'target_fps': 10, 'output_folder': '/home/borisef/data/drones_seg_images/20220121_131226_IR_H264',
     'out_image_ext': 'png', "category_id": 1},
    {'infile': '/home/borisef/data/drones_seg/9e3ae6f2-66fa53f7.mp4',
     'out_size_HW': [512, 512], 'rgb2gray': True, 'out_channels': 3,
     'target_fps': 10, 'output_folder': '/home/borisef/data/drones_seg_images/9e3ae6f2-66fa53f7',
     'out_image_ext': 'png', "category_id": 1},
    {'infile': '/home/borisef/data/drones_seg/IR_DRONE_001.mp4',
     'out_size_HW': [512, 512], 'rgb2gray': True, 'out_channels': 3,
     'target_fps': 10, 'output_folder': '/home/borisef/data/drones_seg_images/IR_DRONE_001',
     'out_image_ext': 'png', "category_id": 1},
    {'infile': '/home/borisef/data/drones_seg/IR_DRONE_002.mp4',
     'out_size_HW': [512, 512], 'rgb2gray': True, 'out_channels': 3,
     'target_fps': 10, 'output_folder': '/home/borisef/data/drones_seg_images/IR_DRONE_002',
     'out_image_ext': 'png', "category_id": 1},
    {'infile': '/home/borisef/data/drones_seg/IR_DRONE_007.mp4',
     'out_size_HW': [512, 512], 'rgb2gray': True, 'out_channels': 3,
     'target_fps': 10, 'output_folder': '/home/borisef/data/drones_seg_images/IR_DRONE_007',
     'out_image_ext': 'png', "category_id": 1},
    {'infile': '/home/borisef/data/drones_seg/IR_DRONE_024.mp4',
     'out_size_HW': [512, 512], 'rgb2gray': True, 'out_channels': 3,
     'target_fps': 10, 'output_folder': '/home/borisef/data/drones_seg_images/IR_DRONE_024',
     'out_image_ext': 'png', "category_id": 1},
    {'infile': '/home/borisef/data/drones_seg/IR_DRONE_094.mp4',
     'out_size_HW': [512, 512], 'rgb2gray': True, 'out_channels': 3,
     'target_fps': 10, 'output_folder': '/home/borisef/data/drones_seg_images/IR_DRONE_094',
     'out_image_ext': 'png', "category_id": 1},
    {'infile': '/home/borisef/data/drones_seg/IR_DRONE_140.mp4',
     'out_size_HW': [512, 512], 'rgb2gray': True, 'out_channels': 3,
     'target_fps': 10, 'output_folder': '/home/borisef/data/drones_seg_images/IR_DRONE_140',
     'out_image_ext': 'png', "category_id": 1},
    {'infile': '/home/borisef/data/drones_seg/IR_HELICOPTER_039.mp4',
     'out_size_HW': [512, 512], 'rgb2gray': True, 'out_channels': 3,
     'target_fps': 10, 'output_folder': '/home/borisef/data/drones_seg_images/IR_HELICOPTER_039',
     'out_image_ext': 'png', "category_id": 1},
    {'infile': '/home/borisef/data/drones_seg/IR_HELICOPTER_054.mp4',
     'out_size_HW': [512, 512], 'rgb2gray': True, 'out_channels': 3,
     'target_fps': 10, 'output_folder': '/home/borisef/data/drones_seg_images/IR_HELICOPTER_054',
     'out_image_ext': 'png', "category_id": 1},
    {'infile': '/home/borisef/data/drones_seg/V_DRONE_023.mp4',
     'out_size_HW': [512, 512], 'rgb2gray': True, 'out_channels': 3,
     'target_fps': 10, 'output_folder': '/home/borisef/data/drones_seg_images/V_DRONE_023',
     'out_image_ext': 'png', "category_id": 1},
    {'infile': '/home/borisef/data/drones_seg/pexels-dan-dan-10393579.mp4',
     'out_size_HW': [512, 512], 'rgb2gray': True, 'out_channels': 3,
     'target_fps': 10, 'output_folder': '/home/borisef/data/drones_seg_images/pexels-dan-dan-10393579',
     'out_image_ext': 'png', "category_id": 1},
    {'infile': '/home/borisef/data/drones_seg/V_HELICOPTER_039.mp4',
     'out_size_HW': [512, 512], 'rgb2gray': True, 'out_channels': 3,
     'target_fps': 10, 'output_folder': '/home/borisef/data/drones_seg_images/V_HELICOPTER_039',
     'out_image_ext': 'png', "category_id": 1}
]

def video2frames(video_dict):
    infile = video_dict['infile']
    out_size_HW = video_dict['out_size_HW']
    rgb2gray = video_dict['rgb2gray']
    out_channels = video_dict['out_channels']
    target_fps = video_dict['target_fps']
    output_folder = video_dict['output_folder']
    out_image_ext = video_dict['out_image_ext']
    skip_first_frames = video_dict.get('skip_first_frames', 0)
    skip_last_frames = video_dict.get('skip_last_frames', 0)

    # Create output folder if not exists
    os.makedirs(output_folder, exist_ok=True)

    # Open video
    cap = cv2.VideoCapture(infile)
    if not cap.isOpened():
        print(f"Error opening video {infile}")
        return [], out_size_HW

    original_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Calculate step
    step = max(1, int(original_fps / target_fps))

    # Calculate frames to skip at the end
    skip_last_frames_adjusted = int(skip_last_frames * original_fps / target_fps)

    frame_idx = 0
    saved_idx = 0
    images = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Check if we should skip this frame due to skip_first_frames or skip_last_frames
        if frame_idx < skip_first_frames or frame_idx >= (frame_count - skip_last_frames_adjusted):
            frame_idx += 1
            continue

        if frame_idx % step == 0:
            # Process frame
            # Resize
            frame = cv2.resize(frame, (out_size_HW[1], out_size_HW[0]))  # cv2.resize takes (width, height)

            if rgb2gray:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if out_channels == 3:
                    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

            # Save
            filename = f"frame_{saved_idx:04d}.{out_image_ext}"
            out_path = os.path.join(output_folder, filename)
            cv2.imwrite(out_path, frame)

            # Create image entry
            image_entry = {
                "file_name": filename,
                "height": out_size_HW[0],
                "width": out_size_HW[1],
                "id": saved_idx
            }
            images.append(image_entry)

            saved_idx += 1

        frame_idx += 1

    cap.release()
    print(f"Processed {saved_idx} frames for {infile}")
    return images, out_size_HW

def create_init_json_per_folder(images, out_size_HW, category_id, output_folder):
    annotations = []
    for img in images:
        annotation_entry = {
            "segmentation": [],
            "num_keypoints": 0,
            "area": 0,
            "iscrowd": 0,
            "keypoints": [],
            "image_id": img["id"],
            "bbox": [0, 0, out_size_HW[1], out_size_HW[0]],
            "category_id": category_id,
            "id": img["id"]
        }
        annotations.append(annotation_entry)

    coco_data = {
        "info": template["info"],
        "images": images,
        "annotations": annotations,
        "categories": template["categories"]
    }

    # Write init_data.json
    json_path = os.path.join(output_folder, "init_data.json")
    with open(json_path, 'w') as f:
        json.dump(coco_data, f, indent=2)

    print(f"Created init_data.json at {json_path}")

if __name__ == "__main__":
    for video_dict in input_videos:
        images, out_size_HW = video2frames(video_dict)
        category_id = video_dict.get('category_id', 0)
        output_folder = video_dict['output_folder']
        create_init_json_per_folder(images, out_size_HW, category_id, output_folder)
