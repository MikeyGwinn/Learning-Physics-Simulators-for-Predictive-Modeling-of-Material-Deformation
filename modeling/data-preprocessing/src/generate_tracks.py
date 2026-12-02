import yaml
import os
import sys
import subprocess
import torch

def load_config():
    with open('../config.yaml', 'r') as file:
        config = yaml.safe_load(file)

        alltracker_input_dir = config["alltracker_input_dir"]
        alltracker_dir = config["alltracker_dir"]
        tracks_output_dir = config["tracks_dir"]
        image_size = config["image_size"]
        rate = config["rate"]

        return alltracker_input_dir, alltracker_dir, tracks_output_dir, image_size, rate

def load_scenes(scene_dir):
    return [scene for scene in os.listdir(scene_dir) if os.path.isfile(os.path.join(scene_dir, scene))]

"""
Confirm CUDA device 0 is an Ampere GPU, as used by AllTracker.
Raises: RuntimeError: If CUDA is unavailable or device 0 is not Ampere.
"""
def check_ampere_gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. AllTracker requires a CUDA GPU.")

    device_name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    print(f"Using GPU: {device_name} (compute capability {capability[0]}.{capability[1]})")

    # Ampere CUDA compute capabilities are 8.0, 8.6, and 8.7.
    if capability not in {(8, 0), (8, 6), (8, 7)}:
        raise RuntimeError(f"GPU {device_name} is not an Ampere GPU.")

def main():
    check_ampere_gpu()
    alltracker_input_dir, alltracker_dir, tracks_output_dir, image_size, rate = load_config()
    os.makedirs(tracks_output_dir, exist_ok=True)

    scenes = load_scenes(alltracker_input_dir)
    print(f"Found {len(scenes)} scenes in {alltracker_input_dir}:\n{scenes}")

    for scene in scenes:
        command = [
            sys.executable,
            os.path.join(alltracker_dir, "demo.py"),
            "--mp4_path", os.path.join(alltracker_input_dir, scene),
            "--out_folder", tracks_output_dir,
            "--image_size", str(image_size),
            "--rate", str(rate),
        ]
        subprocess.run(command, check=True, cwd=alltracker_dir)

if __name__ == "__main__":
    main()

