"""
Convert raw TIFF frame sequences into MP4 files for AllTracker.

The script reads paths and exclusion settings from ../config.yaml relative to
the current working directory. It expects <raw_data_dir>/<sample>/Raw Videos/
to contain TIFF frames whose filenames include a source ID and frame ID.
It writes one MP4 for each valid sample at:
<alltracker_input_dir>/<scenario>/<sample>.mp4
"""

import yaml
import os
import cv2

"""
Load configuration values.
Inputs: Reads ../config.yaml from the current working directory.
Outputs: tuple: raw_data_dir (str), alltracker_input_dir (str),
         excluded_ranges (dict), scenario (str).
"""
def load_config():
    with open('../config.yaml', 'r') as file:
        config = yaml.safe_load(file)

        raw_data_dir = config["raw_data_dir"]
        alltracker_input_dir = config["alltracker_input_dir"]
        excluded_ranges = config["excluded_ranges"]
        scenario = config["scenario"]

        return raw_data_dir, alltracker_input_dir, excluded_ranges, scenario

"""
Write a sorted list of TIFF frames to an MP4 video.
Inputs: frames (list[str]): Paths to input TIFF frames, in output order.
        output_path (str): Destination MP4 path.
        fps (int): Output frame rate; defaults to 5.
"""
def reconstruct_video(frames, output_path, fps=5):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    first_frame = cv2.imread(frames[0])
    height, width = first_frame.shape[:2]
    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create video: {output_path}")
    for frame in frames:
        writer.write(cv2.imread(frame))
    writer.release()

"""
Helper to expand inclusive source/frame ranges into frame-ID strings.
Inputs: scene_ranges (dict): Mapping source IDs to lists of [start, end] ranges.
Outputs: dict: Source ID to list of five-digit frame-ID strings.
"""
def expand_excluded_ranges(scene_ranges):
    expanded_ranges = {}
    for name, ranges in scene_ranges.items():
        expanded_ranges[f"{int(name):03d}"] = [
            f"{frame:05d}"
            for start, end in ranges
            for frame in range(int(start), int(end) + 1)
        ]
    return expanded_ranges

"""
Process raw TIFF samples and create AllTracker-ready MP4 files.
Inputs: raw_data_dir (str): Root directory containing sample folders.
        alltracker_input_dir (str): Root directory for generated MP4s.
        excluded_ranges (dict): Per-sample source/frame ranges to omit.
        scenario (str): Scenario subdirectory name used in the output path.
Outputs: None. Creates <alltracker_input_dir>/<scenario>/<sample>.mp4 for samples with at least one valid TIFF frame.
"""
def parse_graphite_samples(raw_data_dir, alltracker_input_dir, excluded_ranges, scenario):
    os.makedirs(alltracker_input_dir, exist_ok=True)
    samples = [
        sample for sample in os.listdir(raw_data_dir)
        if os.path.isdir(os.path.join(raw_data_dir, sample))
    ]

    for scene in samples:
        print(f"Processing sample {scene}...")
        raw_video_dir = os.path.join(raw_data_dir, scene, "Raw Videos")
        if os.path.isdir(raw_video_dir):
            expanded_excluded_ranges = expand_excluded_ranges(excluded_ranges.get(scene, {}))
            frames = sorted(
                os.path.join(raw_video_dir, f) for f in os.listdir(raw_video_dir)
                if f.lower().endswith(".tif")
                and os.path.isfile(os.path.join(raw_video_dir, f))
                and not any(
                    f"{source_id} -" in f and f" - {frame_id}.tif" in f
                    for source_id, frame_ids in expanded_excluded_ranges.items()
                    for frame_id in frame_ids
                )
            )
            if frames:
                output_path = os.path.join(alltracker_input_dir, scenario, f"{scene}.mp4")
                reconstruct_video(frames, output_path)
                print(f"Wrote {output_path}")
            else:
                print(f"No valid frames found for sample {scene}. Skipping.")


def main():
    raw_data_dir, alltracker_input_dir, excluded_ranges, scenario = load_config()
    print(f"Extracting samples from: {raw_data_dir}")

    parse_graphite_samples(raw_data_dir, alltracker_input_dir, excluded_ranges, scenario)

if __name__ == "__main__":
    main()
