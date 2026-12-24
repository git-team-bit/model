
import os
import json
import cv2
import torch
import numpy as np

from torch.utils.data import Dataset


class WorldForgeDataset(Dataset):

    """
    WorldForge Video Dataset

    Loads:
        - Warehouse videos
        - Corresponding action annotations
        - Consecutive video frames

    Returns:
        - Video frames
        - Action IDs
    """

    ACTIONS = {
        "NOOP": 0,
        "MOVE_FORWARD": 1,
        "TURN_LEFT": 2,
        "TURN_RIGHT": 3,
        "PICK_OBJECT": 4
    }

    def __init__(
        self,
        video_dir,
        action_dir,
        image_size=64,
        sequence_length=5,
        transform=None
    ):

        self.video_dir = video_dir
        self.action_dir = action_dir
        self.image_size = image_size
        self.sequence_length = sequence_length
        self.transform = transform
        self.samples = []
        self._load_dataset()

    # ----------------------------------
    # Load video and action files
    # ----------------------------------

    def _load_dataset(self):

        if not os.path.isdir(self.video_dir):
            raise FileNotFoundError(
                f"Video directory not found: {self.video_dir}"
            )

        if not os.path.isdir(self.action_dir):
            raise FileNotFoundError(
                f"Action directory not found: {self.action_dir}"
            )

        video_extensions = (".mp4", ".avi", ".mov", ".mkv")

        for filename in sorted(os.listdir(self.video_dir)):

            if not filename.lower().endswith(video_extensions):
                continue

            video_path = os.path.join(
                self.video_dir, filename
            )

            action_filename = os.path.splitext(filename)[0] + ".json"

            action_path = os.path.join(
                self.action_dir, action_filename
            )

            if not os.path.isfile(action_path):
                print(f"Skipping {filename}: action file missing")
                continue

            with open(action_path, "r", encoding="utf-8") as file:
                actions = json.load(file)

            if not isinstance(actions, list):
                raise ValueError(
                    f"Actions must be a list: {action_path}"
                )

            for action in actions:

                frame_id = action.get("frame")
                action_name = action.get("action")

                if not isinstance(frame_id, int) or frame_id < 0:
                    raise ValueError(
                        f"Invalid frame index in {action_path}"
                    )

                if action_name not in self.ACTIONS:
                    raise ValueError(
                        f"Unknown action: {action_name}"
                    )

            self.samples.append({
                "video": video_path,
                "actions": actions
            })

        if not self.samples:
            raise RuntimeError(
                "No valid video-action pairs found."
            )

    # ----------------------------------
    # Extract video frames
    # ----------------------------------

    def _read_frames(self, video_path, start_frame):

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise RuntimeError(
                f"Cannot open video: {video_path}"
            )

        frames = []

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        for _ in range(self.sequence_length):

            ret, frame = cap.read()

            if not ret:
                break

            frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )
            frame = cv2.resize(
                frame,
                (self.image_size, self.image_size)
            )
            frame = frame.astype(np.float32) / 255.0

            frame = torch.from_numpy(
                frame.transpose(2, 0, 1).copy()
            )
            if self.transform:
                frame = self.transform(frame)

            frames.append(frame)

        cap.release()

        if len(frames) != self.sequence_length:
            raise ValueError(
                f"Insufficient frames at index {start_frame} "
                f"in {video_path}"
            )

        return torch.stack(frames)

    # ----------------------------------
    # Build sequence samples
    # ----------------------------------

    def _build_index(self):

        self.index = []

        for video_index, sample in enumerate(self.samples):

            cap = cv2.VideoCapture(sample["video"])

            frame_count = int(
                cap.get(cv2.CAP_PROP_FRAME_COUNT)
            )
            cap.release()

            for start in range(
                frame_count - self.sequence_length + 1
            ):
                action_map = {
                    item["frame"]: self.ACTIONS[item["action"]]
                    for item in sample["actions"]
                }
                required_actions = range(
                    start + 1,
                    start + self.sequence_length
                )

                if all(
                    frame in action_map
                    for frame in required_actions
                ):
                    self.index.append((
                        video_index,
                        start,
                        action_map
                    ))

    # ----------------------------------
    # Dataset length
    # ----------------------------------

    def __len__(self):

        return len(self.index)

    # ----------------------------------
    # Get one training sample
    # ----------------------------------

    def __getitem__(self, idx):

        video_index, start, action_map = self.index[idx]

        sample = self.samples[video_index]

        frames = self._read_frames(
            sample["video"],
            start
        )
        actions = [
            action_map[frame]
            for frame in range(
                start + 1,
                start + self.sequence_length
            )
        ]
        actions = torch.tensor(
            actions,
            dtype=torch.long
        )
        return {
            "frames": frames,
            "actions": actions
        }
