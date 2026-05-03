import os
import json
import random
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as TF


class VideoDataset(Dataset):
    """Dataset for video-caption pairs (WebVid / InternVid style)."""

    def __init__(self, data_root, metadata_file, num_frames=16, frame_size=256,
                 fps=8, split='train'):
        self.data_root = data_root
        self.num_frames = num_frames
        self.frame_size = frame_size
        self.fps = fps
        self.split = split

        self.samples = self._load_metadata(metadata_file)
        self.transform = self._build_transform()

    def _load_metadata(self, metadata_file):
        if not os.path.exists(metadata_file):
            return self._generate_mock_metadata()
        with open(metadata_file) as f:
            return json.load(f)

    def _generate_mock_metadata(self):
        captions = [
            "A dog running through a field of flowers",
            "Ocean waves crashing on a sandy beach",
            "A timelapse of clouds moving over mountains",
            "People walking through a busy city street",
            "A cat playing with a ball of yarn",
        ]
        return [{'video_path': f'video_{i:05d}.mp4', 'caption': captions[i % len(captions)]}
                for i in range(1000)]

    def _build_transform(self):
        transforms = [
            T.Resize(self.frame_size, antialias=True),
            T.CenterCrop(self.frame_size),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
        if self.split == 'train':
            transforms.insert(1, T.RandomHorizontalFlip())
        return T.Compose(transforms)

    def _load_frames(self, video_path):
        """Load frames from video file (mocked with random tensors for demo)."""
        # In production: use decord or torchvision.io
        frames = torch.randn(self.num_frames, 3, self.frame_size, self.frame_size)
        return frames

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        video_path = os.path.join(self.data_root, sample['video_path'])
        caption = sample['caption']

        frames = self._load_frames(video_path)
        # frames: (T, C, H, W) -> normalize each frame
        frames = torch.stack([self.transform(frame) for frame in frames])
        # Convert to (C, T, H, W) for 3D convolutions
        video = frames.permute(1, 0, 2, 3)

        return {'video': video, 'caption': caption}

    @staticmethod
    def collate_fn(batch):
        videos = torch.stack([b['video'] for b in batch])
        captions = [b['caption'] for b in batch]
        return {'video': videos, 'caption': captions}


def build_dataloader(data_root, metadata_file, batch_size, num_workers=4,
                     num_frames=16, frame_size=256, split='train'):
    dataset = VideoDataset(data_root, metadata_file, num_frames=num_frames,
                           frame_size=frame_size, split=split)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == 'train'),
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=VideoDataset.collate_fn,
        drop_last=(split == 'train'),
    )
