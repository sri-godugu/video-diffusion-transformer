#!/usr/bin/env python3
import argparse
import yaml
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

import sys
sys.path.insert(0, '.')
from src.training.trainer import VideoDiTTrainer
from src.data.video_dataset import VideoDataset


def parse_args():
    parser = argparse.ArgumentParser(description='Train Video DiT')
    parser.add_argument('--config', type=str, default='configs/train_256x256.yaml')
    parser.add_argument('--data-root', type=str, default='data/')
    parser.add_argument('--metadata', type=str, default='data/metadata.json')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--local-rank', type=int, default=0)
    return parser.parse_args()



def main():
    args = parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)

    rank = int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
    world_size = config['training']['num_gpus']

    if world_size > 1:
        dist.init_process_group(backend='nccl')
        rank = dist.get_rank()

    dataset = VideoDataset(
        data_root=args.data_root,
        metadata_file=args.metadata,
        num_frames=config['data']['num_frames'],
        frame_size=config['data']['resolution'],
    )
    dataloader = DataLoader(
        dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=VideoDataset.collate_fn,
    )

    trainer = VideoDiTTrainer(config, rank=rank, world_size=world_size)
    if args.resume:
        trainer.load_checkpoint(args.resume)

    trainer.train(dataloader)


if __name__ == '__main__':
    main()
