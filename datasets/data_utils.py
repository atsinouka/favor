import json

import torch

from datasets.audiovisual_dataset import AudioVisualDataset
from datasets.mixed_dataset_sampler import MixedDatasetBatchSampler


def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        print("Warning: Empty batch after filtering None values.")
        return None
    return torch.utils.data.dataloader.default_collate(batch)


def load_list(lists_path, split):
    with open(lists_path, 'r') as f:
        return json.load(f)[split]


def load_dataloaders(config):
    return_mica_image = config.trainer == 'pretrain'
    # ----------------------- training: mixture of datasets ----------------------- #
    train_datasets, percentages = [], []
    for d in config.dataset.train:
        train_datasets.append(AudioVisualDataset(
            load_list(d.lists_path, d.split),
            image_size=config.image_size,
            segment_size=config.K,
            do_apply_augmentations=True,
            crop_scale_range=[config.train.train_scale_min, config.train.train_scale_max],
            occlusion_prob=config.dataset.occlusion_prob,
            occluders_root=config.dataset.occluders_root,
            return_mica_image=return_mica_image,
        ))
        percentages.append(d.percentage)
        print(f"[train] {d.name}: {len(train_datasets[-1])} clips, percentage {d.percentage}")

    sampler = MixedDatasetBatchSampler([len(d) for d in train_datasets], percentages,
                                       config.train.batch_size, config.train.samples_per_epoch)
    train_loader = torch.utils.data.DataLoader(torch.utils.data.ConcatDataset(train_datasets), batch_sampler=sampler,
                                               num_workers=config.train.num_workers, collate_fn=collate_fn)

    # ----------------------- validation: whole clips, no augmentation/occlusion ----------------------- #
    val_datasets = []
    for d in config.dataset.val:
        dataset = AudioVisualDataset(
            load_list(d.lists_path, d.split),
            image_size=config.image_size,
            segment_size=-1,
            do_apply_augmentations=False,
            crop_scale_range=[config.train.test_scale, config.train.test_scale],
            occlusion_prob=0.0,
            return_mica_image=return_mica_image,
        )
        if d.get('max_samples', None):
            dataset = torch.utils.data.Subset(dataset, list(range(min(d.max_samples, len(dataset)))))
        val_datasets.append(dataset)
        print(f"[val] {d.name}: {len(dataset)} clips")

    val_loader = torch.utils.data.DataLoader(torch.utils.data.ConcatDataset(val_datasets), batch_size=1,
                                             num_workers=config.train.num_workers, shuffle=False, drop_last=True,
                                             collate_fn=collate_fn)

    return train_loader, val_loader
