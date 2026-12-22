import sys
from omegaconf import OmegaConf
import torch
from tqdm import tqdm
from src.favor_trainer import FavorTrainer
import os
from src.pretrain_trainer import PretrainTrainer
from datasets.data_utils import load_dataloaders


def parse_args():
    conf = OmegaConf.load(sys.argv[1])

    OmegaConf.set_struct(conf, True)

    sys.argv = [sys.argv[0]] + sys.argv[2:] # Remove the configuration file name from sys.argv

    conf.merge_with_cli()
    return conf


if __name__ == '__main__':
    # ----------------------- initialize configuration ----------------------- #
    config = parse_args()

    # ----------------------- initialize log directories ----------------------- #
    os.makedirs(config.train.log_path, exist_ok=True)
    for phase in ['train', 'val']:
        os.makedirs(os.path.join(config.train.log_path, f'{phase}_images'), exist_ok=True)
    OmegaConf.save(config, os.path.join(config.train.log_path, 'config.yaml'))

    train_loader, val_loader = load_dataloaders(config)

    if config.trainer == 'favor':
        trainer = FavorTrainer(config)
        trainer.load_pretrained_geometry(config.resume)
        trainer.load_weights(config.resume_generator, prefix='smirk_generator.')
    elif config.trainer == 'pretrain':
        trainer = PretrainTrainer(config)
        if config.resume:
            trainer.load_weights(config.resume)
    else:
        raise ValueError(f'Unknown trainer mode: {config.trainer}')
    trainer = trainer.to(config.device)

    for epoch in range(config.train.resume_epoch, config.train.num_epochs):

        # restart the learning rate schedule at each epoch
        trainer.configure_optimizers(len(train_loader))

        phases = ['train', 'val'] if epoch % config.train.validate_every_N_epochs == 0 else ['train']
        for phase in phases:
            loader = train_loader if phase == 'train' else val_loader

            for batch_idx, batch in tqdm(enumerate(loader), total=len(loader)):
                if batch is None:
                    continue
                if phase == 'val' and batch_idx % config.train.validate_every_N_samples != 0:
                    continue

                for key in batch:
                    if isinstance(batch[key], torch.Tensor):
                        batch[key] = batch[key].to(config.device)

                outputs = trainer.step(batch, batch_idx, phase=phase)

                if phase == 'val' or batch_idx % config.train.visualize_every == 0:
                    trainer.create_visualizations(outputs, f"{config.train.log_path}/{phase}_images/{epoch}_{batch_idx}.jpg")

        if epoch % config.train.save_every == 0:
            trainer.save_model(os.path.join(config.train.log_path, 'model_{}.pt'.format(epoch)))
