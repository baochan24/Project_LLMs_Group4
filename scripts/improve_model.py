"""Continue training in isolated directories, preserving the original baseline."""
import argparse
import copy
import hashlib
from pathlib import Path

import torch

from src.train import train
from src.utils import save_json


def run(steps=5000):
    source = Path('checkpoints/latest.pt')
    destination = Path('checkpoints/improved')
    output = Path('outputs/improved')
    if (destination / 'latest.pt').exists():
        raise FileExistsError('Improved run already exists. Resume explicitly rather than overwrite.')
    payload = torch.load(source, map_location='cpu', weights_only=True)
    config = copy.deepcopy(payload['config'])
    config['checkpoint_dir'] = destination.as_posix()
    config['output_dir'] = output.as_posix()
    # Only relocate experiment paths, including the saved best snapshot.
    payload['config'] = copy.deepcopy(config)
    if payload.get('best_checkpoint') is not None:
        payload['best_checkpoint']['config'] = copy.deepcopy(config)
    destination.mkdir(parents=True, exist_ok=True)
    resume = destination / 'resume_source.pt'
    torch.save(payload, resume)
    save_json(output / 'provenance.json', dict(source=str(source), source_step=payload['step'],
              source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), target_steps=steps,
              note='Same architecture, data and optimizer state; only output/checkpoint paths relocated.'))
    save_json('configs/improved.json', config)
    print(f'Continue step {payload["step"]} -> {steps}; baseline preserved.', flush=True)
    return train(config, str(resume), steps)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--steps', type=int, default=5000)
    args = parser.parse_args()
    print(run(args.steps), flush=True)
