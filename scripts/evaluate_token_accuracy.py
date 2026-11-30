"""Measure next-character accuracy using the project's existing validation policy."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from src.data import evaluation_chunks, load_data
from src.train import load_checkpoint
from src.utils import save_json


def run(checkpoint='checkpoints/best.pt', max_tokens=4096):
    model, tokenizer, payload = load_checkpoint(checkpoint)
    data_dir = Path(payload['config']['data_dir'])
    data, data_tokenizer = load_data(data_dir)
    metadata = json.loads((data_dir / 'metadata.json').read_text(encoding='utf-8'))
    if metadata['sha256'] != payload['data_sha256']:
        raise ValueError('Dataset checksum mismatch')
    if tokenizer.to_dict() != data_tokenizer.to_dict():
        raise ValueError('Tokenizer mismatch')
    model.eval()
    total_nll, correct, count = 0.0, 0, 0
    with torch.inference_mode():
        for inputs, targets in evaluation_chunks(data['validation'], model.cfg['context_length'], max_tokens):
            logits = model(inputs)
            total_nll += F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction='sum').item()
            correct += (logits.argmax(-1) == targets).sum().item()
            count += targets.numel()
    loss = total_nll / count
    return dict(checkpoint=checkpoint, checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
                step=payload['step'], split='validation', max_tokens=max_tokens,
                context_length=model.cfg['context_length'], tokens=count, correct_tokens=correct,
                next_token_accuracy=correct / count, loss=loss, perplexity=math.exp(loss),
                dataset_sha256=metadata['sha256'], tokenizer='character', device='cpu',
                policy='sequential nonoverlapping targets; context reset per chunk; first split token excluded',
                torch_version=torch.__version__)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--checkpoint', default='checkpoints/best.pt')
    parser.add_argument('--max-tokens', type=int, default=4096)
    parser.add_argument('--output', default='outputs/metrics/token_accuracy.json')
    args = parser.parse_args()
    result = run(args.checkpoint, args.max_tokens)
    save_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
