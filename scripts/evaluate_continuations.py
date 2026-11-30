"""Reference-based continuation evaluation; no QA/translation claims."""
import hashlib
import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import torch

from src.data import load_data
from src.generate import generate
from src.train import load_checkpoint
from src.utils import save_json


def tokens(text):
    """Lowercase ASCII alphanumeric word tokens; no stemming/article removal."""
    return re.findall(r'[a-z0-9]+', text.lower())


def ngrams(words, n):
    return Counter(tuple(words[i:i+n]) for i in range(len(words)-n+1))


def prf(overlap, predicted, reference):
    p = overlap / predicted if predicted else 0.0
    r = overlap / reference if reference else 0.0
    return dict(precision=p, recall=r, f1=2*p*r/(p+r) if p+r else 0.0)


def lcs(a, b):
    previous = [0] * (len(b)+1)
    for left in a:
        current = [0]
        for i, right in enumerate(b):
            current.append(previous[i]+1 if left == right else max(previous[i+1], current[-1]))
        previous = current
    return previous[-1]


def score(reference, prediction):
    ref, pred = tokens(reference), tokens(prediction)
    unigram = prf(sum((Counter(ref) & Counter(pred)).values()), len(pred), len(ref))
    ref2, pred2 = ngrams(ref, 2), ngrams(pred, 2)
    return dict(exact_match_raw=float(reference == prediction),
                exact_match_normalized=float(ref == pred),
                token_f1=unigram['f1'], rouge1=unigram,
                rouge2=prf(sum((ref2 & pred2).values()), sum(pred2.values()), sum(ref2.values())),
                rougeL=prf(lcs(ref, pred), len(pred), len(ref)))


def corpus_bleu(pairs):
    matched, totals = [0]*4, [0]*4
    rlen = plen = 0
    for reference, prediction in pairs:
        ref, pred = tokens(reference), tokens(prediction)
        rlen += len(ref)
        plen += len(pred)
        for n in range(1, 5):
            a, b = ngrams(ref, n), ngrams(pred, n)
            matched[n-1] += sum((a & b).values())
            totals[n-1] += sum(b.values())
    precisions = [a/b if b else 0.0 for a, b in zip(matched, totals)]
    bp = min(1.0, math.exp(1-rlen/plen)) if plen else 0.0
    bleu4 = bp * math.exp(sum(math.log(p) for p in precisions)/4) if all(precisions) else 0.0
    return dict(bleu4=bleu4, bleu1=bp*precisions[0], brevity_penalty=bp,
                matched_ngrams=matched, total_ngrams=totals,
                reference_words=rlen, predicted_words=plen, smoothing='none', weights=[.25]*4)


def run(checkpoint='checkpoints/best.pt', output_path='outputs/metrics/continuation_evaluation.json'):
    model, tokenizer, payload = load_checkpoint(checkpoint)
    data_dir = Path(payload['config']['data_dir'])
    data, data_tok = load_data(data_dir)
    meta = json.loads((data_dir/'metadata.json').read_text(encoding='utf-8'))
    assert data_tok.to_dict() == tokenizer.to_dict()
    assert meta['sha256'] == payload['data_sha256']
    validation = data['validation']
    prompt_length, continuation_length, size = 128, 64, 100
    width = prompt_length + continuation_length
    available = len(validation)//width
    assert available >= size
    starts = [((i*(available-1))//(size-1))*width for i in range(size)]
    setups = [('greedy',42), ('sample',42), ('sample',43), ('sample',44)]
    runs = []
    for strategy, seed in setups:
        samples = []
        for number, start in enumerate(starts):
            prompt = tokenizer.decode(validation[start:start+prompt_length].tolist())
            reference = tokenizer.decode(validation[start+prompt_length:start+width].tolist())
            output = generate(model, tokenizer, prompt, max_new_tokens=continuation_length,
                              strategy=strategy, temperature=.8, top_k=20, top_p=.9, seed=seed)
            prediction = tokenizer.decode(output['generated_ids'])
            samples.append(dict(start=start, prompt=prompt, reference=reference,
                                prediction=prediction, scores=score(reference, prediction)))
            if (number+1) % 25 == 0:
                print(f'{strategy} seed {seed}: {number+1}/{size}', flush=True)
        summary = {key: sum(s['scores'][key] for s in samples)/size
                   for key in ('exact_match_raw','exact_match_normalized','token_f1')}
        for metric in ('rouge1','rouge2','rougeL'):
            summary[metric] = {stat: sum(s['scores'][metric][stat] for s in samples)/size
                               for stat in ('precision','recall','f1')}
        summary['corpus_bleu'] = corpus_bleu([(s['reference'],s['prediction']) for s in samples])
        runs.append(dict(strategy=strategy, seed=seed, temperature=.8 if strategy=='sample' else None,
                         top_k=20 if strategy=='sample' else None, top_p=.9 if strategy=='sample' else None,
                         summary=summary, samples=samples))
        print(json.dumps(dict(strategy=strategy, seed=seed, summary=summary)), flush=True)
    result = dict(checkpoint=checkpoint, step=payload['step'],
                  environment=dict(python=sys.version.split()[0], torch=torch.__version__, device='cpu'),
                  checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
                  dataset_sha256=meta['sha256'], split='validation (already used for checkpoint selection)',
                  sample_count=size, prompt_characters=prompt_length, continuation_characters=continuation_length,
                  sampling_policy='100 evenly spaced non-overlapping 192-character blocks from validation; one reference per prompt',
                  scoring_tokenization='lowercase ASCII alphanumeric regex [a-z0-9]+; no stemming; no article removal',
                  boundary_policy='score exact 64-character tails, including partial boundary words',
                  averaging='macro per sample for EM/F1/ROUGE; corpus aggregation for BLEU',
                  caveat='continuation overlap only; not QA, translation, summarization or factual accuracy', runs=runs)
    save_json(output_path, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--checkpoint', default='checkpoints/best.pt')
    parser.add_argument('--output', default='outputs/metrics/continuation_evaluation.json')
    args = parser.parse_args()
    run(args.checkpoint, args.output)
