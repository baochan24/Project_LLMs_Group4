"""Measure cached GPT-2 on the exact continuation references used for custom LM."""
import hashlib
import json
import math
import sys
from pathlib import Path

import torch
import transformers
from torch.nn import functional as F
from transformers import StoppingCriteria, StoppingCriteriaList

from scripts.evaluate_continuations import score, corpus_bleu
from src.data import load_data, evaluation_chunks
from src.pretrained import load_pretrained
from src.utils import save_json, set_seed


class CharacterBudget(StoppingCriteria):
    def __init__(self, tokenizer, prompt_tokens, limit=64):
        self.tokenizer, self.prompt_tokens, self.limit = tokenizer, prompt_tokens, limit

    def __call__(self, input_ids, scores, **kwargs):
        text = self.tokenizer.decode(input_ids[0, self.prompt_tokens:], skip_special_tokens=True,
                                     clean_up_tokenization_spaces=False)
        return torch.tensor([len(text) >= self.limit], device=input_ids.device)


@torch.inference_mode()
def continuation(model, tokenizer, prompt, strategy, seed):
    set_seed(seed)
    inputs = tokenizer(prompt, return_tensors='pt')
    length = inputs.input_ids.shape[1]
    kwargs = dict(do_sample=strategy == 'sample', max_new_tokens=256,
                  pad_token_id=tokenizer.eos_token_id,
                  stopping_criteria=StoppingCriteriaList([CharacterBudget(tokenizer, length)]))
    if strategy == 'sample':
        kwargs.update(temperature=.8, top_k=20, top_p=.9)
    ids = model.generate(**inputs, **kwargs)[0, length:]
    text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return dict(prediction=text[:64], decoded_before_character_cut=text,
                generated_bpe_tokens=ids.tolist(),
                stopped_with_eos=bool(ids.numel() and ids[-1].item() == tokenizer.eos_token_id),
                short_output=len(text) < 64)


def run():
    torch.set_num_threads(1)
    baseline_path = Path('outputs/metrics/continuation_evaluation.json')
    baseline = json.loads(baseline_path.read_text(encoding='utf-8'))
    improved = json.loads(Path('outputs/improved/metrics/continuation_evaluation.json').read_text(encoding='utf-8'))
    data, char_tokenizer = load_data('data/processed')
    metadata = json.loads(Path('data/processed/metadata.json').read_text(encoding='utf-8'))
    assert metadata['sha256'] == baseline['dataset_sha256'] == improved['dataset_sha256']
    model, tokenizer = load_pretrained(local_files_only=True)
    config = model.config.to_dict()
    runs = []
    for old_run, new_run in zip(baseline['runs'], improved['runs']):
        assert [(s['start'], s['prompt'], s['reference']) for s in old_run['samples']] == [
            (s['start'], s['prompt'], s['reference']) for s in new_run['samples']]
        samples = []
        for index, original in enumerate(old_run['samples']):
            start = original['start']
            assert char_tokenizer.decode(data['validation'][start:start+128].tolist()) == original['prompt']
            assert char_tokenizer.decode(data['validation'][start+128:start+192].tolist()) == original['reference']
            generated = continuation(model, tokenizer, original['prompt'], old_run['strategy'], old_run['seed'])
            samples.append(dict(start=start, prompt=original['prompt'], reference=original['reference'],
                                **generated, scores=score(original['reference'], generated['prediction'])))
            if (index+1) % 10 == 0:
                print(f"GPT-2 {old_run['strategy']} seed {old_run['seed']}: {index+1}/100", flush=True)
        summary = {key: sum(s['scores'][key] for s in samples)/len(samples)
                   for key in ('exact_match_raw', 'exact_match_normalized', 'token_f1')}
        for name in ('rouge1', 'rouge2', 'rougeL'):
            summary[name] = {stat: sum(s['scores'][name][stat] for s in samples)/len(samples)
                             for stat in ('precision', 'recall', 'f1')}
        summary['corpus_bleu'] = corpus_bleu([(s['reference'], s['prediction']) for s in samples])
        summary['short_outputs'] = sum(s['short_output'] for s in samples)
        runs.append(dict(strategy=old_run['strategy'], seed=old_run['seed'],
                         temperature=old_run['temperature'], top_k=old_run['top_k'], top_p=old_run['top_p'],
                         summary=summary, samples=samples))
        print(json.dumps(dict(strategy=old_run['strategy'], seed=old_run['seed'], summary=summary)), flush=True)
        save_json('outputs/metrics/gpt2_reference_progress.json', dict(runs=runs))
    # Teacher-forced metrics use GPT-2 BPE targets, never compared directly with character PPL.
    text = char_tokenizer.decode(data['validation'].tolist())
    ids = tokenizer(text, return_tensors='pt', verbose=False).input_ids[0]
    total_nll, correct, count = 0.0, 0, 0
    with torch.inference_mode():
        for chunk_index, (inputs, targets) in enumerate(evaluation_chunks(ids, 128), 1):
            logits = model(inputs).logits
            total_nll += F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction='sum').item()
            correct += (logits.argmax(-1) == targets).sum().item()
            count += targets.numel()
            if chunk_index % 50 == 0:
                print(f'GPT-2 teacher forcing: {count}/{len(ids)-1} BPE targets', flush=True)
    teacher = dict(tokenizer='GPT-2 BPE', context_bpe_tokens=128, tokens=count, correct_tokens=correct,
                   next_token_accuracy=correct/count, loss=total_nll/count, perplexity=math.exp(total_nll/count),
                   policy='full validation text; nonoverlapping targets; reset context per 128 BPE tokens; first token excluded',
                   warning='Do not directly compare BPE accuracy/loss/PPL with custom character metrics.')
    from huggingface_hub import try_to_load_from_cache
    revision = getattr(model.config, '_commit_hash', None)
    weights = try_to_load_from_cache('openai-community/gpt2', 'model.safetensors', revision=revision)
    result = dict(model='openai-community/gpt2', parameters=sum(p.numel() for p in model.parameters()),
                  revision=revision, weights_sha256=hashlib.sha256(Path(weights).read_bytes()).hexdigest(),
                  dataset_sha256=baseline['dataset_sha256'], reference_file_sha256=hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
                  environment=dict(python=sys.version.split()[0], torch=torch.__version__, transformers=transformers.__version__, device='cpu'),
                  sample_count=100, prompt_characters=128, continuation_characters=64,
                  scoring_tokenization=baseline['scoring_tokenization'],
                  budget_policy='stop when decoded completion reaches 64 characters; slice last BPE token at character boundary; EOS allowed; hard cap 256 BPE tokens',
                  comparison_limits='same text prompts/references/character budget/scorer; different tokenizers and sampling distributions; not QA/translation benchmark; pretraining overlap unknown',
                  config=config, teacher_forced=teacher, runs=runs)
    save_json('outputs/metrics/gpt2_reference_evaluation.json', result)
    print('GPT-2 reference evaluation complete:', json.dumps(teacher), flush=True)
    return result


if __name__ == '__main__':
    run()
