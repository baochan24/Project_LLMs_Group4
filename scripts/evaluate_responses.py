"""Score generated responses against one reference per example."""

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from statistics import mean

from rouge_score import rouge_scorer
from sacrebleu.metrics import BLEU


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


class WordTokenizer:
    """Unicode word tokens shared by overlap F1 and ROUGE."""

    def tokenize(self, text):
        return re.findall(r"[^\W_]+", normalize(text.casefold()))


def overlap_f1(predicted, reference):
    overlap = sum((Counter(predicted) & Counter(reference)).values())
    return 2 * overlap / (len(predicted) + len(reference)) if overlap else 0.0


def read_examples(path):
    examples = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            example = json.loads(line)
            prediction = normalize(example["prediction"])
            reference = normalize(example["reference"])
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{path}:{line_number}: expected prediction and reference strings") from exc
        if not reference:
            raise ValueError(f"{path}:{line_number}: reference is empty")
        examples.append((prediction, reference))
    if not examples:
        raise ValueError(f"{path}: no examples")
    return examples


def score_responses(examples, task):
    tokenizer = WordTokenizer()
    rouge_types = ("rouge1", "rouge2", "rougeL")
    rouge = rouge_scorer.RougeScorer(rouge_types, tokenizer=tokenizer)
    metrics = {"exact_match": []}
    if task == "classification":
        metrics["accuracy"] = []
    metrics.update({key: [] for key in ("token_f1", *rouge_types)})
    for prediction, reference in examples:
        metrics["exact_match"].append(prediction == reference)
        if task == "classification":
            metrics["accuracy"].append(prediction.casefold() == reference.casefold())
        metrics["token_f1"].append(
            overlap_f1(tokenizer.tokenize(prediction), tokenizer.tokenize(reference))
        )
        for key, value in rouge.score(reference, prediction).items():
            metrics[key].append(value.fmeasure)

    predictions, references = zip(*examples)
    bleu = BLEU(tokenize="intl", smooth_method="exp", effective_order=True)
    bleu_score = bleu.corpus_score(predictions, [references])
    return {
        "task": task,
        "examples": len(examples),
        **{key: 100 * mean(values) for key, values in metrics.items()},
        "bleu": bleu_score.score,
        "bleu_signature": str(bleu.get_signature()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="JSONL with prediction and reference")
    parser.add_argument("--task", choices=("classification", "text"), required=True)
    parser.add_argument("--output", type=Path, help="Optional JSON output file")
    args = parser.parse_args()
    try:
        result = score_responses(read_examples(args.input), args.task)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
