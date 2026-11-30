"""Analytic cases for the standalone continuation scorer."""
import math
from scripts.evaluate_continuations import corpus_bleu, lcs, score


def test_identical_and_disjoint():
    text = 'one two three four five'
    same = score(text, text)
    assert same['exact_match_raw'] == same['token_f1'] == same['rougeL']['f1'] == 1
    assert math.isclose(corpus_bleu([(text, text)])['bleu4'], 1)
    different = score(text, 'six seven eight nine ten')
    assert different['token_f1'] == different['rouge2']['f1'] == 0
    assert corpus_bleu([(text, 'six seven eight nine ten')])['bleu4'] == 0


def test_duplicates_partial_and_order():
    assert math.isclose(score('cat cat dog', 'cat dog')['token_f1'], .8)
    assert score('a b c', 'c b a')['token_f1'] == 1
    assert math.isclose(score('a b c', 'c b a')['rougeL']['f1'], 1/3)
    assert lcs(['a','x','b'], ['a','b']) == 2
    assert score('CAT!', 'cat')['exact_match_raw'] == 0
    assert score('CAT!', 'cat')['exact_match_normalized'] == 1


def test_corpus_bleu_brevity_and_clipping():
    result = corpus_bleu([('a b c d e f g h', 'a b c d')])
    assert math.isclose(result['bleu4'], math.exp(-1))
    clipped = corpus_bleu([('a b c d', 'a a a a')])
    assert clipped['matched_ngrams'][0] == 1
    assert clipped['bleu4'] == 0
