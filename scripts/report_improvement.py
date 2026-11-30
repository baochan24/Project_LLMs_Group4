"""Record actual baseline/improved metrics without changing earlier measurements."""
import csv
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def number(value, places=4):
    return f'{value:.{places}f}'.replace('.', ',')


def run():
    baseline = read('outputs/metrics/continuation_evaluation.json')
    improved = read('outputs/improved/metrics/continuation_evaluation.json')
    old_accuracy = read('outputs/metrics/token_accuracy_full_validation.json')
    new_accuracy = read('outputs/improved/metrics/token_accuracy_full_validation.json')
    assert baseline['checkpoint_sha256'] == old_accuracy['checkpoint_sha256']
    assert improved['checkpoint_sha256'] == new_accuracy['checkpoint_sha256']
    assert baseline['dataset_sha256'] == improved['dataset_sha256']
    assert old_accuracy['tokens'] == new_accuracy['tokens'] == 111539
    assert baseline['scoring_tokenization'] == improved['scoring_tokenization']
    assert len(baseline['runs']) == len(improved['runs']) == 4
    for left, right in zip(baseline['runs'], improved['runs']):
        assert len(left['samples']) == len(right['samples']) == 100
        for key in ('strategy', 'seed', 'temperature', 'top_k', 'top_p'):
            assert left[key] == right[key]
        assert [(s['start'], s['prompt'], s['reference']) for s in left['samples']] == [
            (s['start'], s['prompt'], s['reference']) for s in right['samples']]
    with Path('outputs/improved/metrics/training.csv').open() as f:
        history = list(csv.DictReader(f))
    best = min(history, key=lambda row: float(row['validation_loss']))
    assert int(best['step']) == improved['step']
    compact = dict(baseline_checkpoint=baseline['checkpoint_sha256'],
                   improved_checkpoint=improved['checkpoint_sha256'],
                   baseline_accuracy=old_accuracy, improved_accuracy=new_accuracy,
                   improved_training_history=history, runs=[], horizon_exact_match=[])
    section = '''## 7.7. Cải thiện model bằng huấn luyện bổ sung và đánh giá trước/sau [TN]

### 7.7.1. Thiết kế cải thiện

Giữ nguyên mô hình **421.632 tham số**, tokenizer, dữ liệu train/validation, batch size 8, context 128 và learning rate 0,0003. Tiếp tục từ `checkpoints/latest.pt` ở step 1.000 đến tổng **5.000 optimizer steps**, giữ optimizer state và RNG khi resume. Không đưa tham chiếu của bộ đánh giá vào dữ liệu train và không tối ưu trực tiếp F1/BLEU/ROUGE. Đây là một lượt train tiếp với seed 42, không phải thí nghiệm nhiều seed huấn luyện.

Lượt cải thiện dùng thư mục riêng `checkpoints/improved/` và `outputs/improved/`. Các checkpoint và output baseline được giữ nguyên. Chọn checkpoint mới theo validation loss nhỏ nhất trên 4.096 target đầu, đúng tiêu chí cũ; không chọn theo điểm overlap của 100 prompt.

'''
    section += f"Checkpoint được chọn ở **step {improved['step']}**, validation loss trên 4.096 target là **{number(float(best['validation_loss']),6)}**, PPL **{number(float(best['validation_ppl']),6)}**.\n\n"
    section += '''### 7.7.2. Kết quả dự đoán token trên toàn validation

Hai model đều chấm đúng 111.539 target bằng cùng chunk policy. Accuracy trong bảng là **next-character accuracy**, không phải answer-level accuracy.

| Chỉ số | Baseline — step 900 | Sau huấn luyện bổ sung |
|---|---:|---:|
'''
    for title, key, multiplier in [('Loss', 'loss', 1), ('Perplexity', 'perplexity', 1),
                                    ('Next-token accuracy (%)', 'next_token_accuracy', 100)]:
        section += f'| {title} | {number(old_accuracy[key]*multiplier,6)} | {number(new_accuracy[key]*multiplier,6)} |\n'
    section += f"| Target dự đoán đúng | {old_accuracy['correct_tokens']} / 111539 | {new_accuracy['correct_tokens']} / 111539 |\n\n"
    delta = (new_accuracy['next_token_accuracy']-old_accuracy['next_token_accuracy'])*100
    section += f"Accuracy thay đổi **{number(delta)} điểm phần trăm**. Loss thay đổi từ {number(old_accuracy['loss'])} sang {number(new_accuracy['loss'])}; đây là kết quả đo, không phải quy đổi từ chỉ số khác.\n\n"
    section += '''### 7.7.3. Kết quả viết tiếp tham chiếu trước/sau

Giữ nguyên **100 prompt, vị trí mẫu, tham chiếu, 64 ký tự sinh, tokenization, công thức chấm và bốn cấu hình** ở mục 7.6. Bảng dùng thang **0–100**; ROUGE báo F1; BLEU-4 là corpus BLEU không smoothing. Mỗi dòng gồm 100 mẫu.

| Cấu hình | Model | EM raw | EM normalized | Token F1 | BLEU-4 | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---:|---:|---:|---:|---:|---:|---:|
'''
    for old, new in zip(baseline['runs'], improved['runs']):
        label = f"{old['strategy']} / seed {old['seed']}"
        compact['runs'].append(dict(strategy=old['strategy'], seed=old['seed'],
                                    baseline=old['summary'], improved=new['summary']))
        for title, entry in [('Baseline', old), ('Cải thiện', new)]:
            s = entry['summary']
            scores = [s['exact_match_raw'], s['exact_match_normalized'], s['token_f1'],
                      s['corpus_bleu']['bleu4'], s['rouge1']['f1'], s['rouge2']['f1'], s['rougeL']['f1']]
            section += f'| {label} | {title} | ' + ' | '.join(number(v*100) for v in scores) + ' |\n'
    for title, result in [('Baseline', baseline), ('Cải thiện', improved)]:
        scores = []
        for entry in result['runs'][1:]:
            s = entry['summary']
            scores.append([s['exact_match_raw'], s['exact_match_normalized'], s['token_f1'],
                           s['corpus_bleu']['bleu4'], s['rouge1']['f1'], s['rouge2']['f1'], s['rougeL']['f1']])
        averages = [sum(values)/len(values) for values in zip(*scores)]
        compact.setdefault('sampling_mean', {})[title] = averages
        section += f'| Sampling — trung bình 3 seed | {title} | ' + ' | '.join(number(v*100) for v in averages) + ' |\n'
    section += '\nDòng trung bình sampling lấy trung bình điểm của ba seed; BLEU ở dòng này là trung bình ba corpus BLEU, không phải BLEU tính gộp trên 300 mẫu. Token F1 và ROUGE-1 trùng nhau do cùng quy tắc tokenization và tổng hợp.\n'
    section += '\n**Chi tiết BLEU sau cải thiện:**\n\n| Cấu hình | BLEU-1 (0–100) | N-gram trùng bậc 1 / 2 / 3 / 4 | Brevity penalty |\n|---|---:|---|---:|\n'
    for entry in improved['runs']:
        bleu = entry['summary']['corpus_bleu']
        section += f"| {entry['strategy']} / seed {entry['seed']} | {number(bleu['bleu1']*100)} | " + ' / '.join(str(v) for v in bleu['matched_ngrams']) + f" | {number(bleu['brevity_penalty'])} |\n"
    section += '''
### 7.7.4. EM theo độ dài phần tiếp nối — phân tích bổ sung

Để quan sát ảnh hưởng độ dài, lấy tiền tố 1, 4, 8, 16 hoặc 64 ký tự của **chính các đoạn greedy đã sinh**, so nguyên văn với tiền tố tham chiếu. Không sinh lại, không thay prompt, không thay thế EM 64 ký tự trong bảng chính. Điểm này đo tái tạo tiền tố ký tự, không phải EM của benchmark hỏi đáp.

| Số ký tự tiếp nối được so khớp | Baseline EM (%) | Sau cải thiện EM (%) |
|---|---:|---:|
'''
    for length in (1, 4, 8, 16, 64):
        counts = [sum(s['prediction'][:length] == s['reference'][:length] for s in result['runs'][0]['samples'])
                  for result in (baseline, improved)]
        compact['horizon_exact_match'].append(dict(characters=length, baseline_correct=counts[0], improved_correct=counts[1], total=100))
        section += f'| {length} | {number(counts[0])} | {number(counts[1])} |\n'
    section += '\n**Ví dụ định tính:** lấy cố định ba mẫu đầu trong thứ tự đánh giá greedy, không chọn theo điểm. Prompt chỉ hiển thị 80 ký tự cuối để dễ đọc; model thực tế nhận đủ 128 ký tự.\n\n'
    for index in range(3):
        old = baseline['runs'][0]['samples'][index]
        new = improved['runs'][0]['samples'][index]
        section += f"**Mẫu {index+1} — vị trí validation {old['start']}**\n\n"
        for label, text in [('Prompt (80 ký tự cuối)', old['prompt'][-80:]),
                            ('Tham chiếu', old['reference']),
                            ('Baseline greedy', old['prediction']),
                            ('Sau cải thiện greedy', new['prediction'])]:
            section += f'{label}:\n\n~~~text\n{text}\n~~~\n\n'
    section += '''
### 7.7.5. Phạm vi kết luận và tái lập

Việc train thêm có thể cải thiện một số chỉ số mà không cải thiện tất cả chiến lược hoặc seed. Các điểm 0 còn lại là kết quả thật, không thay bằng epsilon hoặc đổi công thức để làm điểm tăng. Không suy diễn điểm trùng với một tham chiếu thành chất lượng ngữ nghĩa hay khả năng làm theo chỉ dẫn. Mô hình vẫn là LM nhỏ viết tiếp Tiny Shakespeare.

Validation đã tham gia chọn checkpoint ở cả hai lượt train; chưa có test độc lập. Các vị trí tham chiếu được cố định trước lượt cải thiện, không đưa vào train. Một lượt train bổ sung chưa đo được phương sai theo seed huấn luyện; ba seed trong bảng là seed sinh văn bản.

~~~powershell
python -m scripts.improve_model --steps 5000
python -m scripts.evaluate_token_accuracy --checkpoint checkpoints/improved/best.pt --max-tokens 111539 --output outputs/improved/metrics/token_accuracy_full_validation.json
python -m scripts.evaluate_continuations --checkpoint checkpoints/improved/best.pt --output outputs/improved/metrics/continuation_evaluation.json
python -m scripts.report_improvement
~~~

Script huấn luyện sẽ từ chối ghi đè nếu lượt cải thiện đã tồn tại. Nếu cần tiếp tục lượt đó, dùng `python -m scripts.train --config configs/improved.json --resume checkpoints/improved/latest.pt --steps <tong_step_moi>`; khi thay tổng step cần ghi lại thiết kế và kết quả tương ứng.

Bằng chứng chi tiết gồm `outputs/improved/provenance.json`, CSV training, JSON accuracy và JSON toàn bộ 400 đoạn sinh. Bản tóm tắt có hash checkpoint, toàn bộ lịch sử lượt train thêm và các điểm trước/sau được lưu tại `docs/Ket_Qua_Cai_Thien_Model.json` để giữ số liệu cùng tài liệu, vì các thư mục output/checkpoint đang bị Git ignore.

'''
    section += f"SHA-256 checkpoint cải thiện: `{improved['checkpoint_sha256']}`. Môi trường: CPU, PyTorch `{improved['environment']['torch']}`.\n\n"
    for filename in ('Chuong_7_LLMs.md', 'Bao_Cao_LLMs_Nhom_4.md'):
        path = Path('docs') / filename
        text = path.read_text(encoding='utf-8')
        marker = '[ppl]: https://huggingface.co/docs/transformers/en/perplexity'
        if '## 7.7.' in text:
            start = text.index('## 7.7.')
            end = text.index(marker, start)
            text = text[:start] + section + text[end:]
        else:
            assert text.count(marker) == 1
            text = text.replace(marker, section + marker)
        path.write_text(text, encoding='utf-8', newline='\n')
    Path('docs/Ket_Qua_Cai_Thien_Model.json').write_text(json.dumps(compact, ensure_ascii=False, indent=2), encoding='utf-8')
    print(section)


if __name__ == '__main__':
    run()
