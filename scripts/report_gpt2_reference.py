"""Record measured GPT-2 comparison and completed Q2/Q3, without retraining."""
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def fmt(value, digits=4):
    return f'{value:.{digits}f}'.replace('.', ',')


def run():
    base = read('outputs/metrics/continuation_evaluation.json')
    improved = read('outputs/improved/metrics/continuation_evaluation.json')
    gpt2 = read('outputs/metrics/gpt2_reference_evaluation.json')
    q2 = read('outputs/improved/samples/q2_custom.json')
    q3 = read('outputs/improved/samples/q3_comparison.json')
    assert len(q2) == 18 and len(q3) == 3
    assert all(s['checkpoint'] == 'checkpoints/improved/best.pt' for s in q2)
    for result in (base, improved):
        assert result['dataset_sha256'] == gpt2['dataset_sha256']
        assert result['scoring_tokenization'] == gpt2['scoring_tokenization']
        assert len(result['runs']) == len(gpt2['runs']) == 4
        for old, new in zip(result['runs'], gpt2['runs']):
            for key in ('strategy', 'seed', 'temperature', 'top_k', 'top_p'):
                assert old[key] == new[key]
            assert [(s['start'],s['prompt'],s['reference']) for s in old['samples']] == [
                (s['start'],s['prompt'],s['reference']) for s in new['samples']]
    section = '''## 7.8. Bổ sung đánh giá GPT-2 và hoàn tất đối chiếu thực nghiệm [TN]

### 7.8.1. Phạm vi đo và sự phân biệt giữa điểm 0 với chưa đo

Phần này **chỉ chạy inference và chấm điểm**, không huấn luyện thêm, không thay trọng số của model nhóm hay GPT-2. Hai phiên bản model nhóm ở mục 7.6–7.7 được giữ nguyên làm kết quả lịch sử. GPT-2 pretrained `openai-community/gpt2` được nạp offline từ cache, có **124.439.808 tham số**.

GPT-2 dùng chính **100 prompt 128 ký tự, 100 tham chiếu 64 ký tự và bốn cấu hình greedy / sampling seed 42–44** đã dùng cho model nhóm. Mỗi prompt được đặt lại seed; sampling vẫn dùng temperature 0,8, top-k 20, top-p 0,9. Tuy cùng các giá trị tham số, phân phối lấy mẫu không tương đương giữa vocabulary ký tự và BPE.

Vì một token GPT-2 có thể giải mã thành nhiều ký tự, sinh đến khi phần completion đạt ít nhất 64 ký tự rồi lấy đúng 64 ký tự đầu để chấm. Dừng sớm nếu gặp EOS; có giới hạn an toàn 256 token BPE. Chỉ chấm completion, không chấm prompt; không dùng tham chiếu để chọn token hay quyết định nội dung sinh. Quy tắc dừng dùng API [StoppingCriteria của Transformers](https://huggingface.co/docs/transformers/main/en/internal/generation_utils).

Giữ nguyên scorer ở mục 7.6: word regex, EM raw và normalized, macro Token F1/ROUGE, corpus BLEU-4 không smoothing. Điểm trong bảng là **thang 0–100**; đây là chấm overlap viết tiếp theo một tham chiếu, không phải độ đúng kiến thức, benchmark QA, dịch máy hay tóm tắt.

### 7.8.2. Kết quả đối chiếu ba phiên bản

| Model | Cấu hình | EM raw | EM normalized | Token F1 | BLEU-4 | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
'''
    compact = dict(gpt2_identity={key:gpt2[key] for key in ('model','parameters','revision','weights_sha256','environment','dataset_sha256','budget_policy')},
                   gpt2_teacher_forced=gpt2['teacher_forced'], comparison=[], q2_count=len(q2), q3_pair_count=len(q3))
    for label, result in [('Custom step 900',base),('Custom step 4700',improved),('GPT-2 pretrained',gpt2)]:
        for entry in result['runs']:
            s = entry['summary']
            values = [s['exact_match_raw'],s['exact_match_normalized'],s['token_f1'],s['corpus_bleu']['bleu4'],
                      s['rouge1']['f1'],s['rouge2']['f1'],s['rougeL']['f1']]
            section += f"| {label} | {entry['strategy']} / {entry['seed']} | " + ' | '.join(fmt(v*100) for v in values) + ' |\n'
            compact['comparison'].append(dict(model=label,strategy=entry['strategy'],seed=entry['seed'],summary=s))
    section += '\n**Trung bình ba seed sampling (thang 0–100):**\n\n| Model | Token F1 | BLEU-4 | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 |\n|---|---:|---:|---:|---:|---:|\n'
    for label, result in [('Custom step 900',base),('Custom step 4700',improved),('GPT-2 pretrained',gpt2)]:
        arrays = []
        for entry in result['runs'][1:]:
            s=entry['summary']
            arrays.append([s['token_f1'],s['corpus_bleu']['bleu4'],s['rouge1']['f1'],s['rouge2']['f1'],s['rougeL']['f1']])
        section += f'| {label} | ' + ' | '.join(fmt(sum(v)/len(v)*100) for v in zip(*arrays)) + ' |\n'
    section += '\nĐây là trung bình điểm của ba seed, không phải một corpus BLEU tính gộp. Token F1 và ROUGE-1 trùng nhau do cùng quy tắc đếm và tổng hợp, không phải hai bằng chứng độc lập.\n\n'
    section += '**Chẩn đoán các điểm 0 của GPT-2:**\n\n| Cấu hình | Mẫu EM raw đúng / 100 | Mẫu EM normalized đúng / 100 | N-gram trùng bậc 1 / 2 / 3 / 4 | Đầu ra ngắn hơn 64 ký tự |\n|---|---:|---:|---|---:|\n'
    for entry in gpt2['runs']:
        s=entry['summary']
        raw=sum(int(sample['scores']['exact_match_raw']) for sample in entry['samples'])
        normalized=sum(int(sample['scores']['exact_match_normalized']) for sample in entry['samples'])
        section += f"| {entry['strategy']} / {entry['seed']} | {raw} | {normalized} | " + ' / '.join(str(n) for n in s['corpus_bleu']['matched_ngrams']) + f" | {s['short_outputs']} |\n"
    t = gpt2['teacher_forced']
    section += f'''
### 7.8.3. Loss, PPL và next-token accuracy riêng của GPT-2

Đã đo teacher forcing trên toàn văn bản validation, mã hóa lại bằng tokenizer GPT-2 BPE. Chia chunk **128 token BPE**, reset context mỗi chunk, chấm mỗi target một lần và bỏ token đầu toàn chuỗi.

| Chỉ số GPT-2 | Kết quả thực đo |
|---|---:|
| Số target BPE | {t['tokens']} |
| Target BPE dự đoán đúng | {t['correct_tokens']} |
| Next-BPE-token accuracy | {fmt(t['next_token_accuracy']*100)}% |
| NLL trung bình / BPE token | {fmt(t['loss'],6)} |
| Perplexity / BPE token | {fmt(t['perplexity'],6)} |

**Không so trực tiếp accuracy, loss hoặc PPL BPE của GPT-2 với các điểm theo ký tự của model nhóm.** Đơn vị token và lượng văn bản trong context khác nhau. Đây cũng không phải answer-level accuracy; chưa có dữ liệu hỏi đáp chuẩn để chấm năng lực trả lời đúng câu hỏi.

### 7.8.4. Kết luận trong phạm vi bằng chứng

Điểm 0 sau khi chạy là **kết quả đã đo**, không đồng nghĩa chưa tính được hoặc mô hình không hỗ trợ phép đo. EM 0 chỉ cho biết không đoạn nào khớp toàn bộ tham chiếu theo quy tắc đã công bố; BLEU-4 0 chỉ cho biết các điều kiện trùng n-gram cần thiết không được đáp ứng khi không smoothing. Không dùng những quan sát này để kết luận một giới hạn cố định mà model không thể vượt qua.

So sánh ở đây đồng thời khác kiến trúc, tokenizer, dữ liệu và lịch sử huấn luyện. Các tham chiếu thuộc validation của nhóm, nhưng **không xác minh được chúng có từng xuất hiện trong pretraining của GPT-2 hay không**. Vì vậy, không coi đây là benchmark test độc lập của GPT-2 hoặc thí nghiệm chỉ đo tác động của quy mô. Với tác vụ mở, một cách viết tiếp hợp lý khác tham chiếu vẫn có thể nhận điểm overlap thấp.

Các phép đo còn thiếu đã được bổ sung cho **tác vụ viết tiếp hiện có**. Đánh giá answer-level accuracy/EM/F1 cho hỏi đáp, BLEU cho dịch hoặc ROUGE cho tóm tắt cần bộ dữ liệu riêng; không gán các điểm viết tiếp này sang những tác vụ chưa chạy.

### 7.8.5. Bằng chứng và cách tái lập

~~~powershell
python -m scripts.evaluate_gpt2_reference
python -m scripts.run_experiments --checkpoint checkpoints/improved/best.pt --with-pretrained --local-files-only
python -m scripts.report_gpt2_reference
~~~

Các lệnh chạy từ thư mục `Project_LLMs_Group4`. Không có lệnh train trong bước bổ sung này. GPT-2 nạp offline; không tải hoặc tinh chỉnh trọng số mới.

- `outputs/metrics/gpt2_reference_evaluation.json`: cấu hình, nguồn model, BPE accuracy/loss/PPL, 400 prompt–tham chiếu–completion, BPE ID sinh và điểm từng mẫu.
- `outputs/improved/samples/q2_custom.json`: 18 mẫu Q2 dùng model nhóm step 4.700.
- `outputs/improved/samples/q3_comparison.json`: ba cặp custom/GPT-2 theo runner Q3 gốc.
- Q3 gốc dùng 100 token riêng của mỗi model, không đồng nhất độ dài ký tự; giữ riêng với bộ 100 prompt giới hạn 64 ký tự trong bảng này. Không trộn hai bộ kết quả.
- `docs/Ket_Qua_Doi_Chieu_GPT2.json`: bản tóm tắt số liệu và định danh model để giữ cùng tài liệu; raw output vẫn theo chính sách Git ignore hiện tại.

GPT-2 revision: `{gpt2['revision']}`; SHA-256 weights: `{gpt2['weights_sha256']}`. Môi trường: CPU, PyTorch `{gpt2['environment']['torch']}`, Transformers `{gpt2['environment']['transformers']}`.

'''
    marker='[ppl]: https://huggingface.co/docs/transformers/en/perplexity'
    for name in ('Chuong_7_LLMs.md','Bao_Cao_LLMs_Nhom_4.md'):
        path=Path('docs')/name
        text=path.read_text(encoding='utf-8')
        if '## 7.8.' in text:
            start=text.index('## 7.8.')
            end=text.index(marker,start)
            text=text[:start]+section+text[end:]
        else:
            assert text.count(marker)==1
            text=text.replace(marker,section+marker)
        path.write_text(text,encoding='utf-8',newline='\n')
    chapter8='''## 8.9. Bổ sung đối chiếu sau huấn luyện và GPT-2 [TN]

Các mục 8.5–8.7 và phụ lục bên dưới giữ nguyên snapshot thực nghiệm ban đầu. Lượt bổ sung được lưu riêng, không thay thế các output cũ.

- Q1: huấn luyện bổ sung đã hoàn tất đến tổng step 5.000, checkpoint tốt nhất ở step 4.700. Xem thiết kế, log và kết quả trước/sau tại mục 7.7.
- Q2: đã chạy lại đủ **18 mẫu** bằng checkpoint `checkpoints/improved/best.pt`, tại `outputs/improved/samples/q2_custom.json`.
- Q3: đã chạy lại **ba cặp mẫu custom/GPT-2** bằng runner gốc, tại `outputs/improved/samples/q3_comparison.json`. GPT-2 không fine-tune.
- Đánh giá định lượng bổ sung GPT-2: **100 prompt × bốn cấu hình = 400 đoạn sinh**, cùng prompt, tham chiếu và ngân sách ký tự với model nhóm; số liệu EM/F1/BLEU/ROUGE và BPE accuracy/loss/PPL được trình bày tại mục 7.8.

Bước bổ sung đối chiếu này chỉ inference và ghi số liệu, không huấn luyện thêm. Không diễn giải điểm overlap bằng 0 thành giới hạn cố định của model. Các điểm theo tham chiếu viết tiếp không thay cho benchmark hỏi đáp, dịch hoặc tóm tắt.

'''
    anchor='## 8.A. Toàn bộ mã nguồn thực nghiệm và kiểm thử'
    for name in ('Chuong_8_LLMs.md','Bao_Cao_LLMs_Nhom_4.md'):
        path=Path('docs')/name
        text=path.read_text(encoding='utf-8')
        if '## 8.9.' in text:
            start=text.index('## 8.9.')
            end=text.index(anchor,start)
            text=text[:start]+chapter8+text[end:]
        else:
            assert text.count(anchor)==1
            text=text.replace(anchor,chapter8+anchor)
        path.write_text(text,encoding='utf-8',newline='\n')
    Path('docs/Ket_Qua_Doi_Chieu_GPT2.json').write_text(json.dumps(compact,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Recorded sections 7.8 and 8.9 and GPT-2 summary.')
    print(json.dumps(gpt2['teacher_forced'],ensure_ascii=False))


if __name__ == '__main__':
    run()
