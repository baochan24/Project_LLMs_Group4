"""Export a complete Vietnamese report following the user's revised seven-chapter outline."""
import csv
import hashlib
import io
import json
import re
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/Bao_Cao_LLMs_Nhom_4_Outline_Moi.docx'


def load(name):
    return json.loads((ROOT / name).read_text(encoding='utf-8'))


def num(value, digits=4):
    return f'{value:.{digits}f}'.replace('.', ',')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Report:
    def __init__(self):
        self.doc = Document()
        sec = self.doc.sections[0]
        sec.page_width, sec.page_height = Cm(21), Cm(29.7)
        sec.top_margin = sec.bottom_margin = Cm(2.3)
        sec.left_margin, sec.right_margin = Cm(2.8), Cm(2)
        sec.header_distance = sec.footer_distance = Cm(1.1)
        sec.different_first_page_header_footer = True
        styles = self.doc.styles
        for name in ('Normal', 'Body Text', 'List Bullet', 'List Number'):
            st = styles[name]
            st.font.name, st.font.size = 'Times New Roman', Pt(13)
            st.element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
            st.paragraph_format.line_spacing = 1.25
            st.paragraph_format.space_after = Pt(6)
        styles['Normal'].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for level, size in ((1, 16), (2, 14), (3, 13)):
            st = styles[f'Heading {level}']
            st.font.name, st.font.size = 'Times New Roman', Pt(size)
            st.font.bold = True
            st.font.color.rgb = RGBColor.from_string('24475D')
            st.paragraph_format.space_before = Pt(14)
            st.paragraph_format.space_after = Pt(8)
            st.paragraph_format.keep_with_next = True
            if level == 1:
                st.paragraph_format.page_break_before = True
        styles['Caption'].font.name = 'Times New Roman'
        styles['Caption'].font.size = Pt(11)
        header = sec.header.paragraphs[0]
        header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r = header.add_run('NHÓM 4  |  MÔ HÌNH NGÔN NGỮ VÀ THỰC NGHIỆM')
        r.font.name, r.font.size = 'Times New Roman', Pt(9)
        r.font.color.rgb = RGBColor.from_string('667780')
        footer = sec.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        footer.add_run('Trang ').font.size = Pt(10)
        field = OxmlElement('w:fldSimple')
        field.set(qn('w:instr'), 'PAGE')
        footer._p.append(field)
        settings = self.doc.settings.element
        update = OxmlElement('w:updateFields')
        update.set(qn('w:val'), 'true')
        settings.append(update)
        self.headings = []
        self.bookmark = 1

    def p(self, text='', bold=False):
        p = self.doc.add_paragraph()
        # Lightweight inline emphasis; text remains editable Word content.
        for i, part in enumerate(re.split(r'\*\*(.*?)\*\*', text)):
            r = p.add_run(part)
            r.bold = bold or i % 2 == 1
        return p

    def prose(self, text):
        for paragraph in text.strip().split('\n\n'):
            self.p(' '.join(line.strip() for line in paragraph.splitlines()))

    def h(self, title, level=2):
        p = self.doc.add_heading(title, level=level)
        name = f'section_{self.bookmark}'
        start, end = OxmlElement('w:bookmarkStart'), OxmlElement('w:bookmarkEnd')
        start.set(qn('w:id'), str(self.bookmark))
        start.set(qn('w:name'), name)
        end.set(qn('w:id'), str(self.bookmark))
        p._p.insert(0, start)
        p._p.append(end)
        self.headings.append((title, level, name))
        self.bookmark += 1
        return p

    def table(self, headers, rows, widths=None):
        table = self.doc.add_table(rows=1, cols=len(headers))
        table.style = 'Table Grid'
        table.autofit = False
        if widths:
            for col, width in zip(table.columns, widths):
                col.width = Cm(width)
        for cell, text in zip(table.rows[0].cells, headers):
            cell.text = str(text)
            shade = OxmlElement('w:shd')
            shade.set(qn('w:fill'), '24475D')
            cell._tc.get_or_add_tcPr().append(shade)
        repeat = OxmlElement('w:tblHeader')
        table.rows[0]._tr.get_or_add_trPr().append(repeat)
        for row in rows:
            for cell, text in zip(table.add_row().cells, row):
                cell.text = str(text)
        for index, row in enumerate(table.rows):
            cant = OxmlElement('w:cantSplit')
            row._tr.get_or_add_trPr().append(cant)
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.line_spacing = 1.1
                    p.paragraph_format.space_after = Pt(4)
                    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    for r in p.runs:
                        r.font.name, r.font.size = 'Times New Roman', Pt(10.5)
                        if index == 0:
                            r.bold = True
                            r.font.color.rgb = RGBColor(255, 255, 255)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(0)
        return table

    def code(self, text, label=None):
        if label:
            self.p(label, bold=True).paragraph_format.keep_with_next = True
        for line in text.strip('\n').splitlines():
            p = self.doc.add_paragraph()
            p.paragraph_format.line_spacing = 1.05
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.left_indent = Cm(.2)
            shading = OxmlElement('w:shd')
            shading.set(qn('w:fill'), 'F1F4F6')
            p._p.get_or_add_pPr().append(shading)
            r = p.add_run(line or ' ')
            r.font.name, r.font.size = 'Consolas', Pt(9)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(0)

    def equation(self, text):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        math = OxmlElement('m:oMath')
        run, content = OxmlElement('m:r'), OxmlElement('m:t')
        content.text = text
        run.append(content)
        math.append(run)
        p._p.append(math)

    def figure(self, fig, caption):
        image = io.BytesIO()
        fig.savefig(image, format='png', dpi=180, bbox_inches='tight')
        plt.close(fig)
        image.seek(0)
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(image, width=Cm(15.8))
        c = self.doc.add_paragraph(caption, style='Caption')
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER

    def toc(self, anchor):
        # Hyperlinked, fully populated contents; no dependency on Word field refresh.
        for title, level, target in self.headings:
            if level > 2:
                continue
            p = OxmlElement('w:p')
            props = OxmlElement('w:pPr')
            ind = OxmlElement('w:ind')
            ind.set(qn('w:left'), str(0 if level == 1 else 240))
            props.append(ind)
            spacing = OxmlElement('w:spacing')
            spacing.set(qn('w:after'), '55')
            props.append(spacing)
            p.append(props)
            link = OxmlElement('w:hyperlink')
            link.set(qn('w:anchor'), target)
            r, rp, t = OxmlElement('w:r'), OxmlElement('w:rPr'), OxmlElement('w:t')
            font = OxmlElement('w:rFonts')
            font.set(qn('w:ascii'), 'Times New Roman')
            font.set(qn('w:hAnsi'), 'Times New Roman')
            rp.append(font)
            size = OxmlElement('w:sz')
            size.set(qn('w:val'), '23')
            rp.append(size)
            if level == 1:
                rp.append(OxmlElement('w:b'))
            r.append(rp)
            t.text = title
            r.append(t)
            link.append(r)
            p.append(link)
            anchor.addprevious(p)


def run():
    r = Report()
    baseline = load('outputs/metrics/continuation_evaluation.json')
    improved = load('outputs/improved/metrics/continuation_evaluation.json')
    gpt2 = load('outputs/metrics/gpt2_reference_evaluation.json')
    old_acc = load('outputs/metrics/token_accuracy_full_validation.json')
    new_acc = load('outputs/improved/metrics/token_accuracy_full_validation.json')
    q2 = load('outputs/improved/samples/q2_custom.json')
    q3 = load('outputs/improved/samples/q3_comparison.json')
    meta = load('data/processed/metadata.json')
    tok = load('data/processed/tokenizer.json')
    config = load('configs/baseline.json')
    history = list(csv.DictReader((ROOT/'outputs/metrics/training.csv').open(encoding='utf-8')))
    extension = list(csv.DictReader((ROOT/'outputs/improved/metrics/training.csv').open(encoding='utf-8')))
    head = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()
    assert len(q2) == 18 and len(q3) == 3
    assert meta['sha256'] == baseline['dataset_sha256'] == improved['dataset_sha256'] == gpt2['dataset_sha256']
    assert old_acc['tokens'] == new_acc['tokens'] == 111539
    assert digest(ROOT/'checkpoints/best.pt') == old_acc['checkpoint_sha256']
    assert digest(ROOT/'checkpoints/improved/best.pt') == new_acc['checkpoint_sha256']
    for source in (improved, gpt2):
        for a,b in zip(baseline['runs'],source['runs']):
            assert [(s['start'],s['prompt'],s['reference']) for s in a['samples']] == [(s['start'],s['prompt'],s['reference']) for s in b['samples']]

    # Cover, populated linked contents and opening summary.
    r.p('HỌC PHẦN HỌC SÂU', bold=True).alignment = WD_ALIGN_PARAGRAPH.CENTER
    for _ in range(3): r.p()
    p = r.p('BÁO CÁO MÔ HÌNH NGÔN NGỮ LỚN', bold=True)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in p.runs: run.font.size = Pt(23)
    p = r.p('Transformer decoder-only và thực nghiệm trên Tiny Shakespeare')
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in p.runs: run.font.size = Pt(16)
    for _ in range(3): r.p()
    r.p('Nhóm thực hiện: Nhóm 4', bold=True).alignment = WD_ALIGN_PARAGRAPH.CENTER
    r.p('Báo cáo theo outline 7 chương đã điều chỉnh').alignment = WD_ALIGN_PARAGRAPH.CENTER
    r.p('Ngày tổng hợp: 30/11/2026').alignment = WD_ALIGN_PARAGRAPH.CENTER
    r.doc.add_page_break()
    p = r.doc.add_paragraph('MỤC LỤC', style='Title')
    toc_anchor = r.doc.add_paragraph()._p
    r.h('Tóm tắt', 1)
    r.prose('''Báo cáo khảo sát mô hình ngôn ngữ tự hồi quy và triển khai một Transformer decoder-only nhỏ bằng PyTorch để sinh tiếp văn bản Tiny Shakespeare. Phần lý thuyết trình bày tokenization, attention, huấn luyện, decoding và một số phương pháp hậu huấn luyện. Phần thực nghiệm tập trung ba câu hỏi: mô hình học được gì khi train (Q1), chiến lược chọn token làm thay đổi đầu ra ra sao (Q2), và model nhóm khác GPT-2 pretrained thế nào trong điều kiện đối chiếu đã xác định (Q3).

Model nhóm có 421.632 tham số, gồm hai decoder block, vocabulary 66 ID và context 128 ký tự. Đây là model tự xây theo họ decoder-only, không phải GPT-2 được thu nhỏ bằng cách nạp trọng số pretrained. GPT-2 khoảng 124 triệu tham số là model đối chiếu riêng; Llama 3 chỉ xuất hiện trong khảo sát kiến trúc, không được chạy trong thí nghiệm.

Sau huấn luyện bổ sung từ tổng step 1.000 đến 5.000, checkpoint tốt nhất theo tiêu chí validation của lượt đó ở step 4.700. Trên toàn validation, loss giảm từ 2,409205 xuống 1,940076; PPL từ 11,125114 xuống 6,959282; accuracy dự đoán ký tự tăng từ 29,36% lên 42,71%. Đầu ra tự sinh vẫn có lặp và lỗi từ. Bộ đánh giá bổ sung 100 prompt có một phần tiếp nối tham chiếu cho mỗi prompt cho thấy F1/ROUGE tăng, nhưng EM 64 ký tự và BLEU-4 không smoothing vẫn bằng 0 ở cả model nhóm và GPT-2 trong các cấu hình đã đo.

Các điểm 0 được giữ nguyên. Chúng mô tả mức khớp tham chiếu trong thiết lập cụ thể, không chứng minh giới hạn cố định của model hoặc sự bất khả thi của việc sinh văn bản có nghĩa. Validation đã tham gia lựa chọn checkpoint và chưa có test độc lập; do đó kết luận được giới hạn ở bộ dữ liệu, cấu hình và mẫu đã quan sát.''')

    r.h('Chương 1. Giới thiệu đề tài',1)
    r.h('1.1. Bối cảnh và lý do chọn đề tài')
    r.prose('''Mô hình ngôn ngữ là một thành phần quan trọng của các hệ thống xử lý văn bản, từ viết tiếp câu đến trợ lý hội thoại. Một đầu ra trôi chảy được tạo từ nhiều lượt dự đoán token, không phải một phép tra cứu câu trả lời cố định. Nghiên cứu bài toán dự đoán token giúp kết nối trực giác ngôn ngữ với tensor, phân phối xác suất và tối ưu hóa trong học sâu.

Nhóm chọn Transformer decoder-only vì có thể quan sát xuyên suốt đường đi từ văn bản, Token ID và embedding đến causal attention, logits, loss và đoạn văn sinh ra. Với tài nguyên CPU, một model nhỏ trên Tiny Shakespeare cho phép kiểm tra cơ chế, lưu checkpoint và tái lập thí nghiệm trong phạm vi học phần. Quy mô này không đại diện năng lực chatbot đa nhiệm của các LLM lớn.''')
    r.h('1.2. Phát biểu bài toán')
    r.prose('''Cho chuỗi token đầu vào x₁,…,xₜ, mô hình ước lượng phân phối xác suất của token tiếp theo. Trong huấn luyện, token đích được lấy từ văn bản thật. Trong suy luận, một quy tắc decoding chọn token từ phân phối dự đoán; token đó được nối vào ngữ cảnh và quy trình lặp lại để tạo completion.

Đối với model nhóm, mỗi token thông thường là một ký tự. Vì vậy “100 token mới” tương ứng 100 ID ký tự, không phải 100 từ. Prompt ROMEO: cùng ký tự xuống dòng được dùng trong Q2–Q3 gốc để khởi đầu một đoạn hội thoại theo kiểu dữ liệu. Model không nhận một câu hỏi có đáp án chuẩn và không được huấn luyện riêng để làm theo chỉ dẫn.''')
    r.equation('pθ(xₜ₊₁ | x₁,…,xₜ) = softmax(zₜ)')
    r.h('1.3. Mục tiêu, đối tượng và phạm vi')
    r.table(['Thành phần','Nội dung và phạm vi'],[
        ('Khảo sát lý thuyết','LM/LLM; RNN/LSTM; Transformer; GPT-2 và Llama 3; SFT, RLHF/DPO; prompting và RAG.'),
        ('Nhóm triển khai','Tokenizer ký tự, causal attention, decoder block, vòng train, checkpoint, sinh văn bản, đo loss/PPL/accuracy và giao diện demo local.'),
        ('Dữ liệu và model','Tiny Shakespeare; model nhóm 421.632 tham số; GPT-2 pretrained 124.439.808 tham số dùng inference đối chiếu.'),
        ('Ngoài phạm vi thực nghiệm','Không fine-tune GPT-2, không chạy Llama 3, không triển khai RLHF/DPO/RAG, không chấm benchmark QA/dịch/tóm tắt hoặc model sinh mã.')])
    r.prose('''Mục tiêu thực hành là triển khai đường tính toán đúng, ghi nhận quá trình học, khảo sát decoding và giải thích kết quả bằng bằng chứng. Mục tiêu không phải đạt chất lượng ngang LLM công nghiệp. Dữ liệu chia train/validation theo thứ tự; bộ 100 prompt tham chiếu được rút từ validation và không phải test độc lập.''')
    r.h('1.4. Câu hỏi nghiên cứu')
    r.table(['Câu hỏi','Nội dung','Bằng chứng'],[
        ('Q1','Khi số bước huấn luyện tăng, dự đoán token trên validation thay đổi thế nào?','CSV loss/PPL theo step; checkpoint; accuracy và full-validation loss/PPL trước/sau.'),
        ('Q2','Với cùng checkpoint, prompt và ngân sách sinh, greedy và các biến thể sampling tạo đầu ra khác nhau ra sao?','18 mẫu: sáu cấu hình × ba seed; đọc mức lặp, độ mạch lạc và mức bám prompt.'),
        ('Q3','Model nhỏ tự train và GPT-2 pretrained khác nhau thế nào khi nhận cùng prompt?','Ba cặp Q3 gốc; bộ đối chiếu 100 prompt × bốn cấu hình cho mỗi phiên bản model.')])
    r.h('1.5. Phương pháp thực hiện và bố cục báo cáo')
    r.prose('''Nhóm kết hợp khảo sát tài liệu gốc, đọc implementation, kiểm tra dữ liệu và thực nghiệm có lưu log. Các phép đo chính là Cross-Entropy Loss và PPL theo token của model nhóm; next-token accuracy là phép đo bổ sung. Đối với văn bản tự sinh, báo cáo kết hợp ví dụ nguyên trạng với EM/F1/BLEU/ROUGE trên một bộ tham chiếu cố định, đồng thời ghi rõ giới hạn của các phép đo overlap.

Chương 2 trình bày tổng quan; Chương 3 mô tả dữ liệu; Chương 4 phân tích kiến trúc; Chương 5 trình bày train và hậu huấn luyện; Chương 6 mô tả sinh và đánh giá; Chương 7 tập hợp implementation, demo và kết quả. Kết luận trả lời Q1–Q3. Các lệnh chạy, cấu hình, định danh checkpoint và bộ tham chiếu được đưa vào phụ lục để nội dung chính không bị lẫn với toàn bộ mã nguồn.''')

    r.h('Chương 2. Tổng quan về mô hình ngôn ngữ lớn',1)
    r.h('2.1. Mô hình ngôn ngữ, LLM và ứng dụng chatbot')
    r.prose('''Mô hình ngôn ngữ (language model, LM) mô tả xác suất của chuỗi token. Tokenizer quyết định đơn vị biểu diễn: ký tự, từ hoặc subword. LLM là mô hình ngôn ngữ ở quy mô lớn về tham số, dữ liệu và tính toán; không có một ngưỡng tham số duy nhất đủ để mô tả tất cả năng lực.

Chatbot là một ứng dụng được xây dựng quanh model, có thể thêm định dạng hội thoại, chỉ dẫn hệ thống, truy xuất và công cụ. Một model pretrained dùng để viết tiếp chưa tự động trở thành trợ lý làm theo yêu cầu. Sự khác biệt này giải thích vì sao GPT-2 có thể tiếp tục prompt ROMEO: thành một chủ đề khác, và vì sao model nhỏ của nhóm không được chấm như chatbot trả lời kiến thức.''')
    r.h('2.2. Dự đoán token tiếp theo và xác suất của chuỗi')
    r.equation('P(x₁,…,x_T) = P(x₁) × ∏(t=2…T) P(x_t | x₁,…,x_{t−1})')
    r.prose('''Quy tắc dây chuyền phân rã xác suất chuỗi thành các xác suất có điều kiện. Khi train, mỗi vị trí cung cấp một bài toán dự đoán từ tiền tố thật. Với chuỗi ABCD và cửa sổ ba vị trí, input là ABC, target là BCD; causal mask bảo đảm vị trí A không nhìn B hoặc C khi dự đoán B.

Logits là điểm chưa chuẩn hóa, không phải xác suất. Softmax chuyển logits thành phân phối trên vocabulary. Huấn luyện tăng xác suất token thật; decoding quyết định có lấy token argmax hay lấy mẫu. Tối ưu dự đoán token không đồng nghĩa tối ưu riêng sự thật, tính hữu ích hoặc độ mạch lạc của một đoạn dài tự sinh.''')
    r.h('2.3. Quy mô của LLM')
    r.prose('''Quy mô cần được xét theo ít nhất ba trục: số tham số, số và chất lượng token train, cùng ngân sách tính toán. Tăng số tham số nhưng không đủ dữ liệu hoặc thời gian tối ưu chưa bảo đảm cải thiện. Ngược lại, huấn luyện bổ sung trên cùng kiến trúc có thể giúp khai thác tốt hơn năng lực hiện có, như phép so trước/sau của nhóm.

Model nhóm có 421.632 tham số; GPT-2 đối chiếu có 124.439.808 tham số. Tuy chênh lệch lớn, thí nghiệm Q3 không chỉ thay số tham số: còn thay tokenizer, corpus pretraining và lịch sử huấn luyện. Vì vậy không dùng Q3 để định lượng riêng tác động của quy mô. Một mẫu văn bản tốt hơn cũng không chứng minh mô hình lớn hơn luôn tốt hơn cho mọi prompt.''')
    r.h('2.4. Từ RNN/LSTM đến Transformer')
    r.prose('''RNN cập nhật trạng thái ẩn tuần tự theo token. LSTM bổ sung cổng và trạng thái ô nhớ để hỗ trợ truyền thông tin qua nhiều bước; việc xử lý vẫn có tính tuần tự. Trong encoder–decoder có attention, decoder có thể truy cập các biểu diễn đầu vào thay vì chỉ dựa vào một vector ngữ cảnh cố định.

Transformer dùng self-attention để trao đổi thông tin giữa các vị trí và FFN để biến đổi biểu diễn tại mỗi vị trí. Khi train với causal mask, nhiều vị trí của một chuỗi được tính song song; khi sinh tự hồi quy, token mới vẫn được quyết định tuần tự. Cơ chế attention gốc được giới thiệu trong [1]. Chi phí attention chuẩn theo độ dài chuỗi là một lý do cần giới hạn context trong triển khai nhỏ.''')
    r.h('2.5. Lý do chọn kiến trúc decoder-only cho bài toán sinh tiếp văn bản')
    r.prose('''Decoder-only phù hợp trực tiếp với việc nối thêm token vào một tiền tố. Cùng một mạng có thể dùng cho teacher forcing trong train và cho vòng tự hồi quy trong inference. Không cần một encoder riêng hoặc cross-attention cho bài toán viết tiếp đơn chuỗi.

Chọn decoder-only cũng giúp nhóm tập trung vào những thành phần có thể kiểm chứng: input–target shifting, causal mask, attention đa đầu, weight tying và phép đo loss. Dù có nhiều thành phần tương tự GPT-2, implementation nhóm được khởi tạo và train riêng; trọng số GPT-2 không được ánh xạ vào model nhóm.''')

    r.h('Chương 3. Dữ liệu và tiền xử lý',1)
    r.h('3.1. Tập dữ liệu Tiny Shakespeare')
    r.prose('''Tiny Shakespeare trong repository karpathy/char-rnn là văn bản tiếng Anh gồm các trích đoạn kịch, tên nhân vật, dấu câu và xuống dòng [11]. Project dùng tệp input.txt từ đường dẫn nguồn ghi trong metadata. Văn bản được giải mã UTF-8, không strip và không tự chuẩn hóa xuống dòng trước khi tách tập; điều này giúp checksum và token count gắn với đúng dữ liệu thực tế.

Đây là corpus nhỏ, có đặc trưng văn phong và cách trình bày khác văn bản hội thoại trợ lý. Nó phù hợp để minh họa cơ chế ngôn ngữ tự hồi quy, nhưng không cung cấp các cặp chỉ dẫn–trả lời, tài liệu truy xuất hay bản dịch chuẩn.''')
    r.table(['Thuộc tính','Giá trị thực tế'],[
        ('Số ký tự toàn corpus',f"{meta['train_tokens']+meta['validation_tokens']:,}"),
        ('Train',f"{meta['train_tokens']:,} token ký tự"),('Validation',f"{meta['validation_tokens']:,} token ký tự"),
        ('Vocabulary','65 ký tự + UNK = 66 ID'),('Nguồn','karpathy/char-rnn/data/tinyshakespeare/input.txt')])
    r.h('3.2. Chia dữ liệu train và validation')
    r.prose('''Project chia tuần tự ở vị trí floor(0,9 × số ký tự), tương ứng split_index = 1.003.854. Train gồm phần đầu; validation gồm phần còn lại. Không trộn ngẫu nhiên các ký tự trước khi chia để tránh phá vỡ trật tự văn bản. Tuy nhiên cách chia tuần tự cũng có thể làm phân bố nhân vật hoặc vở kịch giữa hai tập khác nhau.

Train được dùng cho cập nhật gradient. Validation được dùng theo dõi loss/PPL và chọn checkpoint. Mỗi lượt record trong quá trình train chấm 4.096 target đầu validation; phép đánh giá cuối bổ sung chấm toàn bộ 111.539 target hợp lệ. Token đầu của validation không có tiền tố trong tập nên không được tính làm target. Vì validation đã được dùng chọn checkpoint, các kết quả này không được gọi là điểm trên test độc lập.''')
    r.h('3.3. Tokenizer ký tự và mã hóa Token ID')
    r.prose('''CharacterTokenizer.fit lấy các ký tự duy nhất trong train, sắp xếp và cấp ID từ 1. ID 0 dành cho UNK. Tokenizer được fit trên train, không học thêm vocabulary từ validation. Khi gặp một ký tự ngoài vocabulary, encode trả ID 0 và decode hiển thị <UNK>.

Token ID chỉ là chỉ mục tra bảng embedding, không mang quan hệ ngữ nghĩa theo độ lớn số học. Một ký tự tiếng Việt có dấu chưa có trong vocabulary có thể thành UNK; vì vậy demo ưu tiên prompt tiếng Anh. Tokenizer JSON là một phần của checkpoint logic và cần được đối chiếu khi resume hoặc evaluate.''')
    r.h('3.4. Tạo input và target')
    r.prose('''Mỗi mẫu train lấy một cửa sổ T+1 token liên tiếp. T token đầu làm input x, T token cuối làm target y. Batch gồm B cửa sổ chọn ngẫu nhiên từ train; với cấu hình nhóm B = 8 và T = 128, cả input và target có shape [8,128]. Model trả logits [8,128,66]; cross-entropy chấm mỗi vị trí với ID đích tương ứng.

Đánh giá không chọn cửa sổ ngẫu nhiên: evaluation_chunks duyệt target tuần tự, không chồng lặp, giữ cả đuôi ngắn và reset context theo từng chunk. Điều này bảo đảm loss chung được cân theo số target thực tế. Các vị trí đầu chunk có ngữ cảnh ngắn hơn các vị trí cuối; chính sách này phải giữ nguyên khi so trước/sau.''')
    r.code('chunk = ids[start : start + T + 1]\ninput_ids = chunk[:-1]\ntarget_ids = chunk[1:]\n# input_ids[t] dự đoán target_ids[t]', 'Mã giả minh họa input–target shifting')
    r.h('3.5. Mẫu dữ liệu thực nghiệm')
    raw=(ROOT/'data/raw/input.txt').read_bytes().decode('utf-8')
    assert hashlib.sha256((ROOT/'data/raw/input.txt').read_bytes()).hexdigest()==meta['sha256']
    stoi={char:index+1 for index,char in enumerate(tok['chars'])}
    excerpt=raw[:17]
    ids=[stoi.get(c,0) for c in excerpt]
    r.prose('''Ví dụ dưới đây lấy từ 17 ký tự đầu của corpus thật, dùng tokenizer đã lưu. Để bảng dễ đọc, chỉ dùng T = 16 cho minh họa; cửa sổ train thực tế vẫn dài T = 128. Ký hiệu ↵ là xuống dòng và ␣ là khoảng trắng.''')
    r.code(repr(excerpt),'Đoạn văn bản gốc (biểu diễn bằng repr để thấy xuống dòng)')
    r.table(['Vị trí','Ký tự input','Input ID','Ký tự target','Target ID'],[
        (i,excerpt[i].replace('\n','↵').replace(' ','␣'),ids[i],excerpt[i+1].replace('\n','↵').replace(' ','␣'),ids[i+1]) for i in range(16)])
    r.code('input  = '+str(ids[:-1])+'\ntarget = '+str(ids[1:]),'Hai chuỗi ID tương ứng')

    r.h('Chương 4. Kiến trúc Transformer decoder-only',1)
    r.h('4.1. Luồng dự đoán tổng thể')
    r.prose('''Tại mỗi vị trí, Token ID được tra thành vector token embedding và cộng embedding vị trí học được. Biểu diễn đi qua dropout, hai decoder block, final LayerNorm và prediction head. Head chiếu về vocabulary 66 ID để tạo logits. Softmax chỉ cần khi diễn giải phân phối hoặc sampling; cross-entropy nhận logits trực tiếp để tính ổn định số học.''')
    fig,ax=plt.subplots(figsize=(10,2.1))
    ax.axis('off')
    labels=['Token ID\n[B,T]','Token + vị trí\n[B,T,128]','2 decoder blocks\n[B,T,128]','LN + LM head\n[B,T,66]','Softmax\nToken kế tiếp']
    for i,label in enumerate(labels):
        x=i*2
        ax.add_patch(FancyBboxPatch((x,.4),1.7,.95,boxstyle='round,pad=0.05',facecolor='#e9f0f4',edgecolor='#24475d'))
        ax.text(x+.85,.875,label,ha='center',va='center',fontsize=9)
        if i<4: ax.annotate('',xy=(x+1.96,.88),xytext=(x+1.74,.88),arrowprops={'arrowstyle':'->','color':'#24475d'})
    ax.set_xlim(-.1,9.9);ax.set_ylim(0,1.8)
    r.figure(fig,'Hình 4.1. Luồng tensor của model nhóm; T không vượt quá 128 vị trí.')
    r.h('4.2. Token embedding và causal self-attention')
    r.prose('''Token embedding cho biết ký tự đang xét; embedding vị trí cung cấp thứ tự. Từ đầu vào attention X, ba phép chiếu tạo Query, Key và Value. Q biểu diễn yêu cầu truy vấn của vị trí hiện tại, K dùng so mức tương hợp, còn V mang thông tin được trộn theo trọng số attention. Với bốn head và hidden size 128, chiều mỗi head là 32.

Causal mask đặt điểm của các vị trí tương lai thành âm vô cùng trước softmax. Ở vị trí t, model chỉ được dùng các vị trí không vượt quá t để dự đoán token t+1. Như vậy target của vị trí hiện tại không bị nhìn trộm qua các cột tương lai trong cùng batch train.''')
    r.equation('Q = XWQ ; K = XWK ; V = XWV')
    r.equation('Attention(Q,K,V) = softmax(QKᵀ / √dₖ + M)V')
    r.prose('''Trong công thức, M là ma trận mask với 0 tại vị trí được phép và −∞ tại vị trí tương lai; dₖ = 32 với mỗi head của model nhóm. Nhiều head tạo các phép trộn thông tin song song, sau đó ghép và chiếu về hidden size. Implementation hiện thực rõ các phép nhân này để phục vụ giải thích, thay vì chỉ gọi một module Transformer đóng gói.''')
    r.h('4.3. Cấu trúc decoder block')
    r.equation('H = X + Attention(LayerNorm(X))')
    r.equation('Y = H + FFN(LayerNorm(H))')
    r.prose('''Model nhóm dùng Pre-LayerNorm: chuẩn hóa trước mỗi nhánh attention và FFN; residual cộng kết quả nhánh vào đầu vào. FFN gồm Linear 128→512, GELU và Linear 512→128, kèm dropout. Final LayerNorm được áp dụng sau block cuối trước head.

Residual tạo đường truyền thông tin và gradient qua nhiều tầng; normalization giúp kiểm soát thang biểu diễn; dropout là regularization trong train và được tắt khi model.eval(). Những thành phần này hỗ trợ tối ưu, không bảo đảm model tự động tạo câu mạch lạc. Attention dropout và residual dropout cũng được triển khai trong module attention.''')
    r.h('4.4. GPT-2 và Llama 3')
    r.prose('''GPT-2 và Llama 3 đều thuộc họ Transformer decoder-only nhưng không có cấu hình block hoàn toàn giống nhau. GPT-2 dùng embedding vị trí học được; Llama 3 dùng RoPE, GQA và SwiGLU [2][3]. Bảng dưới cung cấp cơ sở đối chiếu sơ đồ kiến trúc trong phần trình bày; chỉ GPT-2 được chạy inference ở Chương 7. Llama 3 không được nạp hoặc đo điểm trong project.''')
    r.table(['Thành phần','GPT-2','Llama 3','Model nhóm'],[
        ('Attention','Multi-head attention','Grouped-query attention','Multi-head attention, 4 head'),
        ('Chuẩn hóa','LayerNorm, bố trí Pre-LN','RMSNorm trong họ kiến trúc Llama','LayerNorm, Pre-LN'),
        ('Vị trí','Embedding vị trí học được','RoPE','Embedding vị trí học được'),
        ('FFN','GELU','SwiGLU','GELU, chiều FFN 512'),
        ('Vocabulary','BPE','Tokenizer subword/BPE quy mô lớn','Character-level, 66 ID'),
        ('Trọng số trong project','Pretrained, inference','Chỉ khảo sát lý thuyết','Tự khởi tạo và train trên Tiny Shakespeare')])
    r.prose('''RoPE đưa vị trí vào phép xoay Q/K; GQA cho nhiều Query head dùng chung các head K/V để giảm kích thước cache; SwiGLU dùng nhánh cổng trong FFN. Đây là các lựa chọn thiết kế, không phải những phần nhóm đã thay vào code. Không đồng nhất “decoder-only” với “đã cài đầy đủ kiến trúc Llama 3”.''')
    r.h('4.5. Mô hình nhóm triển khai')
    r.table(['Tham số / thành phần','Giá trị'],[(key,value) for key,value in [
        ('Số decoder block',2),('Hidden size',128),('Attention head / head dimension','4 / 32'),
        ('FFN dimension',512),('Context length','128 ký tự'),('Vocabulary','66 ID, gồm UNK'),
        ('Dropout',0.1),('Kích hoạt','GELU'),('Prediction head','Weight tying với token embedding'),('Số tham số độc lập','421.632')]])
    r.prose('''Weight tying dùng cùng một Parameter cho token embedding và ma trận head, tránh đếm hai lần. Với vocabulary V, context C, hidden d và FFN m, mỗi block có 4d² + 2dm + 9d + m tham số trong implementation có bias. Tổng tham số là Vd + Cd + 2 × (4d² + 2dm + 9d + m) + 2d = 421.632 với cấu hình hiện tại.

Model nhóm chưa có KV cache; mỗi bước sinh tính lại cửa sổ gần nhất tối đa 128 ký tự. GPT-2 dùng implementation pretrained hỗ trợ cache. Vì vậy khác biệt tốc độ, nếu đo sau này, cũng không thể quy hoàn toàn cho số tham số.''')

    r.h('Chương 5. Huấn luyện và hậu huấn luyện',1)
    r.h('5.1. Hàm mục tiêu Cross-Entropy')
    r.equation('L = −(1/N) Σᵢ ln pθ(yᵢ | cᵢ)')
    r.prose('''Ở mỗi vị trí, nhãn yᵢ là token đích thật; cᵢ là tiền tố hợp lệ. Với nhãn one-hot, cross-entropy tương đương negative log-likelihood của token đúng. Khi xác suất token thật tăng, hạng loss của vị trí giảm. Lấy trung bình trên target cho phép so sánh các lượt đo có cùng tokenizer và chính sách ngữ cảnh.

Teacher forcing cấp các token thật làm input để chấm nhiều vị trí. Trong vòng tự sinh, token được chọn ở bước trước trở thành input cho bước sau; lỗi có thể tích lũy. Vì vậy loss thấp hơn trên validation không tự động bảo đảm một đoạn tự sinh ít lặp hơn ở mọi cấu hình.''')
    r.h('5.2. Quy trình huấn luyện của nhóm')
    r.code('model.train()\nx, y = random_batch(train_ids, B=8, T=128)\noptimizer.zero_grad(set_to_none=True)\nlogits = model(x)\nloss = cross_entropy(logits, y)\nloss.backward()\nclip_grad_norm_(model.parameters(), max_norm=1.0)\noptimizer.step()', 'Mã giả vòng cập nhật; hàm thực tế ở src/train.py')
    r.table(['Thiết lập','Giá trị'],[
        ('Optimizer','AdamW; decay cho tensor từ hai chiều trở lên'),('Learning rate','0,0003, giữ nguyên trong lượt train bổ sung'),
        ('Betas / epsilon','(0,9; 0,999) / 1e−8'),('Weight decay / gradient clipping','0,01 / max norm 1,0'),
        ('Batch / context','8 / 128'),('Seed / thiết bị / thread','42 / CPU / 1 thread'),
        ('Lượt ban đầu','Tổng 1.000 optimizer step'),('Lượt bổ sung','Resume latest step 1.000 đến tổng step 5.000')])
    r.prose('''Một step là một lần optimizer cập nhật, không phải một epoch. Vì cửa sổ train được lấy ngẫu nhiên, tổng số lần một token được dùng không đồng đều. Với 8×128 target mỗi step, số lượt target được xử lý theo batch có thể tính được, nhưng không đồng nghĩa số token dữ liệu duy nhất hoặc một lượt quét tuần tự corpus.

Lượt bổ sung giữ kiến trúc, dữ liệu, learning rate và optimizer state; chỉ tách nơi lưu output/checkpoint. Model tốt nhất ban đầu ở step 900 được giữ nguyên, còn train tiếp bắt đầu từ latest step 1.000. Model tốt nhất của lượt mới được chọn ở step 4.700, không phải mặc định lấy checkpoint cuối step 5.000.''')
    r.h('5.3. Validation và lựa chọn checkpoint')
    r.prose('''Cứ 100 step, code đánh giá train prefix và 4.096 target validation, lưu train_eval_loss, validation_loss, validation_ppl và số target. Khi validation loss thấp hơn mức tốt nhất trước đó, best.pt được cập nhật; latest.pt chứa trạng thái tại lượt lưu gần nhất. File checkpoint gồm trọng số, optimizer, cấu hình, tokenizer, step, checksum corpus và RNG để phục vụ resume.

Loss được cộng theo NLL rồi chia tổng số target, không lấy trung bình không trọng số giữa các chunk. Đo cuối trên toàn validation có thể khác đo prefix 4.096 target dù dùng cùng checkpoint. Cả hai được nêu phạm vi rõ trong Chương 7.

Resume gốc yêu cầu cùng cấu hình, tokenizer và dataset checksum. Đổi learning rate trong JSON không đủ để tạo một thử nghiệm fine-tune mới vì optimizer state có thể khôi phục learning rate cũ. Lượt train bổ sung trong báo cáo không đổi learning rate và không tìm cấu hình theo điểm overlap của bộ 100 prompt.''')
    r.h('5.4. Tiền huấn luyện, SFT và tối ưu theo ưu tiên')
    r.prose('''Tiền huấn luyện tự hồi quy dùng chuỗi văn bản và mục tiêu dự đoán token tiếp theo. Model nhóm thực hiện một bài toán ngôn ngữ quy mô nhỏ theo nguyên lý này; GPT-2 là model đã pretrained từ trước. Lượt nhóm train tiếp vẫn dùng cùng loss trên corpus, không phải SFT theo chỉ dẫn.

SFT (supervised fine-tuning) sử dụng ví dụ có chỉ dẫn/ngữ cảnh và phản hồi mong muốn để dạy cách trả lời. Thông thường loss được áp lên phần phản hồi theo thiết kế của pipeline. SFT khác prompting ở chỗ trọng số thay đổi. Chất lượng và phạm vi dữ liệu phản hồi ảnh hưởng trực tiếp hành vi học được [9].

RLHF thường dùng đánh giá ưu tiên của con người để học reward model, rồi tối ưu policy với ràng buộc tránh lệch quá xa policy tham chiếu. DPO dùng cặp phản hồi được ưu tiên và không được ưu tiên, tối ưu trực tiếp một mục tiêu dựa trên log-probability tương đối với model tham chiếu; không cần một vòng PPO và reward model tách riêng như pipeline RLHF phổ biến [10].

Nhóm chưa thu thập dữ liệu ưu tiên và chưa thực hiện SFT, RLHF hoặc DPO. Các nội dung này chỉ giải thích khoảng cách giữa một LM viết tiếp và model phục vụ người dùng; không được dùng để diễn giải các checkpoint hiện có như model đã alignment.''')

    r.h('Chương 6. Sinh văn bản và phương pháp đánh giá',1)
    r.h('6.1. Vòng sinh tự hồi quy')
    r.prose('''Prompt được encode thành ID và đưa vào model ở chế độ eval, không tính gradient. Tại mỗi bước lấy logits của vị trí cuối, áp quy tắc chọn token rồi nối ID được chọn vào chuỗi. Với model nhóm, nếu tổng chuỗi dài hơn context, chỉ 128 token gần nhất được dùng ở bước kế tiếp.

Custom generator dừng theo max_new_tokens, không có token EOS chuyên dụng trong vocabulary. GPT-2 có EOS và có thể dừng sớm. Khi đối chiếu Q3 gốc, mỗi model được phép sinh 100 token riêng nên số ký tự có thể rất khác. Bộ đánh giá bổ sung khắc phục khác biệt ngân sách bề mặt bằng cách chấm tối đa 64 ký tự completion ở cả hai model; quy trình được mô tả cụ thể trong Chương 7.''')
    r.h('6.2. Chiến lược chọn token')
    r.table(['Chiến lược / tham số','Cách hoạt động','Điều cần quan sát'],[
        ('Greedy','Chọn argmax logits mỗi bước.','Ổn định, có thể mắc vòng lặp; seed không thay kết quả nếu đường tính toán xác định.'),
        ('Sampling','Lấy mẫu từ phân phối xác suất.','Đa dạng giữa seed; cũng có thể sinh từ khó đọc hoặc lệch chủ đề.'),
        ('Temperature τ','Chia logits cho τ trước softmax, τ > 0.','τ nhỏ làm phân phối sắc hơn; τ lớn làm phẳng hơn, không bảo đảm tăng chất lượng.'),
        ('Top-k','Giữ các token có logits cao nhất, chuẩn hóa lại.','Giảm lựa chọn ít xác suất; k được hiểu theo vocabulary riêng của model.'),
        ('Top-p','Giữ tập nhỏ nhất theo xác suất tích lũy đạt p, chuẩn hóa lại.','Số ứng viên thay đổi theo ngữ cảnh; không đồng nhất với top-k cố định.')])
    r.equation('pᵢ(τ) = exp(zᵢ/τ) / Σⱼ exp(zⱼ/τ)')
    r.prose('''Trong Q2, mỗi thiết lập sampling chỉ thay một yếu tố so với sampling không lọc, τ = 1. Các seed 42,43,44 được dùng cho từng cấu hình, cùng prompt và checkpoint. Khi chọn greedy, temperature/top-k/top-p không tham gia chọn token; do đó không diễn giải các giá trị hiển thị mặc định thành bộ lọc đang được áp dụng.''')
    r.h('6.3. Zero-shot, few-shot và các cách thích nghi mô hình')
    r.prose('''Zero-shot cung cấp yêu cầu/ngữ cảnh mà không kèm ví dụ mẫu cho tác vụ trong prompt. Few-shot thêm một số cặp ví dụ để model suy ra mẫu trả lời trong ngữ cảnh. Cả hai không tự cập nhật trọng số. Ví dụ minh họa dưới đây chỉ giải thích định dạng prompt, chưa phải một phép thử có kết quả đo trên model nhóm.''')
    r.code('Zero-shot:\nPhân loại cảm xúc: "Bộ phim rất hay."\nChỉ trả lời: tích cực hoặc tiêu cực.\n\nFew-shot:\n"Tôi rất thích." -> tích cực\n"Tôi thất vọng." -> tiêu cực\n"Bộ phim rất hay." ->', 'Ví dụ lý thuyết về zero-shot và few-shot')
    r.table(['Cách thích nghi','Đầu vào bổ sung','Có cập nhật trọng số?','Trạng thái trong project'],[
        ('Prompting','Chỉ dẫn, ngữ cảnh, ví dụ trong prompt','Không','Có prompt viết tiếp; chưa benchmark zero/few-shot phân loại.'),
        ('Fine-tuning','Dữ liệu train của tác vụ hoặc miền','Có','Model nhóm train tiếp trên corpus; GPT-2 không fine-tune.'),
        ('RAG','Tài liệu được retriever lấy vào ngữ cảnh','Không nhất thiết ở bước sử dụng; retriever/generator có thể được huấn luyện','Chỉ trình bày lý thuyết, chưa xây kho truy xuất.')])
    r.prose('''RAG bổ sung thông tin từ một kho tài liệu thay vì buộc mọi kiến thức nằm trong tham số [8]. Điều này khác fine-tuning và không tự bảo đảm câu trả lời đúng nếu truy xuất hoặc diễn giải sai. Trong bài này, cần phân biệt ví dụ minh họa trên phần trình bày với các thí nghiệm thật đã được lưu output; không gán năng lực QA hoặc RAG cho model ký tự chỉ từ việc nhập prompt.''')
    r.h('6.4. Chỉ số và tiêu chí đánh giá')
    r.prose('''**Đánh giá chính — dự đoán ngôn ngữ.** Cross-Entropy Loss chấm xác suất model gán cho target thật; PPL = exp(Loss). Next-token accuracy là tỷ lệ argmax trùng target. Với model nhóm, đơn vị là ký tự. Loss/PPL càng thấp và accuracy càng cao là tốt hơn khi giữ nguyên dữ liệu, tokenizer và chính sách ngữ cảnh. Không chuyển PPL thành phần trăm accuracy và không so PPL giữa tokenizer ký tự với GPT-2 BPE.''')
    r.equation('PPL = exp(L) ; Accuracy_token = số target argmax đúng / tổng target')
    r.prose('''**Đánh giá mẫu tự sinh.** Độ mạch lạc xét khả năng các từ/câu nối tiếp có nghĩa; mức lặp xét các cụm lặp cục bộ và vòng lặp; độ bám prompt xét sự tiếp nối chủ đề hoặc định dạng hợp lý. Báo cáo đọc các mẫu có cấu hình rõ ràng, không gán điểm số ngữ nghĩa giả khi chưa có rubric và người chấm độc lập.

**Đánh giá có tham chiếu.** Bộ bổ sung dùng phần tiếp nối thật của văn bản làm một tham chiếu cho mỗi prompt. Các phép đo chỉ chấm completion, không tính prompt. Điểm overlap được tính trực tiếp từ output, không suy ra từ loss/PPL.''')
    r.table(['Chỉ số','Định nghĩa / cách diễn giải trong báo cáo'],[
        ('Accuracy trả lời đúng','Cần nhãn/đáp án và tiêu chí đúng–sai. Project chưa có benchmark QA; chỉ báo accuracy dự đoán token riêng.'),
        ('EM raw / normalized','Tỷ lệ khớp toàn bộ completion nguyên văn / toàn bộ danh sách token sau chuẩn hóa.'),
        ('Token-level F1','Trung bình điều hòa precision/recall của token từ trùng có tính số lần xuất hiện; macro trung bình từng mẫu.'),
        ('BLEU-4','Corpus modified n-gram precision bậc 1–4, trọng số 1/4, brevity penalty, không smoothing [5]. BLEU-1 báo bổ sung.'),
        ('ROUGE-1/2/L','Trùng unigram, bigram và LCS theo thứ tự, không bắt buộc liên tiếp; báo macro F1 [6].')])
    r.equation('Precision = m/a ; Recall = m/b ; F1 = 2PR/(P+R)')
    r.prose('''Với m là số token trùng, a/b là số token dự đoán/tham chiếu. Scorer dùng chữ thường và regex [a-z0-9]+, không stemming và không bỏ mạo từ. Token chấm điểm là từ theo regex, khác token ký tự hoặc BPE của model. Với chuẩn hóa này, Token F1 và ROUGE-1 F1 trùng nhau nên không xem là hai bằng chứng độc lập.

EM/BLEU-4 có thể bằng 0 dù model tạo được văn bản khác tham chiếu. Đặc biệt BLEU-4 không smoothing bằng 0 khi thiếu bất kỳ bậc precision cần thiết. Các điểm này không tự đo sự thật hoặc tính hữu ích; không được gọi là điểm QA, dịch hoặc tóm tắt khi dữ liệu thực tế là viết tiếp. Kết quả, bộ mẫu và tham chiếu được trình bày trong Chương 7 và Phụ lục C.''')

    r.h('Chương 7. Triển khai, demo và kết quả thực nghiệm',1)
    r.h('7.1. Mã nguồn và hướng dẫn chạy')
    r.p('Repository: https://github.com/baochan24/Project_LLMs_Group4')
    r.p('Commit nền: '+head)
    r.prose('''Bản báo cáo sử dụng bản làm việc cục bộ có bổ sung scripts đánh giá và output sau commit nền, không mô tả toàn bộ thay đổi này như đã nằm trong commit trên. SHA-256 của các tệp nguồn thực tế và checkpoint được ghi ở Phụ lục B để khóa phiên bản thực nghiệm.

Luồng chạy là chuẩn bị môi trường → chuẩn bị dữ liệu nếu chưa có → nạp checkpoint hoặc train → evaluate → sinh mẫu Q2/Q3 → chấm bộ tham chiếu → mở demo. Các lệnh phải chạy từ thư mục Project_LLMs_Group4, không phải thư mục cha LLMs_Project; PowerShell không dùng dấu gạch chéo ngược cuối dòng để nối lệnh.''')
    r.table(['Đường dẫn','Vai trò'],[
        ('src/data.py, src/tokenizer.py','Tạo split, encode ký tự, batch và chunk đánh giá.'),
        ('src/attention.py, src/model.py','Causal attention và model nhỏ tự xây.'),
        ('src/train.py, src/evaluate.py, src/generate.py','Train/resume, NLL/PPL và chọn token.'),
        ('src/pretrained.py','Nạp GPT-2 và inference riêng.'),
        ('scripts/run_experiments.py','Runner Q2 và Q3; xuất JSON và đồ thị loss.'),
        ('scripts/evaluate_*','Đo accuracy và bộ continuation tham chiếu; không cập nhật trọng số.'),
        ('demo/','Giao diện local, backend Python; trực tiếp gọi model nhóm và đọc mẫu đã lưu.'),
        ('configs/, checkpoints/, outputs/','Cấu hình; trọng số/optimizer; log, JSON và hình kết quả.')])
    r.code('cd D:\\learn_DeepLearning\\LLMs_Project\\Project_LLMs_Group4\npython -m scripts.run_experiments --checkpoint checkpoints/improved/best.pt --with-pretrained --local-files-only\npython demo/server.py', 'Lệnh sử dụng checkpoint đã có; lệnh đầy đủ ở Phụ lục A')
    r.prose('''Checkpoint baseline và cải thiện nằm trên máy local, không mặc định đi kèm repository vì chính sách Git ignore. Cache GPT-2 cũng nằm ngoài thư mục project. Một máy mới cần checkpoint, dữ liệu xử lý và cache tương ứng hoặc chạy bước tải/tạo phù hợp. Không chạy train để ghi đè chỉ nhằm mở demo.''')
    r.h('7.2. Kịch bản demo')
    r.prose('''Demo mở tại http://127.0.0.1:8765 sau khi chạy python demo/server.py. Backend hiện mặc định nạp checkpoints/best.pt, tức model nhóm baseline step 900, không phải GPT-2 hoặc checkpoint improved. Vì vậy hình demo trực tiếp và các ví dụ CLI dùng improved phải được ghi đúng phiên bản; giao diện hiện tại không có bộ chọn checkpoint.

Kịch bản trình bày: nhập ROMEO: rồi xuống dòng; chạy greedy với 100 ký tự; sau đó chạy sampling với cùng prompt, số ký tự, seed 42, temperature 1, top-k 0, top-p 1. Ghi hai đầu ra và cấu hình cạnh nhau. Quan sát từng ký tự và top-5 xác suất; nhấn trình chiếu nếu cần. Các tab loss và đối chiếu GPT-2 trên giao diện đọc kết quả cũ từ outputs/, không phải live GPT-2 hoặc mặc định đọc outputs/improved/.

Để minh họa đúng checkpoint improved mà không sửa demo, dùng hai lệnh CLI dưới đây và đối chiếu hai output được lưu. Đây là lệnh inference, không train lại. Các mẫu kết quả dùng trong báo cáo lấy từ JSON đã đo của runner, không mô phỏng hiệu ứng gõ để thay kết quả model.''')
    r.code('python -m scripts.generate --checkpoint checkpoints/improved/best.pt --prompt "ROMEO:" --strategy greedy --max-new-tokens 100 --seed 42 --output outputs/improved/samples/demo_greedy.json\npython -m scripts.generate --checkpoint checkpoints/improved/best.pt --prompt "ROMEO:" --strategy sample --temperature 1 --top-k 0 --top-p 1 --max-new-tokens 100 --seed 42 --output outputs/improved/samples/demo_sampling.json', 'Hai lệnh demo improved; prompt ROMEO: không có xuống dòng trong ví dụ lệnh này')
    r.prose('''Nếu dùng các lệnh demo với ROMEO: không xuống dòng như trên, đầu ra có thể khác runner dùng ROMEO:\\n. Không trình bày chúng như cùng một prompt. Bảng Q2 ở mục 7.4 sử dụng chính xác prompt có xuống dòng trong file JSON.''')
    r.h('7.3. Q1 · Đánh giá quá trình học')
    r.prose('''Baseline train đến tổng step 1.000 và chọn best step 900. Lượt tiếp theo resume latest step 1.000 đến tổng 5.000, chọn best step 4.700 theo prefix validation loss. Kiến trúc, dữ liệu và learning rate không thay đổi. Bảng và đồ thị sau chấm 4.096 target mỗi mốc; không trộn các điểm này với bảng toàn validation ở phần tiếp theo.''')
    selected = [row for row in history if int(row['step']) in (0,100,500,900,1000)] + [row for row in extension if int(row['step']) in (2000,3000,4000,4700,5000)]
    r.table(['Step','Train eval loss','Validation loss','Validation PPL','Target'],[
        (row['step'],num(float(row['train_eval_loss']),6),num(float(row['validation_loss']),6),num(float(row['validation_ppl']),6),row['validation_tokens']) for row in selected])
    merged=history+extension
    fig,ax=plt.subplots(figsize=(9,3.8))
    ax.plot([int(x['step']) for x in merged],[float(x['train_eval_loss']) for x in merged],color='#28644b',label='Train evaluation loss')
    ax.plot([int(x['step']) for x in merged],[float(x['validation_loss']) for x in merged],color='#b07a27',label='Validation loss')
    ax.axvspan(1000,5000,color='#e8eef2',alpha=.6,label='Lượt huấn luyện bổ sung')
    for step in (900,4700):
        row=next(x for x in merged if int(x['step'])==step)
        ax.scatter(step,float(row['validation_loss']),color='#24475d',zorder=5)
        ax.annotate(f'best {step}',(step,float(row['validation_loss'])),xytext=(-35,15),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Optimizer step',ylabel='Cross-Entropy Loss',xlim=(0,5050))
    ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout()
    r.figure(fig,'Hình 7.1. Loss theo step trên cùng chính sách đánh giá 4.096 target; nguồn: hai CSV training.')
    r.h('7.3.1. Đánh giá dự đoán ngôn ngữ trên toàn validation',3)
    r.prose('''Đây là bảng kết quả chính của model nhóm: 111.539 target, cùng tokenizer và cùng chunk policy. Cross-Entropy Loss/PPL đánh giá xác suất token thật; accuracy là phép đo bổ sung ở mức ký tự, không phải tỷ lệ trả lời đúng câu hỏi.''')
    r.table(['Chỉ số','Baseline step 900','Cải thiện step 4.700'],[
        ('Cross-Entropy Loss ↓',num(old_acc['loss'],6),num(new_acc['loss'],6)),
        ('Perplexity ↓',num(old_acc['perplexity'],6),num(new_acc['perplexity'],6)),
        ('Next-token Accuracy ↑',num(old_acc['next_token_accuracy']*100,2)+'%',num(new_acc['next_token_accuracy']*100,2)+'%'),
        ('Target đúng / tổng',f"{old_acc['correct_tokens']} / {old_acc['tokens']}",f"{new_acc['correct_tokens']} / {new_acc['tokens']}")])
    r.prose('''Accuracy tăng 13,3460 điểm phần trăm theo số liệu chưa làm tròn. Loss/PPL giảm cho thấy model dự đoán target thật tốt hơn trên validation theo chính sách đã chọn. Tuy nhiên, ở step 5.000 train loss còn giảm nhưng prefix validation loss cao hơn step 4.700; do đó không dùng checkpoint cuối thay checkpoint tốt nhất chỉ vì train lâu hơn.

Q1 được trả lời trong phạm vi validation: model học được quy luật ký tự tốt hơn sau train bổ sung. Chưa có test giữ riêng để ước lượng tổng quát hóa độc lập và chưa có nhiều seed train để đo phương sai huấn luyện. Ba seed ở các bảng sinh là seed inference, không phải ba lượt train.''')
    r.h('7.4. Q2 · So sánh với mốc greedy')
    r.prose('''Q2 dùng checkpoint improved step 4.700, prompt ROMEO: kèm xuống dòng và ngân sách 100 ký tự mới. Sáu thiết lập được chạy với seed 42,43,44, tổng 18 mẫu. Greedy là mốc đọc mẫu; các biến thể sampling chỉ thay một tham số so với sampling cơ sở. Bảng sau ghi cấu hình hiệu lực, không coi seed làm greedy thay đổi.''')
    r.table(['Thiết lập','Chiến lược','Temperature','Top-k','Top-p','Seed'],[
        ('greedy','argmax','Không dùng','Không dùng','Không dùng','42,43,44'),
        ('sample_base','sample',1,0,1,'42,43,44'),('temperature_0.7','sample',.7,0,1,'42,43,44'),
        ('temperature_1.3','sample',1.3,0,1,'42,43,44'),('top_k_10','sample',1,10,1,'42,43,44'),('top_p_0.9','sample',1,0,.9,'42,43,44')])
    for setting in ('greedy','sample_base','temperature_0.7','temperature_1.3','top_k_10','top_p_0.9'):
        sample=next(s for s in q2 if s['setting']==setting and s['seed']==42)
        r.code(sample['text'],f'Mẫu Q2 — {setting}, seed 42; toàn bộ prompt + 100 ký tự mới')
    r.prose('''Mẫu greedy seed 42 cho thấy cụm “the shall” lặp nhiều lần. Sampling cơ sở phá vỡ vòng lặp cố định nhưng tạo các từ như “forkn” và các chuỗi khó đọc. Điều này minh họa đánh đổi giữa tính tập trung của phân phối và đa dạng đầu ra; đa dạng hơn chưa đồng nghĩa đúng hơn. Các mẫu nhiệt độ hoặc lọc khác phải được đọc trong chính ngữ cảnh đã lưu, không suy rộng một seed thành kết luận chất lượng cho mọi trường hợp.

Với cùng model và prompt, chiến lược sinh làm thay đổi hành vi quan sát được. Greedy không đủ để đánh giá toàn bộ năng lực, còn một output sampling dễ đọc cũng chưa chứng minh cấu hình đó tốt nhất. Danh mục 18 mẫu và đầu ra nguyên trạng được giữ ở Phụ lục B.''')
    r.h('7.5. Q3 · Đối chiếu với GPT-2 pretrained')
    r.prose('''Q3 gốc dùng cùng prompt ROMEO: kèm xuống dòng, sampling temperature 1, top-k 0, top-p 1, seed 42,43,44. Model nhóm sinh 100 ký tự, GPT-2 sinh tối đa 100 token BPE hoặc dừng EOS. Vì hai đơn vị token khác nhau, độ dài đoạn không tương đương; Q3 gốc chỉ là đối chiếu minh họa đầu ra, không phải thí nghiệm kiểm soát độ dài hoặc riêng quy mô.''')
    for pair in q3:
        seed=pair['custom']['seed']
        r.code(pair['custom']['text'],f'Q3 — custom step 4.700, seed {seed}, 100 token ký tự')
        r.code(pair['gpt2']['text'],f'Q3 — GPT-2 pretrained, seed {seed}, tối đa 100 token BPE')
    r.prose('''Ở seed 42, model nhóm tạo chuỗi có hình thức hội thoại nhưng nhiều từ không chuẩn; GPT-2 tạo một đoạn thuật ngữ kỹ thuật, chuyển khỏi bối cảnh tên nhân vật ROMEO. Vì vậy không kết luận GPT-2 luôn bám prompt tốt hơn chỉ vì từ ngữ có cấu trúc hơn. Prompt ngắn và model pretrained chưa instruction-tune có thể dẫn đến nhiều chủ đề khác nhau. Nhận xét này chỉ áp dụng các mẫu đã xem, không phải điểm hallucination hay đánh giá an toàn.

Để có đối chiếu định lượng cùng ngân sách ký tự, nhóm chạy thêm bộ 100 prompt sau. Bộ này tách riêng với ba cặp Q3 gốc; không trộn prompt, cấu hình hoặc số token của hai bộ.''')
    r.h('7.5.1. Thiết kế bộ tham chiếu bổ sung',3)
    r.prose('''Validation được chia thành các block đủ 192 ký tự; chọn đều 100 block không chồng lặp. Mỗi block có 128 ký tự prompt và 64 ký tự tiếp nối thật làm một tham chiếu. Các vị trí được cố định và dùng giống nhau cho baseline, improved và GPT-2. Bộ này thuộc validation của nhóm, không bảo đảm chưa xuất hiện trong pretraining GPT-2.

Mỗi model chạy greedy seed 42 và sampling seed 42,43,44 với temperature 0,8, top-k 20, top-p 0,9. Custom sinh 64 ID ký tự. GPT-2 dừng khi completion đạt ít nhất 64 ký tự rồi cắt đúng 64 ký tự đầu, có EOS và hard cap 256 BPE token. Trong 400 output GPT-2 đã đo không có output ngắn hơn 64 ký tự. Tham chiếu không được đưa vào input hoặc dùng chọn token.

Scorer giữ nguyên ở cả ba phiên bản. Tất cả điểm trong bảng là thang 0–100; ROUGE là macro F1; BLEU-4 là corpus BLEU không smoothing. Mỗi dòng dưới đây chấm 100 mẫu.''')
    r.table(['Model','Cấu hình','EM raw / norm.','Token F1','BLEU-4','R-1 / R-2 / R-L'],[
        (label,f"{entry['strategy']} / {entry['seed']}",f"{num(entry['summary']['exact_match_raw']*100)} / {num(entry['summary']['exact_match_normalized']*100)}",
         num(entry['summary']['token_f1']*100),num(entry['summary']['corpus_bleu']['bleu4']*100),
         ' / '.join(num(entry['summary'][k]['f1']*100) for k in ('rouge1','rouge2','rougeL')))
        for label,data in [('Custom 900',baseline),('Custom 4.700',improved),('GPT-2',gpt2)] for entry in data['runs']])
    r.h('7.5.2. Tổng hợp ba seed sampling và chẩn đoán điểm 0',3)
    rows=[]
    for label,data in [('Custom 900',baseline),('Custom 4.700',improved),('GPT-2',gpt2)]:
        runs=data['runs'][1:]
        rows.append((label,num(sum(x['summary']['token_f1'] for x in runs)/3*100),
                     num(sum(x['summary']['corpus_bleu']['bleu4'] for x in runs)/3*100),
                     num(sum(x['summary']['rouge2']['f1'] for x in runs)/3*100),
                     num(sum(x['summary']['rougeL']['f1'] for x in runs)/3*100)))
    r.table(['Model','Token F1 / R-1','BLEU-4','ROUGE-2','ROUGE-L'],rows)
    r.prose('''Các dòng trên lấy trung bình điểm theo seed, không tính lại một corpus BLEU trên 300 mẫu gộp. Model cải thiện tăng mức trùng từ so baseline; GPT-2 có mức trùng bigram cao hơn trong bộ này. Tuy nhiên không dùng những chênh lệch này để suy ra tác động riêng của số tham số hoặc độ đúng thông tin.''')
    r.table(['Model','Cấu hình','N-gram trùng bậc 1 / 2 / 3 / 4'],[
        (label,f"{entry['strategy']} / {entry['seed']}",' / '.join(str(v) for v in entry['summary']['corpus_bleu']['matched_ngrams']))
        for label,data in [('Custom 4.700',improved),('GPT-2',gpt2)] for entry in data['runs']])
    r.prose('''EM raw và EM normalized bằng 0 nghĩa là 0/100 completion khớp toàn bộ tham chiếu ở mỗi cấu hình. Model cải thiện có một số bigram trùng, còn GPT-2 có cả trigram trùng ở một số seed, nhưng không cấu hình nào có 4-gram trùng; BLEU-4 không smoothing vì vậy vẫn bằng 0. Đây là điểm đã đo, không phải không tính được. Một tham chiếu duy nhất và yêu cầu khớp 64 ký tự là điều kiện nghiêm ngặt cho tác vụ mở.

Điểm 0 không tự chứng minh khả năng sinh văn bản dài yếu hoặc giới hạn cố định của GPT-2. Nhận xét hạn chế chất lượng cần dựa thêm vào output thật; với custom, các ví dụ Q2 có vòng lặp và lỗi từ trực tiếp. Với GPT-2, ví dụ Q3 có lệch chủ đề. Hai loại bằng chứng không được đánh tráo cho nhau.''')
    r.h('7.5.3. Đánh giá dự đoán token riêng của GPT-2',3)
    t=gpt2['teacher_forced']
    r.table(['Chỉ số native BPE của GPT-2','Kết quả'],[
        ('Tổng target BPE',t['tokens']),('Target BPE argmax đúng',t['correct_tokens']),
        ('Next-BPE-token accuracy',num(t['next_token_accuracy']*100,4)+'%'),
        ('Cross-Entropy Loss / BPE token',num(t['loss'],6)),('Perplexity / BPE token',num(t['perplexity'],6))])
    r.prose('''Phép đo mã hóa lại toàn văn bản validation bằng GPT-2 BPE và dùng chunk 128 BPE token, reset context mỗi chunk, bỏ target đầu. Không đặt bảng này vào cùng một thang xếp hạng với accuracy/PPL theo ký tự của custom: đơn vị token và lượng ngữ cảnh khác nhau. GPT-2 trong project chỉ inference, không được fine-tune trên Tiny Shakespeare.''')
    r.h('7.6. Tổng hợp kết quả')
    r.table(['Câu hỏi','Thiết lập','Kết quả','Nhận xét'],[
        ('Q1','Cùng custom; train tổng 1.000→5.000; full validation cố định.','Loss 2,409205→1,940076; PPL 11,125114→6,959282; accuracy 29,36%→42,71%.','Dự đoán ký tự cải thiện; chưa có test độc lập hoặc nhiều seed train.'),
        ('Q2','Custom step 4.700; ROMEO:\\n; 100 ký tự; sáu cấu hình × ba seed.','18 output đã lưu. Greedy có vòng lặp; sampling đa dạng hơn nhưng còn lỗi từ.','Decoding thay đổi đầu ra; chưa chấm rubric mạch lạc nên không tuyên bố một cấu hình tốt nhất.'),
        ('Q3','Ba cặp cùng prompt; bổ sung bộ 100 prompt × bốn cấu hình / model.','GPT-2 có các cụm từ trùng tham chiếu; EM/BLEU-4 vẫn 0 trong bộ đo; điểm F1/ROUGE đầy đủ ở 7.5.','Không đồng nhất overlap với chất lượng ngữ nghĩa; khác dữ liệu, tokenizer và pretraining nên không cô lập tác động quy mô.')])
    r.h('7.7. Phân tích lỗi và giới hạn')
    r.table(['Mẫu / cấu hình','Bằng chứng trong output','Phân tích trong phạm vi quan sát'],[
        ('Q2 improved; greedy; seed 42; ROMEO:\\n; 100 ký tự','“the shall the shall” xuất hiện lặp nhiều lần.','Vòng argmax tự củng cố một cụm xác suất cao; không đồng nghĩa mọi sampling cũng mắc đúng vòng này.'),
        ('Q2 improved; sample_base; τ=1, k=0, p=1, seed 42','“I forkn: ing … modan …”','Chuỗi gần hình thức tiếng Anh nhưng từ không chuẩn; cho thấy hạn chế học ở mức từ/ngữ nghĩa từ model ký tự nhỏ.'),
        ('Q3 GPT-2; sampling τ=1, k=0, p=1, seed 42; ROMEO:\\n','“CIS 903 Request Details” và nội dung kỹ thuật thay vì hội thoại kịch.','Lệch chủ đề so kỳ vọng từ tên nhân vật; không chứng minh câu văn sai sự thật hoặc mọi prompt đều lệch.'),
        ('Bộ tham chiếu; greedy, 64 ký tự, 100 prompt','EM 0/100 ở cả ba phiên bản.','Không khớp hoàn toàn phần tiếp nối duy nhất; cần đọc thêm ngữ nghĩa, không kết luận không có năng lực sinh.')])
    r.prose('''**Giới hạn dữ liệu và mô hình.** Corpus nhỏ, miền kịch tiếng Anh và vocabulary ký tự hạn chế khác xa bài toán trợ lý đa nhiệm. Custom chỉ có hai block và context 128 ký tự. Trong các mẫu đã quan sát, lỗi từ và vòng lặp vẫn tồn tại sau khi loss giảm. Không có dữ liệu QA/dịch/tóm tắt nên chưa có kết luận về những năng lực đó.

**Giới hạn thiết kế.** Validation được dùng chọn checkpoint; bộ tham chiếu cũng nằm trong validation. Chưa có test độc lập, chưa đo độ tin cậy hoặc khoảng tin cậy và chưa có nhiều seed train. Q2/Q3 chỉ có số prompt và seed hữu hạn; prompt ROMEO: ngắn không đại diện mọi ngữ cảnh. Một phần tiếp nối tham chiếu không bao trùm mọi cách viết tiếp hợp lý.

**Giới hạn đối chiếu.** GPT-2 khác cả tokenizer, dữ liệu, quy mô và lịch sử pretraining; chưa kiểm tra corpus Shakespeare có trùng dữ liệu pretraining của GPT-2 hay không. Q3 gốc không cùng ngân sách ký tự, còn bộ bổ sung cùng ký tự nhưng cùng top-k không mang cùng ý nghĩa giữa vocabularies. PPL/accuracy theo BPE không so trực tiếp với ký tự.

**Giới hạn đánh giá chất lượng.** Báo cáo chưa có người chấm độc lập hoặc DeepEval/G-Eval cho mạch lạc, faithfulness hay hallucination. Unit test phần mềm kiểm tra mask/shifting/checkpoint không phải tỷ lệ pass của model sinh mã. Demo hiển thị thời gian một lượt nhưng chưa có benchmark TTFT/throughput/RAM theo nhiều lần đo; không gán các số đó như đã có.''')

    r.h('Kết luận',1)
    r.prose('''Q1: model nhóm đã cải thiện khả năng dự đoán ký tự trên validation sau huấn luyện bổ sung. Bằng chứng chính là loss/PPL giảm và accuracy tăng trên cùng 111.539 target, với checkpoint tốt nhất được chọn theo tiêu chí đã định. Kết quả không được coi là test độc lập hoặc chứng minh năng lực chatbot.

Q2: khi giữ checkpoint, prompt và ngân sách sinh, greedy và các biến thể sampling tạo hành vi khác nhau. Greedy trong mẫu có lặp rõ; sampling giảm vòng cố định nhưng còn từ sai và chuỗi khó đọc. Các ví dụ cho thấy chọn token là một phần của chất lượng đầu ra, không thay cho việc học trọng số tốt.

Q3: GPT-2 pretrained và custom tạo các đầu ra khác nhau trên cùng prompt; GPT-2 không phải model nhóm đã fine-tune. Bộ 100 prompt chung cho phép đối chiếu mức trùng tham chiếu nhưng không cô lập tác động quy mô hoặc đo đúng–sai kiến thức. EM/BLEU-4 bằng 0 được giữ như kết quả quan sát, không gọi là giới hạn cố định của GPT-2.

Nhóm đạt mục tiêu triển khai và giải thích pipeline decoder-only, ghi nhận thực nghiệm và xây demo local. Hướng tiếp theo là tạo test độc lập, chấm chất lượng mẫu theo rubric ẩn tên model và đo hiệu quả thực thi. Chỉ cân nhắc thay kiến trúc, tokenizer hoặc thêm dữ liệu sau khi xác định câu hỏi và ngân sách thí nghiệm; không tiếp tục train chỉ để làm mọi điểm khác 0.''')

    r.h('Tài liệu tham khảo',1)
    references=[
        ('[1] Vaswani và cộng sự (2017). Attention Is All You Need.','https://arxiv.org/abs/1706.03762'),
        ('[2] Radford và cộng sự (2019). Language Models are Unsupervised Multitask Learners.','https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf'),
        ('[3] Dubey và cộng sự (2024). The Llama 3 Herd of Models.','https://arxiv.org/abs/2407.21783'),
        ('[4] Hugging Face. GPT-2 model card và implementation documentation.','https://huggingface.co/openai-community/gpt2'),
        ('[5] Papineni và cộng sự (2002). BLEU: a Method for Automatic Evaluation of Machine Translation.','https://aclanthology.org/P02-1040/'),
        ('[6] Lin (2004). ROUGE: A Package for Automatic Evaluation of Summaries.','https://aclanthology.org/W04-1013/'),
        ('[7] Hugging Face. Perplexity of fixed-length models.','https://huggingface.co/docs/transformers/en/perplexity'),
        ('[8] Lewis và cộng sự (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.','https://arxiv.org/abs/2005.11401'),
        ('[9] Ouyang và cộng sự (2022). Training language models to follow instructions with human feedback.','https://arxiv.org/abs/2203.02155'),
        ('[10] Rafailov và cộng sự (2023). Direct Preference Optimization: Your Language Model is Secretly a Reward Model.','https://arxiv.org/abs/2305.18290'),
        ('[11] Karpathy. char-rnn, Tiny Shakespeare data.','https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare'),
        ('[12] Nhóm 4. Mã nguồn và dữ liệu thực nghiệm Project_LLMs_Group4; bản local và hash tại Phụ lục B.','https://github.com/baochan24/Project_LLMs_Group4'),
        ('[13] Hugging Face. Official SQuAD evaluation script; tham khảo phân biệt EM/F1 kiểu QA với scorer viết tiếp của nhóm.','https://github.com/huggingface/evaluate/blob/main/metrics/squad/compute_score.py')]
    references.append(('[14] Meta. Official Llama 3 implementation; normalization, attention và feed-forward.','https://github.com/meta-llama/llama3/blob/main/llama/model.py'))
    for title,url in references:
        r.p(title)
        r.p(url)

    r.h('Phụ lục A. Cài đặt và lệnh chạy đầy đủ',1)
    r.prose('''Các lệnh dưới đây chạy bằng PowerShell từ thư mục Project_LLMs_Group4. Dùng checkpoint có sẵn để xem kết quả; các lệnh train chỉ dành cho tái lập có chủ đích và có thể ghi output. Cần lưu bản sao checkpoint/output trước khi tái lập baseline. GPT-2 local-files-only yêu cầu cache đã tồn tại.''')
    r.code('cd D:\\learn_DeepLearning\\LLMs_Project\\Project_LLMs_Group4\npython -m venv .venv\n.\\.venv\\Scripts\\Activate.ps1\npython -m pip install -r requirements.txt\npython -m pip install transformers huggingface_hub\npython -m pip install -r requirements-dev.txt\npython -m scripts.prepare_data','A.1. Cài đặt môi trường và chuẩn bị dữ liệu nếu máy chưa có')
    r.prose('''requirements.txt hiện liệt kê torch và matplotlib; GPT-2 cần thêm Transformers và các phụ thuộc tương ứng. Môi trường đo bổ sung đã ghi Python 3.13.7, PyTorch 2.14.1+cpu, Transformers 5.22.2. Lượt baseline cũ ghi PyTorch 2.15.0+cpu. Sự khác nhau môi trường cần được giữ trong hồ sơ; không khẳng định bitwise reproducibility giữa mọi phiên bản/phần cứng.''')
    r.code('python -m scripts.train --config configs/baseline.json --steps 1000\npython -m scripts.improve_model --steps 5000','A.2. Tái lập train; không chạy lại trên kết quả cần bảo toàn')
    r.prose('''improve_model.py tạo bản resume tách thư mục từ latest baseline và từ chối ghi đè khi đã có checkpoints/improved/latest.pt. configs/improved.json giữ training.steps = 1000 từ cấu hình gốc, nhưng tổng mục tiêu 5000 được truyền qua tham số --steps và ghi trong provenance. Không đọc riêng trường training.steps để kết luận lượt bổ sung chỉ train 1000 step.''')
    r.code('python -m scripts.evaluate_token_accuracy --max-tokens 111539 --output outputs/metrics/token_accuracy_full_validation.json\npython -m scripts.evaluate_token_accuracy --checkpoint checkpoints/improved/best.pt --max-tokens 111539 --output outputs/improved/metrics/token_accuracy_full_validation.json\npython -m scripts.run_experiments --checkpoint checkpoints/improved/best.pt --with-pretrained --local-files-only\npython -m scripts.evaluate_continuations\npython -m scripts.evaluate_continuations --checkpoint checkpoints/improved/best.pt --output outputs/improved/metrics/continuation_evaluation.json\npython -m scripts.evaluate_gpt2_reference','A.3. Đánh giá định lượng và tạo mẫu Q2–Q3')
    r.code('python -m scripts.run_q3_extended\npython demo/server.py\npython -m pytest -q','A.4. Tùy chọn: Q3 extended, demo và unit test')
    r.prose('''Q3 extended dùng prompt JULIET và cấu hình riêng; không được gộp vào bảng 100 prompt chung. Lệnh pytest là cách chạy test trong môi trường có pytest, không khẳng định toàn bộ suite đã chạy lại ở lượt xuất báo cáo. Các kiểm tra metric và budget đã được chạy trực tiếp trong quá trình bổ sung đánh giá. Muốn xuất lại Word cần python-docx và matplotlib, sau đó chạy python -m scripts.export_report_word.''')

    r.h('Phụ lục B. Cấu hình, checkpoint, prompt, seed và output',1)
    r.h('B.1. Định danh dữ liệu, phiên bản và môi trường')
    r.p('Commit nền: '+head)
    r.p('Corpus SHA-256: '+meta['sha256'])
    r.p('Baseline checkpoint SHA-256: '+old_acc['checkpoint_sha256'])
    r.p('Improved checkpoint SHA-256: '+new_acc['checkpoint_sha256'])
    r.p('GPT-2 revision: '+str(gpt2['revision']))
    r.p('GPT-2 weights SHA-256: '+gpt2['weights_sha256'])
    r.table(['Bộ kết quả','Môi trường / nguồn'],[
        ('Baseline train','outputs/environment.json; Python 3.13.7; PyTorch 2.15.0+cpu; CPU.'),
        ('Train bổ sung','outputs/improved/environment.json; Python 3.13.7; PyTorch 2.14.1+cpu; CPU.'),
        ('Đánh giá GPT-2',json.dumps(gpt2['environment'],ensure_ascii=False))])
    r.h('B.2. Cấu hình và checkpoint')
    r.code(json.dumps(config,ensure_ascii=False,indent=2),'Cấu hình baseline thực tế')
    r.table(['Checkpoint','Ý nghĩa','Step'],[
        ('checkpoints/best.pt','Best của baseline theo prefix validation loss',900),
        ('checkpoints/latest.pt','Điểm resume của lượt baseline',1000),
        ('checkpoints/improved/best.pt','Best của lượt train bổ sung',4700),
        ('checkpoints/improved/latest.pt','Checkpoint cuối lượt bổ sung',5000)])
    r.h('B.3. Toàn bộ 18 output Q2 của checkpoint improved')
    for s in q2:
        label=f"{s['setting']} | seed {s['seed']} | strategy {s['strategy']} | τ={s['temperature']}, k={s['top_k']}, p={s['top_p']}"
        r.code(s['text'],label)
    r.h('B.4. Danh mục tệp bằng chứng và hash mã nguồn')
    r.table(['Tệp','Nội dung'],[
        ('outputs/metrics/training.csv','Log baseline step 0–1000.'),('outputs/improved/metrics/training.csv','Log train bổ sung step 1100–5000.'),
        ('outputs/improved/provenance.json','Nguồn resume, hash latest ban đầu và tổng step mục tiêu.'),
        ('outputs/metrics/continuation_evaluation.json','400 output baseline và điểm từng mẫu.'),
        ('outputs/improved/metrics/continuation_evaluation.json','400 output improved và điểm từng mẫu.'),
        ('outputs/metrics/gpt2_reference_evaluation.json','400 output GPT-2, BPE ID, cấu hình và native teacher metrics.'),
        ('outputs/improved/samples/q3_comparison.json','Ba cặp Q3 được chép nguyên trạng ở mục 7.5.'),
        ('docs/Ket_Qua_Cai_Thien_Model.json','Tóm tắt trước/sau, log, hash.'),('docs/Ket_Qua_Doi_Chieu_GPT2.json','Tóm tắt ba phiên bản và teacher metrics GPT-2.')])
    r.prose('''Raw output và checkpoint có thể đang bị Git ignore. Báo cáo chứa các số liệu chính và bộ tham chiếu; không tuyên bố toàn bộ tệp local đã được đẩy lên GitHub. Hash sau khóa nội dung source khi xuất báo cáo, không bao gồm chính file xuất Word hoặc các thay đổi phát sinh về sau.''')
    manifest=[]
    for folder in ('src','scripts','demo','configs'):
        for path in sorted((ROOT/folder).glob('*')):
            if path.is_file() and path.suffix in ('.py','.json','.js','.css','.html') and path.name!='export_report_word.py':
                manifest.append((path.relative_to(ROOT).as_posix(),digest(path)))
    for path,sha in manifest:
        r.p(path, bold=True)
        p=r.p(sha)
        for run in p.runs: run.font.size=Pt(9)

    r.h('Phụ lục C. Bộ câu thử, tham chiếu và tệp điểm đánh giá',1)
    r.h('C.1. Quy tắc và danh mục 100 mẫu')
    r.prose('''Đây là bộ prompt viết tiếp, không phải bộ câu hỏi QA. Mỗi mẫu gồm 128 ký tự prompt và 64 ký tự tiếp nối thật. Vị trí là chỉ số ký tự bắt đầu trong split validation đã encode. Các prompt/tham chiếu được chép nguyên trạng từ JSON baseline đã dùng cho cả ba phiên bản. Giữ cả ký tự xuống dòng; không sửa chính tả hoặc ghép lại từ bị cắt ở biên.

Các cấu hình chấm: greedy seed 42; sampling temperature 0,8, top-k 20, top-p 0,9 với seed 42/43/44. Scoring: lowercase ASCII word regex, macro F1/ROUGE, corpus BLEU-4 không smoothing. Bảng điểm đầy đủ cho từng mẫu nằm trong các JSON được định danh ở C.2; các bảng tổng hợp đã đưa vào 7.5.''')
    references=baseline['runs'][0]['samples']
    for i,s in enumerate(references,1):
        r.h(f'C.1.{i:03d}. Mẫu {i} — vị trí validation {s["start"]}',3)
        r.code(s['prompt'],'Prompt — 128 ký tự')
        r.code(s['reference'],'Tham chiếu — 64 ký tự')
    r.h('C.2. Tệp điểm và kiểm chứng phép tính')
    for label, path in [('Baseline','outputs/metrics/continuation_evaluation.json'),('Improved','outputs/improved/metrics/continuation_evaluation.json'),('GPT-2','outputs/metrics/gpt2_reference_evaluation.json')]:
        r.p(label+': '+path, bold=True)
        r.p('SHA-256: '+digest(ROOT/path))
    r.prose('''Mỗi JSON gồm danh mục runs và samples. Sample có start, prompt, reference, prediction và scores; summary lưu macro EM/F1/ROUGE và các bộ đếm corpus BLEU. JSON GPT-2 lưu thêm generated_bpe_tokens và decoded_before_character_cut để kiểm tra giới hạn ký tự. Báo cáo không thay điểm 0 bằng nhãn “chưa đo”.

Đã đối chiếu tính nhất quán của 400 output mỗi model ở các lượt đánh giá, tính lại điểm từ text và đối chiếu số liệu chính với file JSON. Test metric bao gồm trùng hoàn toàn, không trùng, token lặp, thứ tự LCS, clipping và brevity penalty; test budget GPT-2 bảo đảm chỉ đếm completion chứ không đếm prompt. Các kiểm tra này xác nhận đường chấm trong điều kiện đã kiểm tra, không thay thế đánh giá ngữ nghĩa bởi con người.''')
    r.toc(toc_anchor)
    r.doc.core_properties.title='Mô hình ngôn ngữ lớn: Transformer decoder-only và thực nghiệm Tiny Shakespeare'
    r.doc.core_properties.author='Nhóm 4'
    r.doc.core_properties.subject='Báo cáo học phần Học sâu theo outline 7 chương'
    r.doc.core_properties.keywords='LLMs, Transformer, Tiny Shakespeare, GPT-2, Loss, Perplexity'
    r.doc.save(OUT)
    # Machine-readable export record stores actual measured values, not model claims.
    record=dict(output=OUT.name,source_commit=head,source_manifest=dict(manifest),
                baseline_accuracy=old_acc,improved_accuracy=new_acc,
                chapter_count=7,reference_sample_count=len(references),q2_sample_count=len(q2),q3_pair_count=len(q3),
                headings=[title for title,_,_ in r.headings],docx_sha256=digest(OUT))
    (ROOT/'docs/Bao_Cao_LLMs_Outline_Moi_Export.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print('EXPORTED',OUT)
    print('HEADINGS',len(r.headings),'TABLES',len(r.doc.tables),'PARAGRAPHS',len(r.doc.paragraphs),'BYTES',OUT.stat().st_size)
    return OUT


if __name__=='__main__':
    run()
