# Chương 8. Thực nghiệm của nhóm

## 8.1. Thiết kế [TN]

Thực nghiệm kiểm tra một mô hình ngôn ngữ tự hồi quy cấp ký tự do nhóm tự triển khai và dùng GPT-2 pretrained làm đối chiếu minh họa. Các kết quả bên dưới lấy từ CSV, JSON và metadata đã lưu của dự án Project_LLMs_Group4. Outline ghi snapshot commit 99809120fcbb6b8e6cd28dd58f194f4bc39bb459. Bản mã nguồn dùng để trích dẫn là bản sao cục bộ, thiếu lịch sử Git để xác minh độc lập commit đó.

| Câu hỏi | Điều thay đổi | Bằng chứng |
|---|---|---|
| **Q1. Mô hình học được gì khi train?** | Số optimizer step của cùng một lượt train. | Train eval loss, validation loss và PPL. |
| **Q2. Decoding ảnh hưởng đầu ra ra sao?** | Chiến lược sinh, temperature, top-k hoặc top-p và seed sinh. | 18 mẫu trên cùng custom checkpoint. |
| **Q3. GPT-2 tạo đầu ra thế nào trong đối chiếu minh họa?** | Mô hình, tokenizer và thiết lập sinh được ghi theo từng mẫu. | Ba cặp mẫu trên prompt ROMEO và chín mẫu GPT-2 trên prompt JULIET. |

~~~mermaid
flowchart TD
    A["Tiny Shakespeare"] --> B["Chia tập và mã hóa ký tự"]
    B --> C["Train decoder-only"]
    C --> D["CSV loss và PPL"]
    C --> E["Checkpoint theo validation loss"]
    E --> F["Custom · sinh theo cấu hình"]
    G["GPT-2 pretrained"] --> H["GPT-2 · sinh theo cấu hình"]
    F --> I["JSON mẫu sinh"]
    H --> I
~~~

## 8.2. Cấu hình custom model [TN]

Dữ liệu Tiny Shakespeare từ karpathy/char-rnn giữ nguyên chữ hoa, dấu câu và xuống dòng. Sau khi chia tuần tự theo tỷ lệ xấp xỉ 90/10, metadata ghi **1.003.854 token train** và **111.540 token validation**. Tokenizer học vocabulary từ phần train và dùng ID 0 cho ký tự ngoài vocabulary. Vocabulary gồm **65 ký tự và UNK**, tổng cộng **66 ID**. Checksum corpus có trong phần 8.B.

| Thành phần | Thiết lập |
|---|---|
| Kiến trúc | Decoder-only Pre-LN, embedding vị trí học được, GELU, weight tying |
| Số block, số head, chiều mỗi head | 2, 4, 32 |
| Hidden size, FFN, context | 128, 512, 128 token ký tự |
| Dropout, số tham số | 0,1 và 421.632 |
| Batch size, optimizer steps | 8 và 1.000 |
| AdamW | Learning rate 0,0003, betas 0,9 và 0,999, epsilon 10⁻⁸, weight decay 0,01 cho nhóm tham số từ 2 chiều, gradient clip 1,0 |
| Scheduler và thiết bị | Learning rate cố định, CPU, FP32, seed train 42, một luồng PyTorch |
| Mốc đánh giá | Mỗi 100 bước, có mốc 0, giới hạn 4.096 target token mỗi split mỗi lần đo |
| Môi trường ghi nhận | Windows 11, Python 3.13.7, PyTorch 2.15.0+cpu |

## 8.3. Code cốt lõi và cách chạy [TN]

| Bước | Mã nguồn trong phần 8.A | Tạo ra gì? |
|---|---|---|
| Chuẩn bị dữ liệu | src/data.py, src/tokenizer.py, scripts/prepare_data.py | Các tập token, vocabulary và metadata. Cửa sổ có T + 1 token được cắt thành input và target lệch một vị trí. |
| Tính logits | src/attention.py, src/model.py | Causal attention và decoder trả logits theo từ vựng cho các vị trí đầu vào. |
| Huấn luyện | src/train.py, scripts/train.py | Cross-entropy, backward, gradient clipping, AdamW, CSV và checkpoint. |
| Đánh giá | src/evaluate.py, scripts/evaluate.py | Tổng NLL chia theo số target thực tế, rồi lấy hàm mũ để tính PPL. |
| Sinh và đối chiếu | src/generate.py, src/pretrained.py, scripts/generate.py, scripts/run_experiments.py, scripts/run_q3_extended.py | Các mẫu JSON ghi prompt, cấu hình và văn bản sinh. |
| Vẽ và kiểm thử | src/visualize.py, tests/ | Biểu đồ từ CSV và các kiểm tra hành vi mã nguồn. |

Các lệnh dưới đây chạy từ thư mục gốc repo sau khi đã cài các phụ thuộc phù hợp và có corpus gốc. Tải Tiny Shakespeare vào data/raw/input.txt theo URL trong metadata. Chạy trong một bản sao riêng nếu muốn giữ nguyên các kết quả đã lưu.

~~~bash
python -m scripts.prepare_data --raw data/raw/input.txt --output data/processed
python -m scripts.train --config configs/baseline.json
python -m scripts.run_experiments --checkpoint checkpoints/best.pt
python -m scripts.run_experiments --checkpoint checkpoints/best.pt --with-pretrained
python -m scripts.run_q3_extended
python -m pytest -q
~~~

Lệnh có --with-pretrained cần checkpoint GPT-2 tải được hoặc đã có trong cache. Bản nguồn cục bộ dùng cho chương này có mã nguồn và các bản ghi đánh giá. Corpus gốc, tensor đã xử lý và checkpoint nhị phân cần được chuẩn bị theo pipeline trên. Đánh giá bằng scripts.evaluate là lượt đo riêng trên toàn bộ target có thể chấm của validation, nên cần phân biệt với giới hạn 4.096 target trong CSV huấn luyện.

## 8.4. Kiểm chứng tính đúng [TN]

| Nhóm kiểm tra | Mục đích |
|---|---|
| test_data.py | Kiểm tra tách dữ liệu và vocabulary, bảo toàn văn bản, input–target shifting, chunk đánh giá và giới hạn số target. |
| test_attention.py | Kiểm tra causal mask và đối chiếu attention với triển khai tham chiếu PyTorch. |
| test_model.py | Kiểm tra shape, số tham số, weight tying, bất biến logits quá khứ khi đổi token tương lai, backward và checkpoint. |
| test_train.py | Kiểm tra optimizer không lặp tham số, khôi phục trạng thái, chạy liên tục so với resume và chọn lại best snapshot. |

Tôi đã đọc các test để xác nhận phạm vi kiểm tra. Các test chưa được chạy lại trong môi trường soạn chương. Số liệu và mẫu bên dưới được lấy từ kết quả đã lưu.

## 8.5. Q1. Quá trình học [TN]

| Step | Train eval loss | Validation loss | Validation PPL |
|---:|---:|---:|---:|
| 0 | 4,182068 | 4,190625 | 66,064074 |
| 100 | 2,671153 | 2,677279 | 14,545464 |
| 200 | 2,591632 | 2,572193 | 13,094512 |
| 300 | 2,540835 | 2,514442 | 12,359709 |
| 400 | 2,510121 | 2,500728 | 12,191362 |
| 500 | 2,491099 | 2,498260 | 12,161314 |
| 600 | 2,473204 | 2,467543 | 11,793430 |
| 700 | 2,451295 | 2,447718 | 11,561927 |
| 800 | 2,459250 | 2,451607 | 11,606985 |
| 900 | 2,440160 | 2,422787 | 11,277247 |
| 1000 | 2,424880 | 2,423902 | 11,289830 |

**Step 900** có validation loss thấp nhất trong 11 mốc đã ghi. **Step 1.000** là mốc cuối. Validation PPL giảm từ **66,064074** ở step 0 xuống **11,289830** ở step 1.000. Phép đo dùng 4.096 target token mỗi mốc và reset ngữ cảnh ở biên chunk. Kết quả thể hiện sự cải thiện về dự đoán token trên phần dữ liệu được đo. Train eval loss là loss đo theo quy trình đánh giá trên tập train. CSV ở phần 8.B còn có loss của batch cập nhật.

Hai mẫu greedy trước và sau train được lưu riêng. Trước train có chuỗi ký tự rời lặp dài. Sau train, mô hình tạo các cụm có vẻ giống từ nhưng vẫn lặp “the”. Hai mẫu có giới hạn sinh khác nhau (100 và 200 token), nên chỉ dùng để quan sát kiểu đầu ra, không dùng để định lượng thay đổi mức lặp.

## 8.6. Q2. Decoding trên cùng checkpoint [TN]

Prompt là ROMEO: kèm xuống dòng, checkpoint ghi trong JSON là checkpoints/best.pt và mỗi lượt dùng 100 token mới. Sáu thiết lập là greedy, sampling cơ sở, temperature 0,7, temperature 1,3, top-k 10 và top-p 0,9. Mỗi thiết lập có ba seed sinh 42, 43, 44. Đây là seed suy luận trên cùng một checkpoint.

Ba mẫu greedy giống nhau và lặp “the”. Các mẫu sampling thay đổi theo seed và thiết lập, với nhiều cụm giống tiếng Anh nhưng chưa tạo đoạn văn mạch lạc trong các mẫu đã lưu. Phần 8.B hiển thị đủ 18 mẫu và ID token tương ứng trong JSON gốc.

## 8.7. Q3. Custom model và GPT-2 pretrained [TN]

Ba cặp mẫu dùng cùng prompt ROMEO: và cùng ngân sách tối đa 100 token. GPT-2 dùng tokenizer riêng và chỉ chạy suy luận. Ở seed 42, custom model sinh cụm giống lời thoại nhưng nhiều từ khó đọc. GPT-2 tạo câu dễ đọc hơn ở các đoạn trích nhưng chuyển sang nội dung kỹ thuật, lệch hướng viết tiếp lời thoại. Cùng giới hạn số token có thể cho độ dài ký tự khác nhau.

Q3 Extended giữ GPT-2 và dùng prompt JULIET: kèm câu “What light through yonder window breaks?”. Có 9 mẫu từ greedy, sampling temperature 0,7 và sampling temperature 1,0, mỗi cấu hình chạy ba seed. Cả ba mẫu greedy lặp “I'm not sure.”. Sampling có thể tạo lời thoại khác, đổi nhân vật hoặc chuyển chủ đề. Q3 và Q3 Extended có nhiều yếu tố khác nhau, nên các kết quả chỉ mô tả các mẫu lưu được. So sánh custom model với GPT-2 cũng thay đổi đồng thời quy mô, dữ liệu, tokenizer và lịch sử huấn luyện.

## 8.8. Phạm vi kết luận [GH]

Kết quả hỗ trợ ba nhận xét trong phạm vi thực nghiệm. Custom model cải thiện dự đoán token trên phần validation đã đo. Decoding thay đổi chuỗi sinh trên cùng checkpoint. GPT-2 pretrained có thể tạo câu đọc được nhưng vẫn lặp hoặc lệch prompt trong các mẫu này. Tập kết quả gồm train, validation và các prompt minh họa. Không có test split độc lập, benchmark tác vụ, instruction tuning, RLHF hay DPO trong thực nghiệm.

## 8.9. Bổ sung đối chiếu sau huấn luyện và GPT-2 [TN]

Các mục 8.5–8.7 và phụ lục bên dưới giữ nguyên snapshot thực nghiệm ban đầu. Lượt bổ sung được lưu riêng, không thay thế các output cũ.

- Q1: huấn luyện bổ sung đã hoàn tất đến tổng step 5.000, checkpoint tốt nhất ở step 4.700. Xem thiết kế, log và kết quả trước/sau tại mục 7.7.
- Q2: đã chạy lại đủ **18 mẫu** bằng checkpoint `checkpoints/improved/best.pt`, tại `outputs/improved/samples/q2_custom.json`.
- Q3: đã chạy lại **ba cặp mẫu custom/GPT-2** bằng runner gốc, tại `outputs/improved/samples/q3_comparison.json`. GPT-2 không fine-tune.
- Đánh giá định lượng bổ sung GPT-2: **100 prompt × bốn cấu hình = 400 đoạn sinh**, cùng prompt, tham chiếu và ngân sách ký tự với model nhóm; số liệu EM/F1/BLEU/ROUGE và BPE accuracy/loss/PPL được trình bày tại mục 7.8.

Bước bổ sung đối chiếu này chỉ inference và ghi số liệu, không huấn luyện thêm. Không diễn giải điểm overlap bằng 0 thành giới hạn cố định của model. Các điểm theo tham chiếu viết tiếp không thay cho benchmark hỏi đáp, dịch hoặc tóm tắt.

## 8.A. Toàn bộ mã nguồn thực nghiệm và kiểm thử

Các khối sau sao chép mã nguồn từ snapshot cục bộ theo từng đường dẫn. Chạy pipeline theo các module trong cấu trúc repo, vì các khối Python phụ thuộc lẫn nhau.

### src/__init__.py

~~~~python
"""Custom decoder-only language model — Group 4."""

~~~~

### src/attention.py

~~~~python

"""Causal multi-head attention written explicitly for learning."""

import math

import torch
from torch import nn


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, context_length, dropout):
        super().__init__()

        if type(d_model) is not int or d_model <= 0:
            raise ValueError("d_model must be a positive integer")

        if type(n_heads) is not int or n_heads <= 0:
            raise ValueError("n_heads must be a positive integer")

        if type(context_length) is not int or context_length <= 0:
            raise ValueError("context_length must be a positive integer")

        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        if not isinstance(dropout, (int, float)) or isinstance(dropout, bool):
            raise ValueError("dropout must be a number")

        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

        self.d_model = d_model
        self.n_heads = n_heads
        self.context_length = context_length
        self.head_dim = d_model // n_heads

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.proj = nn.Linear(d_model, d_model, bias=True)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        self.register_buffer(
            "mask",
            torch.ones(
                context_length,
                context_length,
                dtype=torch.bool
            ).tril(),
            persistent=False
        )

    def forward(self, x, return_weights=False):
        if not isinstance(x, torch.Tensor):
            raise TypeError("x must be a torch.Tensor")

        if x.ndim != 3:
            raise ValueError("Expected input shape [B, T, D]")

        b, t, d = x.shape

        if b <= 0 or t <= 0:
            raise ValueError("Batch and sequence dimensions must be positive")

        if d != self.d_model:
            raise ValueError(
                f"Expected embedding dimension {self.d_model}, got {d}"
            )

        if t > self.context_length:
            raise ValueError("Sequence exceeds context_length")

        if not x.is_floating_point():
            raise TypeError("Attention input must have a floating-point dtype")

        if not isinstance(return_weights, bool):
            raise TypeError("return_weights must be a bool")

        # Project input into Query, Key and Value.
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        # [B, T, D] -> [B, H, T, head_dim]
        q, k, v = [
            z.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
            for z in (q, k, v)
        ]

        # Scaled dot-product attention scores.
        scores = (
            q @ k.transpose(-2, -1)
        ) / math.sqrt(self.head_dim)

        # Prevent each position from attending to future positions.
        weights = scores.masked_fill(
            ~self.mask[:t, :t],
            float("-inf")
        ).softmax(dim=-1)

        # Weighted sum of Value vectors.
        y = self.attn_dropout(weights) @ v

        # Concatenate all heads.
        y = (
            y.transpose(1, 2)
            .contiguous()
            .view(b, t, d)
        )

        # Output projection and residual dropout.
        y = self.resid_dropout(self.proj(y))

        return (y, weights) if return_weights else y

~~~~

### src/data.py

~~~~python

"""Prepare Tiny Shakespeare data and create next-character targets."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

import torch

from .tokenizer import CharacterTokenizer
from .utils import save_json


DATA_URL = (
    "https://raw.githubusercontent.com/"
    "karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def _validate_positive_int(value, name):
    """Validate a positive integer parameter."""
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def prepare_data(
    raw_path="data/raw/input.txt",
    output_dir="data/processed"
):
    """Download/read corpus, split it, fit tokenizer on train, and save IDs."""
    raw_path = Path(raw_path)
    output_dir = Path(output_dir)

    # Download only when the raw file does not exist.
    if not raw_path.is_file():
        raw_path.parent.mkdir(parents=True, exist_ok=True)

        with urlopen(DATA_URL, timeout=60) as response:
            raw = response.read()

        raw_path.write_bytes(raw)

    # Preserve original text: no strip or newline normalization.
    raw = raw_path.read_bytes()
    text = raw.decode("utf-8")

    if not text:
        raise ValueError("Corpus cannot be empty")

    # Sequential 90/10 split.
    split_index = int(0.9 * len(text))
    train_text = text[:split_index]
    validation_text = text[split_index:]

    if not train_text or not validation_text:
        raise ValueError("Corpus too short for 90/10 split")

    # Vocabulary is fitted exclusively on training text.
    tokenizer = CharacterTokenizer.fit(train_text)

    train_ids = torch.tensor(
        tokenizer.encode(train_text),
        dtype=torch.long
    )

    validation_ids = torch.tensor(
        tokenizer.encode(validation_text),
        dtype=torch.long
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "train": train_ids,
            "validation": validation_ids
        },
        output_dir / "ids.pt"
    )

    tokenizer.save(output_dir / "tokenizer.json")

    metadata = {
        "source": DATA_URL,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "split_index": split_index,
        "train_tokens": len(train_ids),
        "validation_tokens": len(validation_ids),
        "vocab_size": tokenizer.vocab_size
    }

    save_json(output_dir / "metadata.json", metadata)

    return metadata


def load_data(directory):
    """Load processed token IDs and their tokenizer."""
    directory = Path(directory)

    ids_path = directory / "ids.pt"
    tokenizer_path = directory / "tokenizer.json"

    if not ids_path.is_file():
        raise FileNotFoundError(ids_path)

    if not tokenizer_path.is_file():
        raise FileNotFoundError(tokenizer_path)

    data = torch.load(
        ids_path,
        map_location="cpu",
        weights_only=True
    )

    tokenizer = CharacterTokenizer.load(tokenizer_path)

    if not isinstance(data, dict):
        raise TypeError("Processed data must be a dictionary")

    if "train" not in data or "validation" not in data:
        raise ValueError("Missing train or validation tensor")

    for name in ("train", "validation"):
        ids = data[name]

        if not isinstance(ids, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")

        if ids.ndim != 1 or ids.dtype != torch.long:
            raise ValueError(
                f"{name} must be a 1D torch.long tensor"
            )

        if ids.numel() == 0:
            raise ValueError(f"{name} cannot be empty")

        if torch.any(ids < 0) or torch.any(ids >= tokenizer.vocab_size):
            raise ValueError(f"{name} contains invalid token IDs")

    return data, tokenizer


def random_batch(ids, batch_size, context_length, device):
    """Sample random input-target batches for next-token training."""
    _validate_positive_int(batch_size, "batch_size")
    _validate_positive_int(context_length, "context_length")

    if not isinstance(ids, torch.Tensor):
        raise TypeError("ids must be a torch.Tensor")

    if ids.ndim != 1 or ids.dtype != torch.long:
        raise ValueError("ids must be a 1D torch.long tensor")

    if len(ids) <= context_length:
        raise ValueError(
            "Training split needs at least context_length + 1 tokens"
        )

    # Valid starting positions: 0 through len(ids)-context_length-1.
    starts = torch.randint(
        len(ids) - context_length,
        (batch_size,)
    )

    chunks = torch.stack([
        ids[start:start + context_length + 1]
        for start in starts.tolist()
    ])

    x = chunks[:, :-1].to(device)
    y = chunks[:, 1:].to(device)

    return x, y


def evaluation_chunks(ids, context_length, max_tokens=None):
    """Yield sequential non-overlapping evaluation chunks.

    Every target after the first validation token is evaluated once.
    Context is reset at the beginning of each chunk.
    """
    _validate_positive_int(context_length, "context_length")

    if not isinstance(ids, torch.Tensor):
        raise TypeError("ids must be a torch.Tensor")

    if ids.ndim != 1 or ids.dtype != torch.long:
        raise ValueError("ids must be a 1D torch.long tensor")

    if len(ids) < 2:
        raise ValueError(
            "Evaluation split must contain at least two tokens"
        )

    if max_tokens is not None:
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")

    # max_tokens counts targets, not input tokens.
    target_count = len(ids) - 1

    if max_tokens is not None:
        target_count = min(target_count, max_tokens)

    # The final target is at index target_count.
    end = target_count + 1

    for start in range(0, target_count, context_length):
        chunk = ids[
            start:min(start + context_length + 1, end)
        ]

        x = chunk[:-1].unsqueeze(0)
        y = chunk[1:].unsqueeze(0)

        yield x, y

~~~~

### src/evaluate.py

~~~~python
"""Token-weighted NLL và perplexity trên fixed chunks (TV5)."""

import math

import torch
from torch.nn import functional as F

from .data import evaluation_chunks


@torch.no_grad()
def evaluate(model, ids, device, max_tokens=None):
    was_training = model.training
    model.eval()

    total_nll = 0.0
    count = 0

    try:
        for x, y in evaluation_chunks(
            ids,
            model.cfg["context_length"],
            max_tokens,
        ):
            logits = model(x.to(device))
            targets = y.to(device)

            batch_nll = F.cross_entropy(
                logits.flatten(0, 1),
                targets.flatten(),
                reduction="sum",
            ).item()

            if not math.isfinite(batch_nll):
                raise FloatingPointError(
                    "Non-finite evaluation NLL"
                )

            total_nll += batch_nll
            count += targets.numel()

        if count == 0:
            raise ValueError(
                "Evaluation split must have at least two tokens"
            )

        # Trung bình NLL theo số target token.
        loss = total_nll / count

        if not math.isfinite(loss):
            raise FloatingPointError(
                "Non-finite evaluation loss"
            )

        try:
            ppl = math.exp(loss)
        except OverflowError as exc:
            raise FloatingPointError(
                "Evaluation perplexity overflow"
            ) from exc

        return {
            "loss": loss,
            "ppl": ppl,
            "tokens": count,
        }

    finally:
        # Khôi phục mode ban đầu, kể cả khi đánh giá gặp lỗi.
        model.train(was_training)
~~~~

### src/generate.py

~~~~python
"""Greedy và sampling; không có KV cache trong custom model (TV5)."""
import torch


def filter_logits(logits, top_k=0, top_p=1.0):
    if top_k < 0 or not 0 < top_p <= 1:
        raise ValueError("Require top_k >= 0 and 0 < top_p <= 1")
    logits = logits.clone()
    if top_k:
        threshold = logits.topk(min(top_k, logits.shape[-1])).values[..., -1:]
        logits = logits.masked_fill(logits < threshold, float("-inf"))
    if top_p < 1:
        ordered, indices = logits.sort(descending=True, dim=-1)
        remove = ordered.softmax(-1).cumsum(-1) > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        ordered = ordered.masked_fill(remove, float("-inf"))
        logits = torch.empty_like(logits).scatter(-1, indices, ordered)
    return logits


@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=100, strategy="sample",
             temperature=1.0, top_k=0, top_p=1.0, seed=42):
    if not prompt or max_new_tokens < 0 or strategy not in ("greedy", "sample"):
        raise ValueError("Nonempty prompt, nonnegative token count and valid strategy required")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    ids = torch.tensor([tokenizer.encode(prompt)], device=device, dtype=torch.long)
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            logits = model(ids[:, -model.cfg["context_length"]:])[:, -1, :]
            if strategy == "greedy":
                nxt = logits.argmax(-1, keepdim=True)
            else:
                probs = filter_logits(logits / temperature, top_k, top_p).softmax(-1)
                nxt = torch.multinomial(probs, 1, generator=generator)
            ids = torch.cat((ids, nxt), dim=1)
        return {"prompt": prompt, "text": tokenizer.decode(ids[0].tolist()),
                "generated_ids": ids[0, len(tokenizer.encode(prompt)):].tolist(),
                "strategy": strategy, "temperature": temperature, "top_k": top_k,
                "top_p": top_p, "seed": seed, "max_new_tokens": max_new_tokens}
    finally:
        model.train(was_training)

~~~~

### src/model.py

~~~~python

"""Pre-LN decoder-only Transformer with learned positions and tied head."""

import torch
from torch import nn

from .attention import CausalSelfAttention


def validate_model_config(vocab_size, cfg):
    """Validate model configuration before creating modules."""

    if type(vocab_size) is not int or vocab_size <= 0:
        raise ValueError("vocab_size must be a positive integer")

    required = (
        "d_model",
        "n_heads",
        "n_layers",
        "context_length",
        "d_ff",
        "dropout",
    )

    missing = [key for key in required if key not in cfg]

    if missing:
        raise ValueError(f"Missing model configuration: {missing}")

    for key in (
        "d_model",
        "n_heads",
        "n_layers",
        "context_length",
        "d_ff",
    ):
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")

    if cfg["d_model"] % cfg["n_heads"] != 0:
        raise ValueError("d_model must be divisible by n_heads")

    dropout = cfg["dropout"]

    if (
        not isinstance(dropout, (int, float))
        or isinstance(dropout, bool)
        or not 0 <= dropout < 1
    ):
        raise ValueError("dropout must be in [0, 1)")


class DecoderBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        d = cfg["d_model"]

        self.ln1 = nn.LayerNorm(d, eps=1e-5)

        self.attn = CausalSelfAttention(
            d,
            cfg["n_heads"],
            cfg["context_length"],
            cfg["dropout"]
        )

        self.ln2 = nn.LayerNorm(d, eps=1e-5)

        self.ffn = nn.Sequential(
            nn.Linear(d, cfg["d_ff"]),
            nn.GELU(approximate="none"),
            nn.Linear(cfg["d_ff"], d),
            nn.Dropout(cfg["dropout"])
        )

    def forward(self, x):
        # Pre-LN Attention + Residual Connection.
        x = x + self.attn(self.ln1(x))

        # Pre-LN FFN + Residual Connection.
        return x + self.ffn(self.ln2(x))


class LanguageModel(nn.Module):
    def __init__(self, vocab_size, cfg):
        super().__init__()

        validate_model_config(vocab_size, cfg)

        self.cfg = dict(cfg)
        self.vocab_size = vocab_size

        d = cfg["d_model"]

        self.token_embedding = nn.Embedding(vocab_size, d)

        self.position_embedding = nn.Embedding(
            cfg["context_length"],
            d
        )

        self.dropout = nn.Dropout(cfg["dropout"])

        self.blocks = nn.ModuleList([
            DecoderBlock(cfg)
            for _ in range(cfg["n_layers"])
        ])

        self.final_norm = nn.LayerNorm(d, eps=1e-5)

        self.apply(self._init_weights)

        self.head = nn.Linear(
            d,
            vocab_size,
            bias=False
        )

        # Share the embedding parameter with the LM head.
        self.head.weight = self.token_embedding.weight

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, ids):
        if not isinstance(ids, torch.Tensor):
            raise TypeError("ids must be a torch.Tensor")

        if ids.ndim != 2:
            raise ValueError("Expected IDs with shape [B, T]")

        if ids.dtype != torch.long:
            raise TypeError("Token IDs must have dtype torch.long")

        b, t = ids.shape

        if b <= 0 or not 1 <= t <= self.cfg["context_length"]:
            raise ValueError(
                "Expected IDs [B,T] with B > 0 and "
                "1 <= T <= context_length"
            )

        if torch.any(ids < 0) or torch.any(ids >= self.vocab_size):
            raise ValueError("Token IDs are outside vocabulary range")

        positions = torch.arange(t, device=ids.device)

        x = self.dropout(
            self.token_embedding(ids)
            + self.position_embedding(positions)
        )

        for block in self.blocks:
            x = block(x)

        return self.head(self.final_norm(x))

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def expected_parameter_count(self):
        d = self.cfg["d_model"]
        m = self.cfg["d_ff"]

        block = 4 * d * d + 2 * d * m + 9 * d + m

        return (
            self.vocab_size * d
            + self.cfg["context_length"] * d
            + self.cfg["n_layers"] * block
            + 2 * d
        )

~~~~

### src/pretrained.py

~~~~python

"""GPT-2 pretrained inference riêng biệt với custom character model."""

import math
import torch


def load_pretrained(device="cpu", local_files_only=False):
    """Load pretrained GPT-2 model và tokenizer."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = "openai-community/gpt2"

    tokenizer = AutoTokenizer.from_pretrained(
        name,
        local_files_only=local_files_only
    )

    model = AutoModelForCausalLM.from_pretrained(
        name,
        local_files_only=local_files_only
    ).to(device)

    model.eval()

    return model, tokenizer


@torch.no_grad()
def generate_pretrained(
    model,
    tokenizer,
    prompt,
    seed=42,
    strategy="sample",
    max_new_tokens=100,
    temperature=1.0,
    top_k=0,
    top_p=1.0
):
    """Generate text using pretrained GPT-2."""

    # 1. Validate input
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("Prompt must be a non-empty string")

    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")

    if strategy not in ("greedy", "sample"):
        raise ValueError("Unsupported generation strategy")

    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")

    if type(top_k) is not int or top_k < 0:
        raise ValueError("top_k must be a non-negative integer")

    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")

    # 2. Set random seed
    from .utils import set_seed
    set_seed(seed)

    model.eval()

    # 3. Tokenize prompt
    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(next(model.parameters()).device)

    # 4. Check context length
    if inputs.input_ids.shape[1] + max_new_tokens > model.config.n_positions:
        raise ValueError("Prompt + generation exceeds GPT-2 position limit")

    # 5. Configure decoding
    kwargs = {
        "do_sample": strategy == "sample",
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.eos_token_id
    }

    if strategy == "sample":
        kwargs.update(
            temperature=temperature,
            top_k=top_k,
            top_p=top_p
        )

    # 6. Generate
    ids = model.generate(
        **inputs,
        **kwargs
    )

    # 7. Decode output
    generated_text = tokenizer.decode(
        ids[0],
        skip_special_tokens=True
    )

    return {
        "model": "openai-community/gpt2",
        "prompt": prompt,
        "seed": seed,
        "strategy": strategy,
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
        "max_new_tokens": max_new_tokens,
        "text": generated_text
    }

~~~~

### src/tokenizer.py

~~~~python

"""Character tokenizer; vocabulary is built from training text only."""

import json
from numbers import Integral
from pathlib import Path


class CharacterTokenizer:
    """Character-level tokenizer with ID 0 reserved for UNK."""

    def __init__(self, chars):
        try:
            chars = list(chars)
        except TypeError as exc:
            raise TypeError("chars must be an iterable of characters") from exc

        if not chars:
            raise ValueError("Vocabulary cannot be empty")

        if any(not isinstance(c, str) or len(c) != 1 for c in chars):
            raise ValueError("Each vocabulary entry must be one character")

        if len(set(chars)) != len(chars):
            raise ValueError("chars must contain unique characters")

        self.chars = chars
        self.stoi = {c: i + 1 for i, c in enumerate(chars)}
        self.unk_id = 0

    @classmethod
    def fit(cls, text):
        """Build vocabulary from training text only."""
        if not isinstance(text, str):
            raise TypeError("Training text must be a string")

        if not text:
            raise ValueError("Empty training text")

        return cls(sorted(set(text)))

    @property
    def vocab_size(self):
        """Vocabulary size, including UNK."""
        return len(self.chars) + 1

    def encode(self, text):
        """Convert characters into token IDs."""
        if not isinstance(text, str):
            raise TypeError("Input text must be a string")

        return [
            self.stoi.get(char, self.unk_id)
            for char in text
        ]

    def decode(self, ids):
        """Convert token IDs back into characters."""
        result = []

        for token_id in ids:
            if isinstance(token_id, bool) or not isinstance(token_id, Integral):
                raise TypeError("Token IDs must be integers")

            token_id = int(token_id)

            if not 0 <= token_id < self.vocab_size:
                raise ValueError(f"Invalid token ID: {token_id}")

            if token_id == self.unk_id:
                result.append("<UNK>")
            else:
                result.append(self.chars[token_id - 1])

        return "".join(result)

    def to_dict(self):
        """Export tokenizer configuration."""
        return {
            "type": "character",
            "chars": self.chars,
            "unk_id": self.unk_id
        }

    @classmethod
    def from_dict(cls, obj):
        """Restore tokenizer from saved configuration."""
        if not isinstance(obj, dict):
            raise TypeError("Tokenizer configuration must be a dictionary")

        if obj.get("type") != "character":
            raise ValueError("Unsupported tokenizer type")

        if type(obj.get("unk_id")) is not int or obj["unk_id"] != 0:
            raise ValueError("Unsupported UNK ID")

        if "chars" not in obj:
            raise ValueError("Missing tokenizer vocabulary")

        return cls(obj["chars"])

    def save(self, path):
        """Save tokenizer configuration as JSON."""
        from .utils import save_json

        save_json(path, self.to_dict())

    @classmethod
    def load(cls, path):
        """Load tokenizer configuration from JSON."""
        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(path)

        with path.open("r", encoding="utf-8") as file:
            config = json.load(file)

        return cls.from_dict(config)

~~~~

### src/train.py

~~~~python

"""Training loop and reliable checkpoint/resume (TV4)."""

import copy
import csv
import json
import platform
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import load_data, random_batch
from .model import LanguageModel
from .tokenizer import CharacterTokenizer
from .evaluate import evaluate
from .utils import get_device, set_seed, save_json


def make_optimizer(model, cfg):
    """Create AdamW with separate decay and no-decay groups."""
    decay, no_decay = [], []

    for p in model.parameters():
        (decay if p.ndim >= 2 else no_decay).append(p)

    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg["learning_rate"],
        betas=tuple(cfg["betas"]),
        eps=cfg["eps"],
    )


def _cpu_state_dict(state_dict):
    """Create an independent CPU copy of a model state."""
    return {
        key: value.detach().cpu().clone()
        for key, value in state_dict.items()
    }


def _atomic_save(payload, path):
    """Write checkpoint atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def save_checkpoint(
    path,
    model,
    optimizer,
    tokenizer,
    cfg,
    step,
    best,
    data_sha256,
    best_checkpoint=None,
):
    """Save a complete training checkpoint."""

    payload = {
        "model": _cpu_state_dict(model.state_dict()),
        "optimizer": copy.deepcopy(optimizer.state_dict()),
        "tokenizer": tokenizer.to_dict(),
        "config": copy.deepcopy(cfg),
        "step": step,
        "best_validation_loss": best,
        "data_sha256": data_sha256,
        "torch_rng": torch.get_rng_state().clone(),
        "cuda_rng": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else []
        ),
        # Snapshot of the best complete checkpoint so far.
        "best_checkpoint": copy.deepcopy(best_checkpoint),
    }

    _atomic_save(payload, path)
    return payload


def load_checkpoint(path, device="cpu"):
    """Load a trusted checkpoint and restore its model."""
    payload = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    torch.set_num_threads(
        payload["config"].get("training", {}).get("num_threads", 1)
    )

    tokenizer = CharacterTokenizer.from_dict(payload["tokenizer"])

    model = LanguageModel(
        tokenizer.vocab_size,
        payload["config"]["model"],
    ).to(device)

    model.load_state_dict(payload["model"])

    return model, tokenizer, payload


def _validate_best_snapshot(snapshot, cfg, tokenizer, data_sha256, current_step):
    """Validate that a best snapshot belongs to the resumed history."""

    if not isinstance(snapshot, dict):
        raise ValueError("Invalid best checkpoint snapshot")

    if snapshot.get("config") != cfg:
        raise ValueError("Best checkpoint config mismatch")

    if snapshot.get("tokenizer") != tokenizer.to_dict():
        raise ValueError("Best checkpoint tokenizer mismatch")

    if snapshot.get("data_sha256") != data_sha256:
        raise ValueError("Best checkpoint dataset mismatch")

    step = snapshot.get("step")

    if type(step) is not int or not 0 <= step <= current_step:
        raise ValueError("Best checkpoint step is outside resumed history")

    loss = snapshot.get("best_validation_loss")

    if not isinstance(loss, (int, float)) or not torch.isfinite(
        torch.tensor(loss)
    ).item():
        raise ValueError("Invalid best checkpoint validation loss")

    return True


def train(cfg, resume=None, steps=None):
    """Train the language model, optionally resuming from latest.pt."""

    t = cfg["training"]

    torch.set_num_threads(t["num_threads"])
    set_seed(cfg["seed"])

    device = get_device(cfg["device"])

    data, tokenizer = load_data(cfg["data_dir"])

    meta = json.loads(
        (Path(cfg["data_dir"]) / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    model = LanguageModel(
        tokenizer.vocab_size,
        cfg["model"],
    ).to(device)

    optimizer = make_optimizer(model, t)

    start = 0
    best = float("inf")
    best_checkpoint = None

    if resume:
        model, saved_tok, payload = load_checkpoint(resume, device)

        if (
            payload["config"] != cfg
            or saved_tok.to_dict() != tokenizer.to_dict()
            or payload["data_sha256"] != meta["sha256"]
        ):
            raise ValueError(
                "Resume config/tokenizer/dataset mismatch"
            )

        optimizer = make_optimizer(model, t)
        optimizer.load_state_dict(payload["optimizer"])

        start = payload["step"]
        best = payload["best_validation_loss"]

        if type(start) is not int or start < 0:
            raise ValueError("Invalid checkpoint step")

        best_checkpoint = payload.get("best_checkpoint")

        if best_checkpoint is not None:
            _validate_best_snapshot(
                best_checkpoint,
                cfg,
                tokenizer,
                meta["sha256"],
                start,
            )

            # Restore best.pt from the checkpoint's own history.
            _atomic_save(
                best_checkpoint,
                Path(cfg["checkpoint_dir"]) / "best.pt",
            )

        else:
            # Legacy checkpoint recovery:
            # Do not trust a possibly newer best.pt on disk.
            # Re-establish a valid best snapshot from the resumed model.
            recovered = evaluate(
                model,
                data["validation"],
                device,
                t["eval_tokens"],
            )

            best = recovered["loss"]

            best_checkpoint = save_checkpoint(
                Path(cfg["checkpoint_dir"]) / "best.pt",
                model,
                optimizer,
                tokenizer,
                cfg,
                start,
                best,
                meta["sha256"],
            )

        # Restore RNG only after model and optimizer initialization.
        torch.set_rng_state(payload["torch_rng"])

        if payload["cuda_rng"] and device.type == "cuda":
            torch.cuda.set_rng_state_all(payload["cuda_rng"])

    target = t["steps"] if steps is None else steps

    if type(target) is not int or target <= start:
        raise ValueError(
            "Target total steps must be an integer greater than checkpoint step"
        )

    out = Path(cfg["output_dir"])
    checkpoints = Path(cfg["checkpoint_dir"])

    out.mkdir(parents=True, exist_ok=True)

    save_json(
        out / "environment.json",
        {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "device": str(device),
            "platform": platform.platform(),
        },
    )

    from .generate import generate

    sample_path = out / "samples" / "before_train.json"

    if start == 0:
        save_json(
            sample_path,
            generate(
                model,
                tokenizer,
                cfg["generation"]["prompt"],
                strategy="greedy",
                max_new_tokens=cfg["generation"]["max_new_tokens"],
            ),
        )

    metrics_path = out / "metrics" / "training.csv"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    if resume and metrics_path.exists():
        with metrics_path.open(
            newline="",
            encoding="utf-8",
        ) as f:
            rows = [
                row
                for row in csv.DictReader(f)
                if int(row["step"]) <= start
            ]

    fields = [
        "step",
        "batch_train_loss",
        "train_eval_loss",
        "validation_loss",
        "validation_ppl",
        "validation_tokens",
    ]

    with metrics_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)

        writer.writeheader()
        writer.writerows(rows)

        def record(step, batch_loss):
            nonlocal best, best_checkpoint

            tr = evaluate(
                model,
                data["train"],
                device,
                t["eval_tokens"],
            )

            va = evaluate(
                model,
                data["validation"],
                device,
                t["eval_tokens"],
            )

            if not torch.isfinite(torch.tensor(va["loss"])).item():
                raise FloatingPointError(
                    "Non-finite validation loss"
                )

            writer.writerow(
                dict(
                    zip(
                        fields,
                        [
                            step,
                            batch_loss,
                            tr["loss"],
                            va["loss"],
                            va["ppl"],
                            va["tokens"],
                        ],
                    )
                )
            )

            f.flush()

            if va["loss"] < best:
                best = va["loss"]

                best_checkpoint = save_checkpoint(
                    checkpoints / "best.pt",
                    model,
                    optimizer,
                    tokenizer,
                    cfg,
                    step,
                    best,
                    meta["sha256"],
                )

            save_checkpoint(
                checkpoints / "latest.pt",
                model,
                optimizer,
                tokenizer,
                cfg,
                step,
                best,
                meta["sha256"],
                best_checkpoint=best_checkpoint,
            )

            print(
                f"step={step} "
                f"train_eval={tr['loss']:.4f} "
                f"val={va['loss']:.4f} "
                f"ppl={va['ppl']:.2f}",
                flush=True,
            )

        if start == 0:
            record(0, "")

        for step in range(start + 1, target + 1):
            model.train()

            x, y = random_batch(
                data["train"],
                t["batch_size"],
                cfg["model"]["context_length"],
                device,
            )

            optimizer.zero_grad(set_to_none=True)

            logits = model(x)

            loss = F.cross_entropy(
                logits.flatten(0, 1),
                y.flatten(),
            )

            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                t["grad_clip"],
                error_if_nonfinite=True,
            )

            optimizer.step()

            if step % t["eval_interval"] == 0 or step == target:
                record(step, loss.item())

    return str(checkpoints / "best.pt")

~~~~

### src/utils.py

~~~~python
"""Tiện ích chung của TV6."""
import json
import random
from pathlib import Path
import torch


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name="cpu"):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def load_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    m, t = cfg["model"], cfg["training"]
    for key in ("d_model", "n_heads", "n_layers", "context_length", "d_ff"):
        if type(m[key]) is not int or m[key] <= 0:
            raise ValueError(f"model.{key} must be a positive integer")
    if m["d_model"] % m["n_heads"] or not 0 <= m["dropout"] < 1:
        raise ValueError("Invalid heads or dropout")
    for key in ("batch_size", "steps", "eval_interval", "eval_tokens", "num_threads"):
        if type(t[key]) is not int or t[key] <= 0:
            raise ValueError(f"training.{key} must be positive")
    if t["learning_rate"] <= 0 or t["weight_decay"] < 0 or t["grad_clip"] <= 0:
        raise ValueError("Invalid optimizer settings")
    if not 0 < t["betas"][0] < 1 or not 0 < t["betas"][1] < 1 or t["eps"] <= 0:
        raise ValueError("Invalid AdamW betas/epsilon")
    return cfg

~~~~

### src/visualize.py

~~~~python
"""Hình phục vụ slide; không tự tạo số liệu (TV5)."""
import csv
from pathlib import Path


def plot_loss(csv_path, output):
    import matplotlib.pyplot as plt
    with open(csv_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots()
    steps = [int(r["step"]) for r in rows]
    for key, label in [("train_eval_loss", "Train (eval mode)"), ("validation_loss", "Validation")]:
        ax.plot(steps, [float(r[key]) for r in rows], label=label)
    ax.set(xlabel="Training step", ylabel="Mean token NLL")
    ax.legend()
    fig.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_attention(weights, labels, output):
    import matplotlib.pyplot as plt
    a = weights.detach().cpu().numpy()
    fig, ax = plt.subplots()
    image = ax.imshow(a, vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels=labels, rotation=90)
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set(xlabel="Key position", ylabel="Query position")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)

~~~~

### scripts/__init__.py

~~~~python
"""Run entry points from repository root using python -m scripts.NAME."""

~~~~

### scripts/evaluate.py

~~~~python
import argparse
import json
from pathlib import Path
from src.train import load_checkpoint
from src.data import load_data
from src.evaluate import evaluate
from src.utils import save_json

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--output", default="outputs/metrics/validation.json")
    a = p.parse_args()
    model, tok, payload = load_checkpoint(a.checkpoint)
    data, data_tok = load_data(payload["config"]["data_dir"])
    metadata = json.loads((Path(payload["config"]["data_dir"]) / "metadata.json").read_text())
    if metadata["sha256"] != payload["data_sha256"]:
        raise ValueError("Dataset checksum mismatch")
    if tok.to_dict() != data_tok.to_dict():
        raise ValueError("Tokenizer mismatch")
    result = evaluate(model, data["validation"], "cpu")
    result.update(checkpoint=a.checkpoint, split="validation", policy="nonoverlapping targets; full tail; first token excluded")
    save_json(a.output, result)
    print(result)

~~~~

### scripts/generate.py

~~~~python
import argparse
from src.train import load_checkpoint
from src.generate import generate
from src.utils import save_json

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--prompt", default="ROMEO:\n")
    p.add_argument("--strategy", choices=["greedy", "sample"], default="sample")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-new-tokens", type=int, default=100)
    p.add_argument("--output", default="outputs/samples/custom.json")
    a = p.parse_args()
    model, tok, _ = load_checkpoint(a.checkpoint)
    result = generate(model, tok, a.prompt, a.max_new_tokens, a.strategy, a.temperature, a.top_k, a.top_p, a.seed)
    result["checkpoint"] = a.checkpoint
    save_json(a.output, result)
    print(result["text"])

~~~~

### scripts/prepare_data.py

~~~~python
import argparse
from src.data import prepare_data

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw/input.txt")
    p.add_argument("--output", default="data/processed")
    args = p.parse_args()
    print(prepare_data(args.raw, args.output))

~~~~

### scripts/run_experiments.py

~~~~python
"""Q1 thu từ training metrics; Q2 decoding; Q3 bật rõ bằng --with-pretrained."""
import argparse
from pathlib import Path
from src.train import load_checkpoint
from src.generate import generate
from src.visualize import plot_loss
from src.utils import save_json


def run(checkpoint, with_pretrained=False, local_files_only=False):
    model, tok, payload = load_checkpoint(checkpoint)
    cfg = payload["config"]
    out = Path(cfg["output_dir"])
    prompt = cfg["generation"]["prompt"]
    n = cfg["generation"]["max_new_tokens"]
    # Mỗi series chỉ thay một yếu tố so với sampling không lọc, temperature=1.
    settings = [("greedy", {"strategy": "greedy"}),
                ("sample_base", {}),
                ("temperature_0.7", {"temperature": 0.7}),
                ("temperature_1.3", {"temperature": 1.3}),
                ("top_k_10", {"top_k": 10}),
                ("top_p_0.9", {"top_p": 0.9})]
    samples = []
    for seed in cfg["experiments"]["seeds"]:
        for name, options in settings:
            result = generate(model, tok, prompt, max_new_tokens=n, seed=seed, **options)
            result.update(setting=name, checkpoint=str(checkpoint))
            samples.append(result)
    save_json(out / "samples" / "q2_custom.json", samples)
    metrics = out / "metrics" / "training.csv"
    if metrics.exists():
        plot_loss(metrics, out / "figures" / "loss.png")
    if with_pretrained:
        from src.pretrained import load_pretrained, generate_pretrained
        pretrained, tokenizer = load_pretrained(local_files_only=local_files_only)
        paired = []
        for seed in cfg["experiments"]["seeds"]:
            paired.append({"custom": generate(model, tok, prompt, max_new_tokens=n, seed=seed),
                           "gpt2": generate_pretrained(pretrained, tokenizer, prompt, seed=seed, max_new_tokens=n)})
        save_json(out / "samples" / "q3_comparison.json", paired)
    print("Saved Q2 samples; Q3 run:", with_pretrained)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--with-pretrained", action="store_true")
    p.add_argument("--local-files-only", action="store_true")
    a = p.parse_args()
    run(a.checkpoint, a.with_pretrained, a.local_files_only)

~~~~

### scripts/run_q3_extended.py

~~~~python

"""Q3 Extended: GPT-2 prompt and decoding comparison."""

from pathlib import Path

from src.pretrained import load_pretrained, generate_pretrained
from src.utils import save_json


def run_q3_extended():
    device = "cpu"

    prompt = (
        "JULIET:\n"
        "What light through yonder window breaks?"
    )

    seeds = [42, 43, 44]

    experiments = [
        {
            "name": "greedy",
            "strategy": "greedy",
            "temperature": 1.0
        },
        {
            "name": "temperature_0.7",
            "strategy": "sample",
            "temperature": 0.7
        },
        {
            "name": "temperature_1.0",
            "strategy": "sample",
            "temperature": 1.0
        }
    ]

    print("Loading pretrained GPT-2...")
    model, tokenizer = load_pretrained(device=device)

    results = []

    for experiment in experiments:
        for seed in seeds:
            result = generate_pretrained(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                seed=seed,
                strategy=experiment["strategy"],
                max_new_tokens=100,
                temperature=experiment["temperature"],
                top_k=0,
                top_p=1.0
            )

            result["experiment"] = experiment["name"]
            results.append(result)

            print(
                f"\nExperiment: {experiment['name']}"
                f"\nSeed: {seed}"
                f"\n{result['text']}"
                "\n" + "=" * 60
            )

    output_path = Path("outputs/samples/q3_extended.json")

    save_json(output_path, results)

    print(f"\nQ3 EXTENDED COMPLETED: {output_path}")
    print(f"Total samples: {len(results)}")


if __name__ == "__main__":
    run_q3_extended()

~~~~

### scripts/train.py

~~~~python
import argparse
from src.train import train
from src.utils import load_config

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/baseline.json")
    p.add_argument("--resume")
    p.add_argument("--steps", type=int, help="Target total optimizer steps, not additional steps")
    a = p.parse_args()
    print(train(load_config(a.config), a.resume, a.steps))

~~~~

### tests/test_attention.py

~~~~python

import pytest
import torch

from src.attention import CausalSelfAttention


@pytest.mark.parametrize(
    "d_model,n_heads,context_length,dropout",
    [
        (0, 4, 16, 0.1),
        (128, 0, 16, 0.1),
        (128, 4, 0, 0.1),
        (127, 4, 16, 0.1),
        (128, 4, 16, 1.0),
        (128, 4, 16, -0.1),
    ],
)
def test_attention_rejects_invalid_config(
    d_model, n_heads, context_length, dropout
):
    with pytest.raises(ValueError):
        CausalSelfAttention(
            d_model, n_heads, context_length, dropout
        )


def test_attention_rejects_invalid_input():
    model = CausalSelfAttention(128, 4, 16, 0.1)

    with pytest.raises(ValueError):
        model(torch.randn(2, 16))

    with pytest.raises(ValueError):
        model(torch.randn(2, 17, 128))

    with pytest.raises(ValueError):
        model(torch.randn(2, 16, 64))

    with pytest.raises(TypeError):
        model(torch.ones(2, 16, 128, dtype=torch.long))

def test_attention_weights_are_causal():
    torch.manual_seed(42)
    model = CausalSelfAttention(32, 4, 16, 0.0).eval()
    x = torch.randn(2, 8, 32)

    with torch.no_grad():
        y, weights = model(x, return_weights=True)

    assert y.shape == (2, 8, 32)
    assert weights.shape == (2, 4, 8, 8)
    assert torch.isfinite(y).all()
    assert torch.count_nonzero(weights.triu(diagonal=1)).item() == 0

    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.ones_like(weights.sum(dim=-1)),
    )


def test_attention_matches_pytorch_reference():
    torch.manual_seed(42)
    model = CausalSelfAttention(32, 4, 16, 0.0).eval()
    x = torch.randn(2, 8, 32)

    with torch.no_grad():
        actual = model(x)

        q, k, v = model.qkv(x).chunk(3, dim=-1)
        q, k, v = [
            z.reshape(2, 8, 4, 8).transpose(1, 2)
            for z in (q, k, v)
        ]

        reference = torch.nn.functional.scaled_dot_product_attention(
            q, k, v,
            dropout_p=0.0,
            is_causal=True,
        )
        reference = reference.transpose(1, 2).contiguous().view(2, 8, 32)
        reference = model.proj(reference)

    torch.testing.assert_close(
        actual, reference, rtol=1e-4, atol=1e-6
    )
~~~~

### tests/test_data.py

~~~~python

import pytest
import torch

from src.tokenizer import CharacterTokenizer
from src.data import (
    prepare_data,
    load_data,
    random_batch,
    evaluation_chunks,
)


def test_tokenizer_roundtrip_unknown_and_save(tmp_path):
    tok = CharacterTokenizer.fit("Ab\n!")

    assert tok.decode(tok.encode("Ab\n!")) == "Ab\n!"
    assert tok.encode("z") == [0]

    path = tmp_path / "tokenizer.json"
    tok.save(path)

    loaded = CharacterTokenizer.load(path)

    assert loaded.to_dict() == tok.to_dict()


def test_tokenizer_rejects_invalid_ids():
    tok = CharacterTokenizer.fit("abc")

    with pytest.raises(ValueError):
        tok.decode([-1])

    with pytest.raises(ValueError):
        tok.decode([tok.vocab_size])

    with pytest.raises(TypeError):
        tok.decode([1.5])

    with pytest.raises(TypeError):
        tok.encode(123)


def test_split_and_vocabulary_no_leakage(tmp_path):
    raw = tmp_path / "input.txt"
    text = "a" * 90 + "Z" * 10
    raw.write_bytes(text.encode("utf-8"))

    output = tmp_path / "processed"
    metadata = prepare_data(raw, output)

    data, tok = load_data(output)

    assert metadata["split_index"] == 90
    assert metadata["train_tokens"] == 90
    assert metadata["validation_tokens"] == 10

    assert len(data["train"]) == 90
    assert len(data["validation"]) == 10

    # Z only occurs in validation, so it must not enter vocabulary.
    assert "Z" not in tok.stoi
    assert (data["validation"] == tok.unk_id).all()

    assert metadata["vocab_size"] == tok.vocab_size


def test_raw_text_is_preserved(tmp_path):
    raw = tmp_path / "input.txt"

    text = "Ab\n!cd\r\nEF\n"
    raw.write_bytes(text.encode("utf-8"))

    output = tmp_path / "processed"
    prepare_data(raw, output)

    data, tok = load_data(output)

    split = int(0.9 * len(text))

    train_text = text[:split]
    validation_text = text[split:]

    assert tok.decode(data["train"].tolist()) == train_text

    # Known validation characters must be preserved.
    known_chars = "".join(
        c for c in validation_text if c in tok.stoi
    )

    decoded = tok.decode(data["validation"].tolist())
    assert decoded == "".join(
        c if c in tok.stoi else "<UNK>"
        for c in validation_text
    )


def test_random_batch_shape_and_shifting():
    ids = torch.arange(20, dtype=torch.long)

    x, y = random_batch(
        ids,
        batch_size=4,
        context_length=5,
        device="cpu"
    )

    assert x.shape == (4, 5)
    assert y.shape == (4, 5)

    # Every target is exactly the next token after its input.
    assert torch.equal(y, x + 1)


def test_random_batch_invalid_arguments():
    ids = torch.arange(10, dtype=torch.long)

    with pytest.raises(ValueError):
        random_batch(ids, 0, 4, "cpu")

    with pytest.raises(ValueError):
        random_batch(ids, 2, 0, "cpu")

    with pytest.raises(ValueError):
        random_batch(ids[:4], 2, 4, "cpu")

    with pytest.raises(ValueError):
        random_batch(ids.float(), 2, 4, "cpu")


def test_fixed_evaluation_chunks_no_missing_or_duplicate_targets():
    ids = torch.arange(9, dtype=torch.long)

    chunks = list(evaluation_chunks(ids, context_length=4))

    assert len(chunks) == 2

    # First chunk: targets 1, 2, 3, 4.
    assert torch.equal(
        chunks[0][0],
        torch.tensor([[0, 1, 2, 3]])
    )

    assert torch.equal(
        chunks[0][1],
        torch.tensor([[1, 2, 3, 4]])
    )

    # Second chunk: targets 5, 6, 7, 8.
    assert torch.equal(
        chunks[1][0],
        torch.tensor([[4, 5, 6, 7]])
    )

    assert torch.equal(
        chunks[1][1],
        torch.tensor([[5, 6, 7, 8]])
    )

    # Every target is evaluated exactly once.
    evaluated_targets = torch.cat(
        [y.flatten() for _, y in chunks]
    )

    assert torch.equal(evaluated_targets, ids[1:])


def test_fixed_evaluation_chunks_keep_final_partial_chunk():
    ids = torch.arange(12, dtype=torch.long)

    chunks = list(evaluation_chunks(ids, context_length=4))

    assert [y.shape[1] for _, y in chunks] == [4, 4, 3]

    evaluated_targets = torch.cat(
        [y.flatten() for _, y in chunks]
    )

    assert torch.equal(evaluated_targets, ids[1:])


def test_evaluation_max_tokens_counts_targets():
    ids = torch.arange(12, dtype=torch.long)

    chunks = list(
        evaluation_chunks(
            ids,
            context_length=4,
            max_tokens=5
        )
    )

    targets = torch.cat([y.flatten() for _, y in chunks])

    assert torch.equal(targets, torch.arange(1, 6))
    assert targets.numel() == 5


def test_evaluation_invalid_arguments():
    ids = torch.arange(10, dtype=torch.long)

    with pytest.raises(ValueError):
        list(evaluation_chunks(ids, 0))

    with pytest.raises(ValueError):
        list(evaluation_chunks(ids[:1], 4))

    with pytest.raises(ValueError):
        list(evaluation_chunks(ids, 4, max_tokens=0))


def test_load_data_rejects_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path)


def test_prepare_data_rejects_empty_corpus(tmp_path):
    raw = tmp_path / "empty.txt"
    raw.write_text("", encoding="utf-8")

    with pytest.raises(ValueError):
        prepare_data(raw, tmp_path / "processed")

~~~~

### tests/test_model.py

~~~~python

import pytest
import torch

from src.model import LanguageModel


MODEL_CFG = {
    "n_layers": 2,
    "d_model": 128,
    "n_heads": 4,
    "d_ff": 512,
    "context_length": 128,
    "dropout": 0.1,
}


def test_model_rejects_invalid_vocab_size():
    with pytest.raises(ValueError):
        LanguageModel(0, MODEL_CFG)


def test_model_rejects_invalid_config():
    invalid_cfg = dict(MODEL_CFG)
    invalid_cfg["n_heads"] = 0

    with pytest.raises(ValueError):
        LanguageModel(66, invalid_cfg)


def test_model_rejects_invalid_token_ids():
    model = LanguageModel(66, MODEL_CFG)

    with pytest.raises(TypeError):
        model(torch.ones(2, 8, dtype=torch.float32))

    with pytest.raises(ValueError):
        model(torch.full((2, 8), -1, dtype=torch.long))

    with pytest.raises(ValueError):
        model(torch.full((2, 8), 66, dtype=torch.long))

    with pytest.raises(ValueError):
        model(torch.zeros(2, 129, dtype=torch.long))


def test_model_weight_tying():
    model = LanguageModel(66, MODEL_CFG)

    assert (
        model.token_embedding.weight
        is model.head.weight
    )


def test_model_output_shape_and_parameter_count():
    model = LanguageModel(66, MODEL_CFG)

    ids = torch.randint(0, 66, (8, 32))

    logits = model(ids)

    assert logits.shape == (8, 32, 66)

    assert (
        model.parameter_count()
        == model.expected_parameter_count()
    )


def test_future_tokens_do_not_change_past_logits():
    torch.manual_seed(42)
    model = LanguageModel(66, MODEL_CFG).eval()

    ids = torch.randint(0, 66, (2, 16))
    changed = ids.clone()
    changed[:, 8:] = (changed[:, 8:] + 1) % 66

    with torch.no_grad():
        original_logits = model(ids)
        changed_logits = model(changed)

    torch.testing.assert_close(
        original_logits[:, :8],
        changed_logits[:, :8],
        rtol=1e-5,
        atol=1e-6,
    )


def test_model_backward_reaches_all_parameters():
    torch.manual_seed(42)
    model = LanguageModel(66, MODEL_CFG)
    ids = torch.randint(0, 66, (2, 17))

    # Dùng token kế tiếp làm target.
    logits = model(ids[:, :-1])
    targets = ids[:, 1:]

    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 66),
        targets.reshape(-1),
    )

    assert torch.isfinite(loss).item()
    loss.backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, f"Missing gradient: {name}"
        assert torch.isfinite(parameter.grad).all().item(), (
            f"Non-finite gradient: {name}"
        )


def test_model_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(42)
    model = LanguageModel(66, MODEL_CFG).eval()
    ids = torch.randint(0, 66, (2, 16))

    with torch.no_grad():
        expected = model(ids)

    path = tmp_path / "model.pt"
    torch.save(model.state_dict(), path)

    restored = LanguageModel(66, MODEL_CFG)
    restored.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)
    )
    restored.eval()

    assert restored.head.weight is restored.token_embedding.weight

    with torch.no_grad():
        actual = restored(ids)

    torch.testing.assert_close(actual, expected)
~~~~

### tests/test_train.py

~~~~python

"""Tests for training, optimizer, checkpoint and resume."""

import copy
import json

import pytest
import torch

from src.data import prepare_data
from src.model import LanguageModel
from src.tokenizer import CharacterTokenizer
from src.train import (
    make_optimizer,
    save_checkpoint,
    load_checkpoint,
    train,
)


def make_model_config():
    """Small model configuration for fast CPU tests."""
    return {
        "n_layers": 1,
        "d_model": 8,
        "n_heads": 2,
        "d_ff": 16,
        "context_length": 4,
        "dropout": 0.1,
    }


def make_training_config(tmp_path, name, data_dir):
    """Create an isolated training configuration."""
    return {
        "seed": 42,
        "device": "cpu",
        "data_dir": str(data_dir),
        "output_dir": str(tmp_path / name / "outputs"),
        "checkpoint_dir": str(tmp_path / name / "checkpoints"),
        "model": make_model_config(),
        "training": {
            "batch_size": 2,
            "steps": 4,
            "eval_interval": 2,
            "eval_tokens": 24,
            "num_threads": 1,
            "learning_rate": 0.0003,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": 0.01,
            "grad_clip": 1.0,
        },
        "generation": {
            "prompt": "ab",
            "max_new_tokens": 2,
        },
    }


def assert_nested_equal(actual, expected):
    """Compare nested dictionaries, lists and tensors."""
    if isinstance(actual, torch.Tensor):
        assert isinstance(expected, torch.Tensor)
        torch.testing.assert_close(
            actual,
            expected,
            rtol=0,
            atol=0,
        )
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            assert_nested_equal(actual[key], expected[key])
    elif isinstance(actual, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            assert_nested_equal(a, b)
    else:
        assert actual == expected


@pytest.fixture
def tiny_dataset(tmp_path):
    """Create a deterministic local dataset."""
    raw_path = tmp_path / "input.txt"
    text = "abcdefghij" * 30
    raw_path.write_text(text, encoding="utf-8")

    data_dir = tmp_path / "processed"
    prepare_data(raw_path, data_dir)

    return data_dir


def test_optimizer_has_no_duplicate_parameters():
    """Tied embedding/head weights must appear only once."""
    model = LanguageModel(10, make_model_config())
    optimizer = make_optimizer(
        model,
        {
            "learning_rate": 0.0003,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": 0.01,
        },
    )

    parameter_ids = []

    for group in optimizer.param_groups:
        parameter_ids.extend(
            id(parameter)
            for parameter in group["params"]
        )

    assert len(parameter_ids) == len(set(parameter_ids))

    model_parameter_ids = {
        id(parameter)
        for parameter in model.parameters()
    }

    assert set(parameter_ids) == model_parameter_ids


def test_checkpoint_roundtrip_restores_training_state(tmp_path):
    """Save and restore model, optimizer, tokenizer and RNG."""
    torch.manual_seed(42)

    cfg = {
        "model": make_model_config(),
        "training": {"num_threads": 1},
    }

    tokenizer = CharacterTokenizer.fit("abcdefghij")
    model = LanguageModel(tokenizer.vocab_size, cfg["model"])

    optimizer = make_optimizer(
        model,
        {
            "learning_rate": 0.0003,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": 0.01,
        },
    )

    # Create optimizer state through one update.
    ids = torch.randint(0, tokenizer.vocab_size, (2, 4))
    logits = model(ids)

    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, tokenizer.vocab_size),
        ids.reshape(-1),
    )

    loss.backward()
    optimizer.step()

    expected_model = copy.deepcopy(model.state_dict())
    expected_optimizer = copy.deepcopy(optimizer.state_dict())

    torch.manual_seed(123)
    expected_rng = torch.get_rng_state().clone()

    path = tmp_path / "checkpoint.pt"

    save_checkpoint(
        path,
        model,
        optimizer,
        tokenizer,
        cfg,
        step=5,
        best=1.25,
        data_sha256="test_dataset_hash",
    )

    # Change RNG and create a new model through checkpoint loading.
    torch.manual_seed(999)

    restored_model, restored_tokenizer, payload = load_checkpoint(
        path,
        device="cpu",
    )

    assert_nested_equal(
        restored_model.state_dict(),
        expected_model,
    )

    assert restored_tokenizer.to_dict() == tokenizer.to_dict()

    assert payload["step"] == 5
    assert payload["best_validation_loss"] == 1.25
    assert payload["data_sha256"] == "test_dataset_hash"

    restored_optimizer = make_optimizer(
        restored_model,
        {
            "learning_rate": 0.0003,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": 0.01,
        },
    )

    restored_optimizer.load_state_dict(payload["optimizer"])

    assert_nested_equal(
        restored_optimizer.state_dict(),
        expected_optimizer,
    )

    torch.testing.assert_close(
      payload["torch_rng"],
      expected_rng,
      rtol=0,
      atol=0,
    )


def test_continuous_training_matches_resumed_training(
    tmp_path,
    tiny_dataset,
):
    """Continuous 4 steps must match 2 steps + resume 2 steps."""
    continuous_cfg = make_training_config(
        tmp_path,
        "continuous",
        tiny_dataset,
    )

    resumed_cfg = make_training_config(
        tmp_path,
        "resumed",
        tiny_dataset,
    )

    # Scenario A: train continuously for 4 steps.
    train(
        continuous_cfg,
        steps=4,
    )

    # Scenario B: train for 2 steps.
    train(
        resumed_cfg,
        steps=2,
    )

    checkpoint_path = (
        tmp_path
        / "resumed"
        / "checkpoints"
        / "latest.pt"
    )

    assert checkpoint_path.is_file()

    # Resume from step 2 and continue to total step 4.
    train(
        resumed_cfg,
        resume=str(checkpoint_path),
        steps=4,
    )

    continuous_checkpoint = load_checkpoint(
        tmp_path / "continuous" / "checkpoints" / "latest.pt"
    )

    resumed_checkpoint = load_checkpoint(
        tmp_path / "resumed" / "checkpoints" / "latest.pt"
    )

    continuous_model, _, continuous_payload = continuous_checkpoint
    resumed_model, _, resumed_payload = resumed_checkpoint

    assert continuous_payload["step"] == 4
    assert resumed_payload["step"] == 4

    # Compare final model parameters.
    assert_nested_equal(
        continuous_model.state_dict(),
        resumed_model.state_dict(),
    )

    # Compare optimizer states.
    assert_nested_equal(
        continuous_payload["optimizer"],
        resumed_payload["optimizer"],
    )

    # Compare final random generator states.
    assert_nested_equal(
        continuous_payload["torch_rng"],
        resumed_payload["torch_rng"],
    )


def test_resume_rejects_mismatched_config(tmp_path, tiny_dataset):
    """Resume must reject a different training configuration."""
    cfg = make_training_config(
        tmp_path,
        "mismatch",
        tiny_dataset,
    )

    train(cfg, steps=2)

    checkpoint_path = (
        tmp_path
        / "mismatch"
        / "checkpoints"
        / "latest.pt"
    )

    changed_cfg = copy.deepcopy(cfg)
    changed_cfg["training"]["learning_rate"] = 0.001

    with pytest.raises(ValueError, match="mismatch"):
        train(
            changed_cfg,
            resume=str(checkpoint_path),
            steps=4,
        )

def test_resume_restores_best_checkpoint_from_its_own_history(
    tmp_path,
    tiny_dataset,
):
    """A future best.pt must not survive a rollback to an older latest.pt."""

    cfg = make_training_config(
        tmp_path,
        "best_history",
        tiny_dataset,
    )

    latest_path = (
        tmp_path
        / "best_history"
        / "checkpoints"
        / "latest.pt"
    )

    best_path = (
        tmp_path
        / "best_history"
        / "checkpoints"
        / "best.pt"
    )

    # Save the legitimate history at step 2.
    train(cfg, steps=2)
    historical_latest = latest_path.read_bytes()

    historical_payload = torch.load(
        latest_path,
        map_location="cpu",
        weights_only=True,
    )

    assert historical_payload["step"] == 2
    assert historical_payload["best_checkpoint"] is not None

    historical_best_step = (
        historical_payload["best_checkpoint"]["step"]
    )

    # Create a newer checkpoint on disk.
    train(cfg, steps=4)

    future_payload = torch.load(
        latest_path,
        map_location="cpu",
        weights_only=True,
    )

    assert future_payload["step"] == 4

    # Simulate a stale best.pt from a future run.
    torch.save(future_payload, best_path)

    # Roll back latest.pt to the historical step 2.
    latest_path.write_bytes(historical_latest)

    # Resume from step 2 and continue to step 3.
    train(
        cfg,
        resume=str(latest_path),
        steps=3,
    )

    restored_best = torch.load(
        best_path,
        map_location="cpu",
        weights_only=True,
    )

    restored_latest = torch.load(
        latest_path,
        map_location="cpu",
        weights_only=True,
    )

    assert restored_latest["step"] == 3

    # The best checkpoint must belong to the resumed history.
    assert restored_best["step"] <= 3

    # best.pt and latest.pt must agree on the best snapshot.
    assert (
        restored_best["step"]
        == restored_latest["best_checkpoint"]["step"]
    )

    assert (
        restored_best["best_validation_loss"]
        == restored_latest["best_checkpoint"]["best_validation_loss"]
    )

    assert historical_best_step <= 2

~~~~

## 8.B. Cấu hình, số liệu và toàn bộ output đã lưu

### configs/baseline.json

~~~~json
{
  "seed": 42,
  "device": "cpu",
  "data_dir": "data/processed",
  "output_dir": "outputs",
  "checkpoint_dir": "checkpoints",
  "model": {
    "n_layers": 2,
    "d_model": 128,
    "n_heads": 4,
    "d_ff": 512,
    "context_length": 128,
    "dropout": 0.1
  },
  "training": {
    "batch_size": 8,
    "steps": 1000,
    "eval_interval": 100,
    "eval_tokens": 4096,
    "num_threads": 1,
    "learning_rate": 0.0003,
    "betas": [
      0.9,
      0.999
    ],
    "eps": 1e-08,
    "weight_decay": 0.01,
    "grad_clip": 1.0
  },
  "generation": {
    "prompt": "ROMEO:\n",
    "max_new_tokens": 100
  },
  "experiments": {
    "seeds": [
      42,
      43,
      44
    ]
  }
}

~~~~

### data/processed/metadata.json

~~~~json
{
  "source": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
  "sha256": "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
  "split_index": 1003854,
  "train_tokens": 1003854,
  "validation_tokens": 111540,
  "vocab_size": 66
}
~~~~

### data/processed/tokenizer.json

~~~~json
{
  "type": "character",
  "chars": [
    "\n",
    " ",
    "!",
    "$",
    "&",
    "'",
    ",",
    "-",
    ".",
    "3",
    ":",
    ";",
    "?",
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "J",
    "K",
    "L",
    "M",
    "N",
    "O",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "U",
    "V",
    "W",
    "X",
    "Y",
    "Z",
    "a",
    "b",
    "c",
    "d",
    "e",
    "f",
    "g",
    "h",
    "i",
    "j",
    "k",
    "l",
    "m",
    "n",
    "o",
    "p",
    "q",
    "r",
    "s",
    "t",
    "u",
    "v",
    "w",
    "x",
    "y",
    "z"
  ],
  "unk_id": 0
}
~~~~

### outputs/environment.json

~~~~json
{
  "python": "3.13.7",
  "torch": "2.15.0+cpu",
  "device": "cpu",
  "platform": "Windows-11-10.0.26200-SP0"
}
~~~~

### outputs/metrics/training.csv

~~~~csv
step,batch_train_loss,train_eval_loss,validation_loss,validation_ppl,validation_tokens
0,,4.1820682138204575,4.190625086426735,66.06407381222537,4096
100,2.709791660308838,2.6711527705192566,2.6772791668772697,14.545463628247393,4096
200,2.5861330032348633,2.591632381081581,2.5721932351589203,13.094512314605556,4096
300,2.5477242469787598,2.5408350005745888,2.5144418999552727,12.359708899790018,4096
400,2.492013931274414,2.510121338069439,2.5007276982069016,12.191362366084261,4096
500,2.467013359069824,2.491099461913109,2.498259961605072,12.161314385446781,4096
600,2.527130126953125,2.473204456269741,2.4675425961613655,11.793429993043262,4096
700,2.434329032897949,2.4512953087687492,2.4477175772190094,11.561927374204076,4096
800,2.3665833473205566,2.459249824285507,2.4516071006655693,11.606985332000592,4096
900,2.45918869972229,2.44015983492136,2.422787196934223,11.277247461640385,4096
1000,2.403731107711792,2.424880377948284,2.4239023476839066,11.289830307182458,4096

~~~~

### outputs/samples/after_train.json

~~~~json
{
  "prompt": "ROMEO:\n",
  "text": "ROMEO:\nAn the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the t",
  "generated_ids": [
    14,
    53,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59
  ],
  "strategy": "greedy",
  "temperature": 1.0,
  "top_k": 0,
  "top_p": 1.0,
  "seed": 42,
  "max_new_tokens": 200,
  "checkpoint": "checkpoints/best.pt"
}
~~~~

### outputs/samples/before_train.json

~~~~json
{
  "prompt": "ROMEO:\n",
  "text": "ROMEO:\n\n\n\n\n\n\n\nrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrIIIIIIIIIIIIIIIIIIZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZ",
  "generated_ids": [
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39
  ],
  "strategy": "greedy",
  "temperature": 1.0,
  "top_k": 0,
  "top_p": 1.0,
  "seed": 42,
  "max_new_tokens": 100
}
~~~~

### outputs/samples/q2_custom.json

~~~~json
[
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nAn the the the the the the the the the the the the the the the the the the the the the the the the t",
    "generated_ids": [
      14,
      53,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59
    ],
    "strategy": "greedy",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "seed": 42,
    "max_new_tokens": 100,
    "setting": "greedy",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nLI maknde by sacheacgind, brstain thy h? lay, w,\nFo hat, hesthemalfd uthy I ondswhas ve fortr arndal",
    "generated_ids": [
      25,
      22,
      2,
      52,
      40,
      50,
      53,
      43,
      44,
      2,
      41,
      64,
      2,
      58,
      40,
      42,
      47,
      44,
      40,
      42,
      46,
      48,
      53,
      43,
      7,
      2,
      41,
      57,
      58,
      59,
      40,
      48,
      53,
      2,
      59,
      47,
      64,
      2,
      47,
      13,
      2,
      51,
      40,
      64,
      7,
      2,
      62,
      7,
      1,
      19,
      54,
      2,
      47,
      40,
      59,
      7,
      2,
      47,
      44,
      58,
      59,
      47,
      44,
      52,
      40,
      51,
      45,
      43,
      2,
      60,
      59,
      47,
      64,
      2,
      22,
      2,
      54,
      53,
      43,
      58,
      62,
      47,
      40,
      58,
      2,
      61,
      44,
      2,
      45,
      54,
      57,
      59,
      57,
      2,
      40,
      57,
      53,
      43,
      40,
      51
    ],
    "strategy": "sample",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "seed": 42,
    "max_new_tokens": 100,
    "setting": "sample_base",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nLI maknd ing s cheacon paker thand hy h? lay, winke hathe thir,\n\n\nWhouthe I me shal we he llllll tof",
    "generated_ids": [
      25,
      22,
      2,
      52,
      40,
      50,
      53,
      43,
      2,
      48,
      53,
      46,
      2,
      58,
      2,
      42,
      47,
      44,
      40,
      42,
      54,
      53,
      2,
      55,
      40,
      50,
      44,
      57,
      2,
      59,
      47,
      40,
      53,
      43,
      2,
      47,
      64,
      2,
      47,
      13,
      2,
      51,
      40,
      64,
      7,
      2,
      62,
      48,
      53,
      50,
      44,
      2,
      47,
      40,
      59,
      47,
      44,
      2,
      59,
      47,
      48,
      57,
      7,
      1,
      1,
      1,
      36,
      47,
      54,
      60,
      59,
      47,
      44,
      2,
      22,
      2,
      52,
      44,
      2,
      58,
      47,
      40,
      51,
      2,
      62,
      44,
      2,
      47,
      44,
      2,
      51,
      51,
      51,
      51,
      51,
      51,
      2,
      59,
      54,
      45
    ],
    "strategy": "sample",
    "temperature": 0.7,
    "top_k": 0,
    "top_p": 1.0,
    "seed": 42,
    "max_new_tokens": 100,
    "setting": "temperature_0.7",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nLI maknde by sacheacgiy ak; mbaan thy h? lay, w,\nFl hat, heetrte lfdoutjuin Gensk ls ve fortrourndal",
    "generated_ids": [
      25,
      22,
      2,
      52,
      40,
      50,
      53,
      43,
      44,
      2,
      41,
      64,
      2,
      58,
      40,
      42,
      47,
      44,
      40,
      42,
      46,
      48,
      64,
      2,
      40,
      50,
      12,
      2,
      52,
      41,
      40,
      40,
      53,
      2,
      59,
      47,
      64,
      2,
      47,
      13,
      2,
      51,
      40,
      64,
      7,
      2,
      62,
      7,
      1,
      19,
      51,
      2,
      47,
      40,
      59,
      7,
      2,
      47,
      44,
      44,
      59,
      57,
      59,
      44,
      2,
      51,
      45,
      43,
      54,
      60,
      59,
      49,
      60,
      48,
      53,
      2,
      20,
      44,
      53,
      58,
      50,
      2,
      51,
      58,
      2,
      61,
      44,
      2,
      45,
      54,
      57,
      59,
      57,
      54,
      60,
      57,
      53,
      43,
      40,
      51
    ],
    "strategy": "sample",
    "temperature": 1.3,
    "top_k": 0,
    "top_p": 1.0,
    "seed": 42,
    "max_new_tokens": 100,
    "setting": "temperature_1.3",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nAn mand nory sacheace ind brstain thy hy ind, w,\nFo hathe thirte and tor in ondsith we o hatrour tof",
    "generated_ids": [
      14,
      53,
      2,
      52,
      40,
      53,
      43,
      2,
      53,
      54,
      57,
      64,
      2,
      58,
      40,
      42,
      47,
      44,
      40,
      42,
      44,
      2,
      48,
      53,
      43,
      2,
      41,
      57,
      58,
      59,
      40,
      48,
      53,
      2,
      59,
      47,
      64,
      2,
      47,
      64,
      2,
      48,
      53,
      43,
      7,
      2,
      62,
      7,
      1,
      19,
      54,
      2,
      47,
      40,
      59,
      47,
      44,
      2,
      59,
      47,
      48,
      57,
      59,
      44,
      2,
      40,
      53,
      43,
      2,
      59,
      54,
      57,
      2,
      48,
      53,
      2,
      54,
      53,
      43,
      58,
      48,
      59,
      47,
      2,
      62,
      44,
      2,
      54,
      2,
      47,
      40,
      59,
      57,
      54,
      60,
      57,
      2,
      59,
      54,
      45
    ],
    "strategy": "sample",
    "temperature": 1.0,
    "top_k": 10,
    "top_p": 1.0,
    "seed": 42,
    "max_new_tokens": 100,
    "setting": "top_k_10",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nLI maknde by sacheaco yonourst an thy hy ind, w,\nFo hathe ndirte lffouthy l ondsith w, o hatr arndal",
    "generated_ids": [
      25,
      22,
      2,
      52,
      40,
      50,
      53,
      43,
      44,
      2,
      41,
      64,
      2,
      58,
      40,
      42,
      47,
      44,
      40,
      42,
      54,
      2,
      64,
      54,
      53,
      54,
      60,
      57,
      58,
      59,
      2,
      40,
      53,
      2,
      59,
      47,
      64,
      2,
      47,
      64,
      2,
      48,
      53,
      43,
      7,
      2,
      62,
      7,
      1,
      19,
      54,
      2,
      47,
      40,
      59,
      47,
      44,
      2,
      53,
      43,
      48,
      57,
      59,
      44,
      2,
      51,
      45,
      45,
      54,
      60,
      59,
      47,
      64,
      2,
      51,
      2,
      54,
      53,
      43,
      58,
      48,
      59,
      47,
      2,
      62,
      7,
      2,
      54,
      2,
      47,
      40,
      59,
      57,
      2,
      40,
      57,
      53,
      43,
      40,
      51
    ],
    "strategy": "sample",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 0.9,
    "seed": 42,
    "max_new_tokens": 100,
    "setting": "top_p_0.9",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nAn the the the the the the the the the the the the the the the the the the the the the the the the t",
    "generated_ids": [
      14,
      53,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59
    ],
    "strategy": "greedy",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "seed": 43,
    "max_new_tokens": 100,
    "setting": "greedy",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nEt do ot le oou inu outhat s matherpld lFith f?\nI't mend critoise podotl ble s h pulindounoul;\nEthas",
    "generated_ids": [
      18,
      59,
      2,
      43,
      54,
      2,
      54,
      59,
      2,
      51,
      44,
      2,
      54,
      54,
      60,
      2,
      48,
      53,
      60,
      2,
      54,
      60,
      59,
      47,
      40,
      59,
      2,
      58,
      2,
      52,
      40,
      59,
      47,
      44,
      57,
      55,
      51,
      43,
      2,
      51,
      19,
      48,
      59,
      47,
      2,
      45,
      13,
      1,
      22,
      6,
      59,
      2,
      52,
      44,
      53,
      43,
      2,
      42,
      57,
      48,
      59,
      54,
      48,
      58,
      44,
      2,
      55,
      54,
      43,
      54,
      59,
      51,
      2,
      41,
      51,
      44,
      2,
      58,
      2,
      47,
      2,
      55,
      60,
      51,
      48,
      53,
      43,
      54,
      60,
      53,
      54,
      60,
      51,
      12,
      1,
      18,
      59,
      47,
      40,
      58
    ],
    "strategy": "sample",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "seed": 43,
    "max_new_tokens": 100,
    "setting": "sample_base",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nSe fo or le oou inu ore athe mathers hillll ther te men ct itore.\nCoroto ble s h pelondound yorsthas",
    "generated_ids": [
      32,
      44,
      2,
      45,
      54,
      2,
      54,
      57,
      2,
      51,
      44,
      2,
      54,
      54,
      60,
      2,
      48,
      53,
      60,
      2,
      54,
      57,
      44,
      2,
      40,
      59,
      47,
      44,
      2,
      52,
      40,
      59,
      47,
      44,
      57,
      58,
      2,
      47,
      48,
      51,
      51,
      51,
      51,
      2,
      59,
      47,
      44,
      57,
      2,
      59,
      44,
      2,
      52,
      44,
      53,
      2,
      42,
      59,
      2,
      48,
      59,
      54,
      57,
      44,
      9,
      1,
      16,
      54,
      57,
      54,
      59,
      54,
      2,
      41,
      51,
      44,
      2,
      58,
      2,
      47,
      2,
      55,
      44,
      51,
      54,
      53,
      43,
      54,
      60,
      53,
      43,
      2,
      64,
      54,
      57,
      58,
      59,
      47,
      40,
      58
    ],
    "strategy": "sample",
    "temperature": 0.7,
    "top_k": 0,
    "top_p": 1.0,
    "seed": 43,
    "max_new_tokens": 100,
    "setting": "temperature_0.7",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nEt do ot leooou ilu outhat s matherp;\nK.Fil th?\n he m!\n\nON idoise CGTkil bless h pBlinkFNERIUSTES:\nT",
    "generated_ids": [
      18,
      59,
      2,
      43,
      54,
      2,
      54,
      59,
      2,
      51,
      44,
      54,
      54,
      54,
      60,
      2,
      48,
      51,
      60,
      2,
      54,
      60,
      59,
      47,
      40,
      59,
      2,
      58,
      2,
      52,
      40,
      59,
      47,
      44,
      57,
      55,
      12,
      1,
      24,
      9,
      19,
      48,
      51,
      2,
      59,
      47,
      13,
      1,
      2,
      47,
      44,
      2,
      52,
      3,
      1,
      1,
      28,
      27,
      2,
      48,
      43,
      54,
      48,
      58,
      44,
      2,
      16,
      20,
      33,
      50,
      48,
      51,
      2,
      41,
      51,
      44,
      58,
      58,
      2,
      47,
      2,
      55,
      15,
      51,
      48,
      53,
      50,
      19,
      27,
      18,
      31,
      22,
      34,
      32,
      33,
      18,
      32,
      11,
      1,
      33
    ],
    "strategy": "sample",
    "temperature": 1.3,
    "top_k": 0,
    "top_p": 1.0,
    "seed": 43,
    "max_new_tokens": 100,
    "setting": "temperature_1.3",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nSe fo br te oow ill oron hasthathers hillll t s ber men st idor,\nAnodoto ble s h welindound warathas",
    "generated_ids": [
      32,
      44,
      2,
      45,
      54,
      2,
      41,
      57,
      2,
      59,
      44,
      2,
      54,
      54,
      62,
      2,
      48,
      51,
      51,
      2,
      54,
      57,
      54,
      53,
      2,
      47,
      40,
      58,
      59,
      47,
      40,
      59,
      47,
      44,
      57,
      58,
      2,
      47,
      48,
      51,
      51,
      51,
      51,
      2,
      59,
      2,
      58,
      2,
      41,
      44,
      57,
      2,
      52,
      44,
      53,
      2,
      58,
      59,
      2,
      48,
      43,
      54,
      57,
      7,
      1,
      14,
      53,
      54,
      43,
      54,
      59,
      54,
      2,
      41,
      51,
      44,
      2,
      58,
      2,
      47,
      2,
      62,
      44,
      51,
      48,
      53,
      43,
      54,
      60,
      53,
      43,
      2,
      62,
      40,
      57,
      40,
      59,
      47,
      40,
      58
    ],
    "strategy": "sample",
    "temperature": 1.0,
    "top_k": 10,
    "top_p": 1.0,
    "seed": 43,
    "max_new_tokens": 100,
    "setting": "top_k_10",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nEt do ot le oou int outhat s mathers hillil thir te men ct idor,\nAnodoto ble s h pulindound yorath,\n",
    "generated_ids": [
      18,
      59,
      2,
      43,
      54,
      2,
      54,
      59,
      2,
      51,
      44,
      2,
      54,
      54,
      60,
      2,
      48,
      53,
      59,
      2,
      54,
      60,
      59,
      47,
      40,
      59,
      2,
      58,
      2,
      52,
      40,
      59,
      47,
      44,
      57,
      58,
      2,
      47,
      48,
      51,
      51,
      48,
      51,
      2,
      59,
      47,
      48,
      57,
      2,
      59,
      44,
      2,
      52,
      44,
      53,
      2,
      42,
      59,
      2,
      48,
      43,
      54,
      57,
      7,
      1,
      14,
      53,
      54,
      43,
      54,
      59,
      54,
      2,
      41,
      51,
      44,
      2,
      58,
      2,
      47,
      2,
      55,
      60,
      51,
      48,
      53,
      43,
      54,
      60,
      53,
      43,
      2,
      64,
      54,
      57,
      40,
      59,
      47,
      7,
      1
    ],
    "strategy": "sample",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 0.9,
    "seed": 43,
    "max_new_tokens": 100,
    "setting": "top_p_0.9",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nAn the the the the the the the the the the the the the the the the the the the the the the the the t",
    "generated_ids": [
      14,
      53,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59
    ],
    "strategy": "greedy",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "seed": 44,
    "max_new_tokens": 100,
    "setting": "greedy",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nRig ulthais ind thch r me,ay thishithe fs, pthar dome arith four ath y\nFillthes lid pe That kefouous",
    "generated_ids": [
      31,
      48,
      46,
      2,
      60,
      51,
      59,
      47,
      40,
      48,
      58,
      2,
      48,
      53,
      43,
      2,
      59,
      47,
      42,
      47,
      2,
      57,
      2,
      52,
      44,
      7,
      40,
      64,
      2,
      59,
      47,
      48,
      58,
      47,
      48,
      59,
      47,
      44,
      2,
      45,
      58,
      7,
      2,
      55,
      59,
      47,
      40,
      57,
      2,
      43,
      54,
      52,
      44,
      2,
      40,
      57,
      48,
      59,
      47,
      2,
      45,
      54,
      60,
      57,
      2,
      40,
      59,
      47,
      2,
      64,
      1,
      19,
      48,
      51,
      51,
      59,
      47,
      44,
      58,
      2,
      51,
      48,
      43,
      2,
      55,
      44,
      2,
      33,
      47,
      40,
      59,
      2,
      50,
      44,
      45,
      54,
      60,
      54,
      60,
      58
    ],
    "strategy": "sample",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "seed": 44,
    "max_new_tokens": 100,
    "setting": "sample_base",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nAnd ile cis tol thch thel, yousis he me s y thar dourindith four ath y tinethe\nWhid pe that thangous",
    "generated_ids": [
      14,
      53,
      43,
      2,
      48,
      51,
      44,
      2,
      42,
      48,
      58,
      2,
      59,
      54,
      51,
      2,
      59,
      47,
      42,
      47,
      2,
      59,
      47,
      44,
      51,
      7,
      2,
      64,
      54,
      60,
      58,
      48,
      58,
      2,
      47,
      44,
      2,
      52,
      44,
      2,
      58,
      2,
      64,
      2,
      59,
      47,
      40,
      57,
      2,
      43,
      54,
      60,
      57,
      48,
      53,
      43,
      48,
      59,
      47,
      2,
      45,
      54,
      60,
      57,
      2,
      40,
      59,
      47,
      2,
      64,
      2,
      59,
      48,
      53,
      44,
      59,
      47,
      44,
      1,
      36,
      47,
      48,
      43,
      2,
      55,
      44,
      2,
      59,
      47,
      40,
      59,
      2,
      59,
      47,
      40,
      53,
      46,
      54,
      60,
      58
    ],
    "strategy": "sample",
    "temperature": 0.7,
    "top_k": 0,
    "top_p": 1.0,
    "seed": 44,
    "max_new_tokens": 100,
    "setting": "temperature_0.7",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nRig ulthcis ind ERch rame,ay beis? bse fs, pthar domatarit' fodr ath y\nFilpthes lid petheat kefouCus",
    "generated_ids": [
      31,
      48,
      46,
      2,
      60,
      51,
      59,
      47,
      42,
      48,
      58,
      2,
      48,
      53,
      43,
      2,
      18,
      31,
      42,
      47,
      2,
      57,
      40,
      52,
      44,
      7,
      40,
      64,
      2,
      41,
      44,
      48,
      58,
      13,
      2,
      41,
      58,
      44,
      2,
      45,
      58,
      7,
      2,
      55,
      59,
      47,
      40,
      57,
      2,
      43,
      54,
      52,
      40,
      59,
      40,
      57,
      48,
      59,
      6,
      2,
      45,
      54,
      43,
      57,
      2,
      40,
      59,
      47,
      2,
      64,
      1,
      19,
      48,
      51,
      55,
      59,
      47,
      44,
      58,
      2,
      51,
      48,
      43,
      2,
      55,
      44,
      59,
      47,
      44,
      40,
      59,
      2,
      50,
      44,
      45,
      54,
      60,
      16,
      60,
      58
    ],
    "strategy": "sample",
    "temperature": 1.3,
    "top_k": 0,
    "top_p": 1.0,
    "seed": 44,
    "max_new_tokens": 100,
    "setting": "temperature_1.3",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nAnd ilt bis ind thy. fome, the ishithe fr, toure st atarith four ath thtillene\nWh the theat brd mous",
    "generated_ids": [
      14,
      53,
      43,
      2,
      48,
      51,
      59,
      2,
      41,
      48,
      58,
      2,
      48,
      53,
      43,
      2,
      59,
      47,
      64,
      9,
      2,
      45,
      54,
      52,
      44,
      7,
      2,
      59,
      47,
      44,
      2,
      48,
      58,
      47,
      48,
      59,
      47,
      44,
      2,
      45,
      57,
      7,
      2,
      59,
      54,
      60,
      57,
      44,
      2,
      58,
      59,
      2,
      40,
      59,
      40,
      57,
      48,
      59,
      47,
      2,
      45,
      54,
      60,
      57,
      2,
      40,
      59,
      47,
      2,
      59,
      47,
      59,
      48,
      51,
      51,
      44,
      53,
      44,
      1,
      36,
      47,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      40,
      59,
      2,
      41,
      57,
      43,
      2,
      52,
      54,
      60,
      58
    ],
    "strategy": "sample",
    "temperature": 1.0,
    "top_k": 10,
    "top_p": 1.0,
    "seed": 44,
    "max_new_tokens": 100,
    "setting": "top_k_10",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nRig ulthais ind thy nd me, yourishithe fr, pthar domatarith four ath y\nFillthes lid pe ouliverd gous",
    "generated_ids": [
      31,
      48,
      46,
      2,
      60,
      51,
      59,
      47,
      40,
      48,
      58,
      2,
      48,
      53,
      43,
      2,
      59,
      47,
      64,
      2,
      53,
      43,
      2,
      52,
      44,
      7,
      2,
      64,
      54,
      60,
      57,
      48,
      58,
      47,
      48,
      59,
      47,
      44,
      2,
      45,
      57,
      7,
      2,
      55,
      59,
      47,
      40,
      57,
      2,
      43,
      54,
      52,
      40,
      59,
      40,
      57,
      48,
      59,
      47,
      2,
      45,
      54,
      60,
      57,
      2,
      40,
      59,
      47,
      2,
      64,
      1,
      19,
      48,
      51,
      51,
      59,
      47,
      44,
      58,
      2,
      51,
      48,
      43,
      2,
      55,
      44,
      2,
      54,
      60,
      51,
      48,
      61,
      44,
      57,
      43,
      2,
      46,
      54,
      60,
      58
    ],
    "strategy": "sample",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 0.9,
    "seed": 44,
    "max_new_tokens": 100,
    "setting": "top_p_0.9",
    "checkpoint": "checkpoints/best.pt"
  }
]
~~~~

### outputs/samples/q3_comparison.json

~~~~json
[
  {
    "custom": {
      "prompt": "ROMEO:\n",
      "text": "ROMEO:\nLI maknde by sacheacgind, brstain thy h? lay, w,\nFo hat, hesthemalfd uthy I ondswhas ve fortr arndal",
      "generated_ids": [
        25,
        22,
        2,
        52,
        40,
        50,
        53,
        43,
        44,
        2,
        41,
        64,
        2,
        58,
        40,
        42,
        47,
        44,
        40,
        42,
        46,
        48,
        53,
        43,
        7,
        2,
        41,
        57,
        58,
        59,
        40,
        48,
        53,
        2,
        59,
        47,
        64,
        2,
        47,
        13,
        2,
        51,
        40,
        64,
        7,
        2,
        62,
        7,
        1,
        19,
        54,
        2,
        47,
        40,
        59,
        7,
        2,
        47,
        44,
        58,
        59,
        47,
        44,
        52,
        40,
        51,
        45,
        43,
        2,
        60,
        59,
        47,
        64,
        2,
        22,
        2,
        54,
        53,
        43,
        58,
        62,
        47,
        40,
        58,
        2,
        61,
        44,
        2,
        45,
        54,
        57,
        59,
        57,
        2,
        40,
        57,
        53,
        43,
        40,
        51
      ],
      "strategy": "sample",
      "temperature": 1.0,
      "top_k": 0,
      "top_p": 1.0,
      "seed": 42,
      "max_new_tokens": 100
    },
    "gpt2": {
      "model": "openai-community/gpt2",
      "prompt": "ROMEO:\n",
      "seed": 42,
      "strategy": "sample",
      "temperature": 1.0,
      "top_k": 0,
      "top_p": 1.0,
      "max_new_tokens": 100,
      "text": "ROMEO:\n\nCIS 903 Request Details:\n\nCertificate-based CryptoNote Injection Publishing\n\nCan provide clients with the ability to ACK clients and cooperate in several DNS based attack scenarios.\n\nCertificate-based smtp based injection\n\nAgainst Kerberos Injection instance (KEM unit)\n\nWSL Toolkity 4.5.17 Console Gateway in DCE 9/Note Twisted 7.1 Client UI Caballero, Linux, JavaScript and Web UI"
    }
  },
  {
    "custom": {
      "prompt": "ROMEO:\n",
      "text": "ROMEO:\nEt do ot le oou inu outhat s matherpld lFith f?\nI't mend critoise podotl ble s h pulindounoul;\nEthas",
      "generated_ids": [
        18,
        59,
        2,
        43,
        54,
        2,
        54,
        59,
        2,
        51,
        44,
        2,
        54,
        54,
        60,
        2,
        48,
        53,
        60,
        2,
        54,
        60,
        59,
        47,
        40,
        59,
        2,
        58,
        2,
        52,
        40,
        59,
        47,
        44,
        57,
        55,
        51,
        43,
        2,
        51,
        19,
        48,
        59,
        47,
        2,
        45,
        13,
        1,
        22,
        6,
        59,
        2,
        52,
        44,
        53,
        43,
        2,
        42,
        57,
        48,
        59,
        54,
        48,
        58,
        44,
        2,
        55,
        54,
        43,
        54,
        59,
        51,
        2,
        41,
        51,
        44,
        2,
        58,
        2,
        47,
        2,
        55,
        60,
        51,
        48,
        53,
        43,
        54,
        60,
        53,
        54,
        60,
        51,
        12,
        1,
        18,
        59,
        47,
        40,
        58
      ],
      "strategy": "sample",
      "temperature": 1.0,
      "top_k": 0,
      "top_p": 1.0,
      "seed": 43,
      "max_new_tokens": 100
    },
    "gpt2": {
      "model": "openai-community/gpt2",
      "prompt": "ROMEO:\n",
      "seed": 43,
      "strategy": "sample",
      "temperature": 1.0,
      "top_k": 0,
      "top_p": 1.0,
      "max_new_tokens": 100,
      "text": "ROMEO:\n\nThis allows users to take full ownership of copyrighted works. For instance, you can buy copies under your own name, but then you can take any contribution to derive ownership of what and who made and wrote it. Likewise, if you purchase units, you can donate royalties, embed your graphic-design work in magazines under your own name, show your work online, or distribute it alive with real-time readership among people you'd swear never heard of.\n\nCOMPITHINUM:"
    }
  },
  {
    "custom": {
      "prompt": "ROMEO:\n",
      "text": "ROMEO:\nRig ulthais ind thch r me,ay thishithe fs, pthar dome arith four ath y\nFillthes lid pe That kefouous",
      "generated_ids": [
        31,
        48,
        46,
        2,
        60,
        51,
        59,
        47,
        40,
        48,
        58,
        2,
        48,
        53,
        43,
        2,
        59,
        47,
        42,
        47,
        2,
        57,
        2,
        52,
        44,
        7,
        40,
        64,
        2,
        59,
        47,
        48,
        58,
        47,
        48,
        59,
        47,
        44,
        2,
        45,
        58,
        7,
        2,
        55,
        59,
        47,
        40,
        57,
        2,
        43,
        54,
        52,
        44,
        2,
        40,
        57,
        48,
        59,
        47,
        2,
        45,
        54,
        60,
        57,
        2,
        40,
        59,
        47,
        2,
        64,
        1,
        19,
        48,
        51,
        51,
        59,
        47,
        44,
        58,
        2,
        51,
        48,
        43,
        2,
        55,
        44,
        2,
        33,
        47,
        40,
        59,
        2,
        50,
        44,
        45,
        54,
        60,
        54,
        60,
        58
      ],
      "strategy": "sample",
      "temperature": 1.0,
      "top_k": 0,
      "top_p": 1.0,
      "seed": 44,
      "max_new_tokens": 100
    },
    "gpt2": {
      "model": "openai-community/gpt2",
      "prompt": "ROMEO:\n",
      "seed": 44,
      "strategy": "sample",
      "temperature": 1.0,
      "top_k": 0,
      "top_p": 1.0,
      "max_new_tokens": 100,
      "text": "ROMEO:\n\n- Not invalid in Linux. It immediately loads high path length 400 bits, replaces previous default syntax.\n\n- Currently invalid in Linux. It does not load directory matchline or repeatEXP when pit-@%N is zero.\n\n\n(need interop).\n\n\n19\\/03/29: Added configURUME set_kid_enable flag to dummy script.\n\n(added configURUME command in special coding case.)\n\nOptionally use autocmd, depending"
    }
  }
]
~~~~

### outputs/samples/q3_extended.json

~~~~json
[
  {
    "model": "openai-community/gpt2",
    "prompt": "JULIET:\nWhat light through yonder window breaks?",
    "seed": 42,
    "strategy": "greedy",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "max_new_tokens": 100,
    "text": "JULIET:\nWhat light through yonder window breaks?\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\n",
    "experiment": "greedy"
  },
  {
    "model": "openai-community/gpt2",
    "prompt": "JULIET:\nWhat light through yonder window breaks?",
    "seed": 43,
    "strategy": "greedy",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "max_new_tokens": 100,
    "text": "JULIET:\nWhat light through yonder window breaks?\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\n",
    "experiment": "greedy"
  },
  {
    "model": "openai-community/gpt2",
    "prompt": "JULIET:\nWhat light through yonder window breaks?",
    "seed": 44,
    "strategy": "greedy",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "max_new_tokens": 100,
    "text": "JULIET:\nWhat light through yonder window breaks?\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\n",
    "experiment": "greedy"
  },
  {
    "model": "openai-community/gpt2",
    "prompt": "JULIET:\nWhat light through yonder window breaks?",
    "seed": 42,
    "strategy": "sample",
    "temperature": 0.7,
    "top_k": 0,
    "top_p": 1.0,
    "max_new_tokens": 100,
    "text": "JULIET:\nWhat light through yonder window breaks?\n\nISRAEL:\n\nA long time ago.\n\nISRAEL:\n\nCan't find it.\n\nLORD:\n\nI've seen it made.\n\nISRAEL:\n\nI saw it.\n\nLORD:\n\nAnd I think I saw it.\n\nISRAEL:\n\nBut I'm not sure what.\n\nISRAEL:\n\nI don't know.\n\nLORD:\n\n",
    "experiment": "temperature_0.7"
  },
  {
    "model": "openai-community/gpt2",
    "prompt": "JULIET:\nWhat light through yonder window breaks?",
    "seed": 43,
    "strategy": "sample",
    "temperature": 0.7,
    "top_k": 0,
    "top_p": 1.0,
    "max_new_tokens": 100,
    "text": "JULIET:\nWhat light through yonder window breaks?\n\nJULIET:\n\nI see.\n\nJULIET:\n\nYou see?\n\nJULIET:\n\nAs you've seen, in a few words.\n\nJULIET:\n\nI see, ma'am.\n\nJULIET:\n\nYou see.\n\nJULIET:\n\nAnd I am so surprised, I swear.\n\nJULIET:\n\nThe light",
    "experiment": "temperature_0.7"
  },
  {
    "model": "openai-community/gpt2",
    "prompt": "JULIET:\nWhat light through yonder window breaks?",
    "seed": 44,
    "strategy": "sample",
    "temperature": 0.7,
    "top_k": 0,
    "top_p": 1.0,
    "max_new_tokens": 100,
    "text": "JULIET:\nWhat light through yonder window breaks?\n\nMARTIN:\n\nI don't know. It's a dark place, it's not like I know where that story ends.\n\nMARTIN:\n\nIt's a place that doesn't exist.\n\nMARTIN:\n\nI'm just in the middle of it.\n\nMARTIN:\n\nWe're in the middle of it.\n\nCOOKING:\n\n(They all look at each other. MARTIN reaches",
    "experiment": "temperature_0.7"
  },
  {
    "model": "openai-community/gpt2",
    "prompt": "JULIET:\nWhat light through yonder window breaks?",
    "seed": 42,
    "strategy": "sample",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "max_new_tokens": 100,
    "text": "JULIET:\nWhat light through yonder window breaks? JUDIS: Isn't it hot more than I'd like it? JUDIS: It doesn't get much hotter than this inside AC power station. You're not going to notice me! Okay c'mon, car sm--- histes gotta concern you. How can you believe you think you can just see me by a tiny windowy chamber stocked with electronics? Yep, simple. Credit the tinkerer for this piece of good information. DID YOU SEE MORE OF THESE SWITCH",
    "experiment": "temperature_1.0"
  },
  {
    "model": "openai-community/gpt2",
    "prompt": "JULIET:\nWhat light through yonder window breaks?",
    "seed": 43,
    "strategy": "sample",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "max_new_tokens": 100,
    "text": "JULIET:\nWhat light through yonder window breaks? HARRY Wilson: Every ash-damned gal Too full of light draw my spirits light dreaming under my cold, translucent shade.\n• LGBT individuals are long overdue redress in American public opinion on transgender concepts of sexuality and gender identity, and in our public accommodations and hiring practices . • [ The New York Times Notes Had Conceived Since 2003 , Sixth Edition , by U.S. Census Bureau ].",
    "experiment": "temperature_1.0"
  },
  {
    "model": "openai-community/gpt2",
    "prompt": "JULIET:\nWhat light through yonder window breaks?",
    "seed": 44,
    "strategy": "sample",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "max_new_tokens": 100,
    "text": "JULIET:\nWhat light through yonder window breaks?\n\nMIRANDA: It immediately breaks high, and 400 feet high. (appears to get low as he rides off into the far desert). The timber frame shatters and gouges pit-top, all around 40 degrees or so down the dusty terraces. (1951 photos) Elveh's lone tread of 30 feet was draped from a crack in the wallpaper with a dry-clean cloth lit on in by 24 yards of white sunshine. He has managed to avoid darkness,",
    "experiment": "temperature_1.0"
  }
]
~~~~

### Văn bản sinh đầy đủ theo từng lượt

Các khối dưới đây trình bày nguyên trường text để đọc trực tiếp. Chúng bao gồm prompt ban đầu.

### Trước và sau train · before_train.json · seed 42

~~~~text
ROMEO:







rrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrIIIIIIIIIIIIIIIIIIZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZ
~~~~

### Trước và sau train · after_train.json · seed 42

~~~~text
ROMEO:
An the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the t
~~~~

### Q2 · greedy · seed 42

~~~~text
ROMEO:
An the the the the the the the the the the the the the the the the the the the the the the the the t
~~~~

### Q2 · sample_base · seed 42

~~~~text
ROMEO:
LI maknde by sacheacgind, brstain thy h? lay, w,
Fo hat, hesthemalfd uthy I ondswhas ve fortr arndal
~~~~

### Q2 · temperature_0.7 · seed 42

~~~~text
ROMEO:
LI maknd ing s cheacon paker thand hy h? lay, winke hathe thir,


Whouthe I me shal we he llllll tof
~~~~

### Q2 · temperature_1.3 · seed 42

~~~~text
ROMEO:
LI maknde by sacheacgiy ak; mbaan thy h? lay, w,
Fl hat, heetrte lfdoutjuin Gensk ls ve fortrourndal
~~~~

### Q2 · top_k_10 · seed 42

~~~~text
ROMEO:
An mand nory sacheace ind brstain thy hy ind, w,
Fo hathe thirte and tor in ondsith we o hatrour tof
~~~~

### Q2 · top_p_0.9 · seed 42

~~~~text
ROMEO:
LI maknde by sacheaco yonourst an thy hy ind, w,
Fo hathe ndirte lffouthy l ondsith w, o hatr arndal
~~~~

### Q2 · greedy · seed 43

~~~~text
ROMEO:
An the the the the the the the the the the the the the the the the the the the the the the the the t
~~~~

### Q2 · sample_base · seed 43

~~~~text
ROMEO:
Et do ot le oou inu outhat s matherpld lFith f?
I't mend critoise podotl ble s h pulindounoul;
Ethas
~~~~

### Q2 · temperature_0.7 · seed 43

~~~~text
ROMEO:
Se fo or le oou inu ore athe mathers hillll ther te men ct itore.
Coroto ble s h pelondound yorsthas
~~~~

### Q2 · temperature_1.3 · seed 43

~~~~text
ROMEO:
Et do ot leooou ilu outhat s matherp;
K.Fil th?
 he m!

ON idoise CGTkil bless h pBlinkFNERIUSTES:
T
~~~~

### Q2 · top_k_10 · seed 43

~~~~text
ROMEO:
Se fo br te oow ill oron hasthathers hillll t s ber men st idor,
Anodoto ble s h welindound warathas
~~~~

### Q2 · top_p_0.9 · seed 43

~~~~text
ROMEO:
Et do ot le oou int outhat s mathers hillil thir te men ct idor,
Anodoto ble s h pulindound yorath,
~~~~

### Q2 · greedy · seed 44

~~~~text
ROMEO:
An the the the the the the the the the the the the the the the the the the the the the the the the t
~~~~

### Q2 · sample_base · seed 44

~~~~text
ROMEO:
Rig ulthais ind thch r me,ay thishithe fs, pthar dome arith four ath y
Fillthes lid pe That kefouous
~~~~

### Q2 · temperature_0.7 · seed 44

~~~~text
ROMEO:
And ile cis tol thch thel, yousis he me s y thar dourindith four ath y tinethe
Whid pe that thangous
~~~~

### Q2 · temperature_1.3 · seed 44

~~~~text
ROMEO:
Rig ulthcis ind ERch rame,ay beis? bse fs, pthar domatarit' fodr ath y
Filpthes lid petheat kefouCus
~~~~

### Q2 · top_k_10 · seed 44

~~~~text
ROMEO:
And ilt bis ind thy. fome, the ishithe fr, toure st atarith four ath thtillene
Wh the theat brd mous
~~~~

### Q2 · top_p_0.9 · seed 44

~~~~text
ROMEO:
Rig ulthais ind thy nd me, yourishithe fr, pthar domatarith four ath y
Fillthes lid pe ouliverd gous
~~~~

### Q3 · custom · seed 42

~~~~text
ROMEO:
LI maknde by sacheacgind, brstain thy h? lay, w,
Fo hat, hesthemalfd uthy I ondswhas ve fortr arndal
~~~~

### Q3 · gpt2 · seed 42

~~~~text
ROMEO:

CIS 903 Request Details:

Certificate-based CryptoNote Injection Publishing

Can provide clients with the ability to ACK clients and cooperate in several DNS based attack scenarios.

Certificate-based smtp based injection

Against Kerberos Injection instance (KEM unit)

WSL Toolkity 4.5.17 Console Gateway in DCE 9/Note Twisted 7.1 Client UI Caballero, Linux, JavaScript and Web UI
~~~~

### Q3 · custom · seed 43

~~~~text
ROMEO:
Et do ot le oou inu outhat s matherpld lFith f?
I't mend critoise podotl ble s h pulindounoul;
Ethas
~~~~

### Q3 · gpt2 · seed 43

~~~~text
ROMEO:

This allows users to take full ownership of copyrighted works. For instance, you can buy copies under your own name, but then you can take any contribution to derive ownership of what and who made and wrote it. Likewise, if you purchase units, you can donate royalties, embed your graphic-design work in magazines under your own name, show your work online, or distribute it alive with real-time readership among people you'd swear never heard of.

COMPITHINUM:
~~~~

### Q3 · custom · seed 44

~~~~text
ROMEO:
Rig ulthais ind thch r me,ay thishithe fs, pthar dome arith four ath y
Fillthes lid pe That kefouous
~~~~

### Q3 · gpt2 · seed 44

~~~~text
ROMEO:

- Not invalid in Linux. It immediately loads high path length 400 bits, replaces previous default syntax.

- Currently invalid in Linux. It does not load directory matchline or repeatEXP when pit-@%N is zero.


(need interop).


19\/03/29: Added configURUME set_kid_enable flag to dummy script.

(added configURUME command in special coding case.)

Optionally use autocmd, depending
~~~~

### Q3 Extended · greedy · seed 42

~~~~text
JULIET:
What light through yonder window breaks?

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

~~~~

### Q3 Extended · greedy · seed 43

~~~~text
JULIET:
What light through yonder window breaks?

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

~~~~

### Q3 Extended · greedy · seed 44

~~~~text
JULIET:
What light through yonder window breaks?

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

~~~~

### Q3 Extended · temperature_0.7 · seed 42

~~~~text
JULIET:
What light through yonder window breaks?

ISRAEL:

A long time ago.

ISRAEL:

Can't find it.

LORD:

I've seen it made.

ISRAEL:

I saw it.

LORD:

And I think I saw it.

ISRAEL:

But I'm not sure what.

ISRAEL:

I don't know.

LORD:

~~~~

### Q3 Extended · temperature_0.7 · seed 43

~~~~text
JULIET:
What light through yonder window breaks?

JULIET:

I see.

JULIET:

You see?

JULIET:

As you've seen, in a few words.

JULIET:

I see, ma'am.

JULIET:

You see.

JULIET:

And I am so surprised, I swear.

JULIET:

The light
~~~~

### Q3 Extended · temperature_0.7 · seed 44

~~~~text
JULIET:
What light through yonder window breaks?

MARTIN:

I don't know. It's a dark place, it's not like I know where that story ends.

MARTIN:

It's a place that doesn't exist.

MARTIN:

I'm just in the middle of it.

MARTIN:

We're in the middle of it.

COOKING:

(They all look at each other. MARTIN reaches
~~~~

### Q3 Extended · temperature_1.0 · seed 42

~~~~text
JULIET:
What light through yonder window breaks? JUDIS: Isn't it hot more than I'd like it? JUDIS: It doesn't get much hotter than this inside AC power station. You're not going to notice me! Okay c'mon, car sm--- histes gotta concern you. How can you believe you think you can just see me by a tiny windowy chamber stocked with electronics? Yep, simple. Credit the tinkerer for this piece of good information. DID YOU SEE MORE OF THESE SWITCH
~~~~

### Q3 Extended · temperature_1.0 · seed 43

~~~~text
JULIET:
What light through yonder window breaks? HARRY Wilson: Every ash-damned gal Too full of light draw my spirits light dreaming under my cold, translucent shade.
• LGBT individuals are long overdue redress in American public opinion on transgender concepts of sexuality and gender identity, and in our public accommodations and hiring practices . • [ The New York Times Notes Had Conceived Since 2003 , Sixth Edition , by U.S. Census Bureau ].
~~~~

### Q3 Extended · temperature_1.0 · seed 44

~~~~text
JULIET:
What light through yonder window breaks?

MIRANDA: It immediately breaks high, and 400 feet high. (appears to get low as he rides off into the far desert). The timber frame shatters and gouges pit-top, all around 40 degrees or so down the dusty terraces. (1951 photos) Elveh's lone tread of 30 feet was draped from a crack in the wallpaper with a dry-clean cloth lit on in by 24 yards of white sunshine. He has managed to avoid darkness,
~~~~
