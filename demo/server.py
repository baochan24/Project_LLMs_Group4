"""Local presentation demo. Run: python demo/server.py (no extra dependencies)."""
import csv
import json
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from src.train import load_checkpoint
from src.generate import filter_logits

model, tokenizer, checkpoint = load_checkpoint(ROOT / 'checkpoints/best.pt')
model.eval()
lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def reply(self, value, status=200):
        body = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split('?')[0]
        if path == '/api/info':
            with (ROOT / 'outputs/metrics/training.csv').open() as f:
                metrics = list(csv.DictReader(f))
            samples = {}
            for name in ('before_train', 'after_train', 'q2_custom', 'q3_comparison', 'q3_extended'):
                file = ROOT / 'outputs/samples' / (name + '.json')
                if file.exists():
                    samples[name] = json.loads(file.read_text(encoding='utf-8'))
            return self.reply(dict(parameters=model.parameter_count(), vocab=tokenizer.vocab_size,
                                   config=model.cfg, step=checkpoint['step'],
                                   loss=checkpoint['best_validation_loss'], metrics=metrics, samples=samples))
        files = {'/': 'index.html', '/app.js': 'app.js', '/style.css': 'style.css'}
        if path not in files:
            return self.reply({'error': 'Không tìm thấy'}, 404)
        file = Path(__file__).parent / files[path]
        body = file.read_bytes()
        self.send_response(200)
        self.send_header('Content-Type', {'html': 'text/html', 'js': 'text/javascript', 'css': 'text/css'}[file.suffix[1:]] + '; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != '/api/generate':
            return self.reply({'error': 'Không tìm thấy'}, 404)
        try:
            size = int(self.headers.get('Content-Length', 0))
            if not 0 < size <= 16000:
                raise ValueError('Yêu cầu quá lớn hoặc rỗng')
            data = json.loads(self.rfile.read(size))
            prompt = data.get('prompt')
            if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 1000:
                raise ValueError('Nhập prompt từ 1 đến 1.000 ký tự')
            count, seed = int(data['count']), int(data['seed'])
            temp, top_p, top_k = float(data['temperature']), float(data['top_p']), int(data['top_k'])
            strategy = data['strategy']
            if not (1 <= count <= 500 and 0 <= seed <= 2147483647 and math.isfinite(temp) and .1 <= temp <= 2 and math.isfinite(top_p) and 0 < top_p <= 1 and 0 <= top_k <= tokenizer.vocab_size and strategy in ('sample', 'greedy')):
                raise ValueError('Tham số sinh không hợp lệ')
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            return self.reply({'error': str(exc)}, 400)
        if not lock.acquire(blocking=False):
            return self.reply({'error': 'Model đang chạy. Vui lòng thử lại sau.'}, 409)
        try:
            self.send_response(200)
            self.send_header('Content-Type', 'application/x-ndjson; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()

            def emit(value):
                self.wfile.write((json.dumps(value, ensure_ascii=False) + '\n').encode())
                self.wfile.flush()

            unknown = sorted(set(c for c in prompt if c not in tokenizer.stoi))
            emit({'type': 'start', 'prompt': tokenizer.decode(tokenizer.encode(prompt)), 'unknown': unknown})
            ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
            rng = torch.Generator().manual_seed(seed)
            start = time.perf_counter()
            with torch.inference_mode():
                for index in range(count):
                    logits = model(ids[:, -model.cfg['context_length']:])[:, -1, :]
                    probs = (logits if strategy == 'greedy' else filter_logits(logits / temp, top_k, top_p)).softmax(-1)
                    nxt = logits.argmax(-1, keepdim=True) if strategy == 'greedy' else torch.multinomial(probs, 1, generator=rng)
                    values, indices = probs[0].topk(5)
                    ids = torch.cat((ids, nxt), dim=1)
                    emit({'type': 'token', 'token': tokenizer.decode([nxt.item()]), 'index': index + 1,
                          'candidates': [{'text': tokenizer.decode([i]), 'prob': p} for i, p in zip(indices.tolist(), values.tolist())]})
            emit({'type': 'done', 'elapsed': time.perf_counter() - start, 'count': count})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            try:
                emit({'type': 'error', 'error': str(exc)})
            except OSError:
                pass
        finally:
            lock.release()


if __name__ == '__main__':
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    print(f'Demo ready: http://127.0.0.1:{port} | checkpoint step {checkpoint["step"]}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', port), Handler).serve_forever()
