const $ = id => document.getElementById(id);
let info, controller, running = false;
document.querySelectorAll('.tab').forEach(button => button.onclick = () => {
  document.querySelectorAll('.tab,.panel').forEach(el => el.classList.remove('active'));
  button.classList.add('active'); $(button.dataset.tab).classList.add('active');
});
document.querySelectorAll('[data-prompt]').forEach(button => button.onclick = () => { $('prompt').value = button.dataset.prompt + (button.dataset.prompt.endsWith(':') ? '\n' : ''); });
$('temperature').oninput = () => $('temp-value').textContent = $('temperature').value;
$('strategy').onchange = () => {
  const greedy = $('strategy').value === 'greedy';
  ['temperature','top_k','top_p'].forEach(id => $(id).disabled = greedy);
  $('sampling-hint').textContent = greedy ? 'Greedy không sử dụng temperature, top-k hoặc top-p.' : 'Thấp → ổn định hơn · Cao → đa dạng hơn';
};
$('fullscreen').onclick = async () => { try { if (document.fullscreenElement) await document.exitFullscreen(); else await document.documentElement.requestFullscreen(); } catch { $('notice').textContent = 'Trình duyệt chưa hỗ trợ toàn màn hình. Có thể sử dụng F11.'; } };
$('copy').onclick = async () => { try { await navigator.clipboard.writeText($('prompt-output').textContent + $('generated-output').textContent); $('copy').textContent = 'Đã sao chép ✓'; setTimeout(() => $('copy').textContent = 'Sao chép kết quả ↗', 1800); } catch { $('notice').textContent = 'Không thể sao chép tự động. Bạn có thể chọn và copy văn bản.'; } };
$('stop').onclick = () => controller?.abort();
function candidates(items) {
  $('candidates').replaceChildren();
  items.forEach(item => {
    const box = document.createElement('div'); box.className = 'candidate';
    const row = document.createElement('div'); row.className = 'candidate-top';
    const label = document.createElement('span'); label.textContent = item.text === '\n' ? '↵' : item.text === ' ' ? '␣' : item.text;
    const value = document.createElement('small'); value.textContent = (item.prob * 100).toFixed(1) + '%';
    const bar = document.createElement('div'); bar.className = 'bar';
    const fill = document.createElement('i'); fill.style.width = `${item.prob * 100}%`;
    row.append(label, value); bar.append(fill); box.append(row, bar); $('candidates').append(box);
  });
}
$('generate').onclick = async () => {
  if (running) return;
  if (!$('prompt').value.trim()) { $('notice').textContent = 'Hãy nhập prompt trước khi chạy.'; return; }
  for (const id of ['count','seed','top_k','top_p']) { if (!$(id).checkValidity()) { $(id).reportValidity(); return; } }
  running = true; controller = new AbortController();
  $('generate').disabled = true; $('stop').hidden = false; $('notice').textContent = '';
  $('empty').hidden = true; $('output').hidden = false; $('prompt-output').textContent = ''; $('generated-output').textContent = '';
  $('token-count').textContent = '0'; $('elapsed').textContent = '—'; $('run-status').textContent = 'ĐANG SUY LUẬN';
  const data = {prompt: $('prompt').value, strategy: $('strategy').value};
  ['count','seed','temperature','top_k','top_p'].forEach(id => data[id] = Number($(id).value));
  let complete = false;
  try {
    const response = await fetch('/api/generate', {method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(data), signal: controller.signal});
    if (!response.ok) throw new Error((await response.json()).error);
    const reader = response.body.getReader(), decoder = new TextDecoder(); let buffer = '';
    while (true) {
      const {value, done} = await reader.read(); if (done) break;
      buffer += decoder.decode(value, {stream:true});
      let newline;
      while ((newline = buffer.indexOf('\n')) >= 0) {
        const event = JSON.parse(buffer.slice(0,newline)); buffer = buffer.slice(newline+1);
        if (event.type === 'start') { $('prompt-output').textContent = event.prompt; if(event.unknown.length) $('notice').textContent = 'Ký tự ngoài vocabulary: ' + event.unknown.join(' ') + '. Model nhận các ký tự này dưới dạng <UNK>.'; }
        if (event.type === 'token') { $('generated-output').textContent += event.token; $('token-count').textContent = event.index; candidates(event.candidates); }
        if (event.type === 'done') { complete = true; $('elapsed').textContent = event.elapsed.toFixed(2) + ' s'; $('run-status').textContent = 'HOÀN TẤT'; }
        if (event.type === 'error') throw new Error(event.error);
      }
    }
    if (!complete) throw new Error('Kết nối kết thúc trước khi model hoàn tất.');
  } catch(error) { $('run-status').textContent = error.name === 'AbortError' ? 'ĐÃ DỪNG' : 'CÓ LỖI'; if (error.name !== 'AbortError') $('notice').textContent = error.message; }
  finally { running = false; $('generate').disabled = false; $('stop').hidden = true; }
};
function drawChart(rows) {
  const data = rows.filter(r => r.validation_loss !== '' && Number.isFinite(Number(r.validation_loss)));
  if (!data.length) { $('loss-chart').textContent = 'Chưa có dữ liệu loss.'; return; }
  const W=1000,H=240,L=50,R=20,T=20,B=30;
  const min=Math.floor(Math.min(...data.map(r=>+r.validation_loss),...data.map(r=>+r.train_eval_loss))*2)/2-.1;
  const max=Math.ceil(Math.max(...data.map(r=>+r.validation_loss),...data.map(r=>+r.train_eval_loss))*2)/2;
  const end=Math.max(...data.map(r=>+r.step),1), x=s=>L+s/end*(W-L-R), y=v=>H-B-(v-min)/(max-min)*(H-T-B);
  const ns='http://www.w3.org/2000/svg'; const svg=document.createElementNS(ns,'svg'); svg.setAttribute('viewBox',`0 0 ${W} ${H}`); svg.setAttribute('role','img'); svg.setAttribute('aria-label','Đồ thị train và validation loss theo bước huấn luyện');
  function element(tag, attrs, text) { const el=document.createElementNS(ns,tag); Object.entries(attrs).forEach(([k,v])=>el.setAttribute(k,v)); if(text!==undefined) el.textContent=text; svg.append(el); return el; }
  for(let i=0;i<=4;i++){const v=min+(max-min)*i/4; element('line',{x1:L,x2:W-R,y1:y(v),y2:y(v),stroke:'#e5e8df'}); element('text',{x:5,y:y(v)+4,fill:'#7c887c','font-size':11},v.toFixed(1));}
  [0,end/2,end].forEach(s=>element('text',{x:x(s),y:H-5,fill:'#7c887c','font-size':11,'text-anchor':'middle'},Math.round(s)+' steps'));
  [['train_eval_loss','#245c45'],['validation_loss','#b99546']].forEach(([key,color])=>{element('polyline',{points:data.map(r=>`${x(+r.step)},${y(+r[key])}`).join(' '),fill:'none',stroke:color,'stroke-width':2.5});data.forEach(r=>{const p=element('circle',{cx:x(+r.step),cy:y(+r[key]),r:3,fill:color});const t=document.createElementNS(ns,'title');t.textContent=`Step ${r.step}: ${Number(r[key]).toFixed(4)}`;p.append(t);});});
  $('loss-chart').replaceChildren(svg); $('loss-summary').textContent = `VALIDATION ${Number(data[0].validation_loss).toFixed(3)} → ${Number(data.at(-1).validation_loss).toFixed(3)}`;
}
function showComparison() {
  const sample = info.samples.q3_comparison?.[Number($('comparison-select').value)];
  if (!sample) { $('custom-sample').textContent = 'Chưa có bản ghi Q3.'; return; }
  $('custom-sample').textContent = sample.custom.text; $('gpt-sample').textContent = sample.gpt2.text;
  $('comparison-meta').textContent = `Bản ghi Q3 có sẵn · Custom: ${sample.custom.strategy}, seed ${sample.custom.seed}, ${sample.custom.max_new_tokens} token ký tự · GPT-2: ${sample.gpt2.strategy}, seed ${sample.gpt2.seed}, ${sample.gpt2.max_new_tokens} token BPE. Số token không tương đương số ký tự giữa hai model.`;
}
$('comparison-select').onchange = showComparison;
fetch('/api/info').then(r=>{if(!r.ok)throw Error('Không đọc được thông tin model');return r.json();}).then(data=>{
  info=data; $('parameters').replaceChildren(document.createTextNode(data.parameters.toLocaleString('vi-VN'))); const small=document.createElement('small');small.textContent='tham số';$('parameters').append(small);
  $('spec').textContent = `${data.config.n_layers} layers / ${data.config.n_heads} heads / d_model ${data.config.d_model} · Context ${data.config.context_length} · Vocabulary ${data.vocab}`;
  $('checkpoint').textContent = `best.pt · step ${data.step} · validation loss ${data.loss.toFixed(4)}`;
  $('top_k').max=data.vocab; drawChart(data.metrics);
  $('before').textContent = data.samples.before_train?.text || 'Chưa có bản ghi'; $('after').textContent = data.samples.after_train?.text || 'Chưa có bản ghi';
  (data.samples.q3_comparison || []).forEach((sample,i)=>{ const option=document.createElement('option');option.value=i;option.textContent=`${i+1}. ${sample.custom.prompt.replaceAll('\n',' ')} · seed ${sample.custom.seed}`;$('comparison-select').append(option); });
  showComparison();
}).catch(error=>{ $('checkpoint').textContent='Không kết nối được backend';$('notice').textContent=error.message + '. Hãy mở trang qua python demo/server.py.'; });
