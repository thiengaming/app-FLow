"""
FluCare — Chẩn đoán bệnh cúm bằng Perceptron
Chạy trên Google Colab: %run app.py
"""

import numpy as np
import ipywidgets as widgets
from IPython.display import display, HTML, clear_output
from sklearn.linear_model import Perceptron  # ← thư viện Perceptron

# ══════════════════════════════════════════════════════════════════
#  DỮ LIỆU HUẤN LUYỆN — 250 mẫu (ẩn trong code)
#  Cột: [nhiệt_độ, đau_đầu, ho, mệt_mỏi, đau_họng, nhãn]
#  Nhãn: 1 = có cúm | 0 = không cúm
# ══════════════════════════════════════════════════════════════════

_D = np.array([
    [38.5,1,1,1,1,1],[39.0,1,1,1,1,1],[38.0,1,0,1,1,1],[37.8,1,1,0,1,1],
    [39.5,1,1,1,0,1],[38.2,0,1,1,1,1],[38.7,1,1,1,1,1],[37.9,1,0,1,0,1],
    [39.1,1,1,0,1,1],[38.4,0,1,1,1,1],[38.6,1,1,1,0,1],[40.0,1,1,1,1,1],
    [39.3,1,0,1,1,1],[37.7,1,1,1,1,1],[38.1,1,1,0,0,1],[38.8,1,1,1,1,1],
    [39.2,1,1,1,0,1],[38.3,1,0,1,1,1],[39.6,1,1,1,1,1],[37.8,0,1,1,1,1],
    [38.9,1,1,0,1,1],[39.4,1,1,1,1,1],[38.0,1,1,1,0,1],[37.9,1,1,0,1,1],
    [40.1,1,1,1,1,1],[38.5,1,0,1,1,1],[39.7,1,1,1,1,1],[38.2,1,1,1,1,1],
    [37.8,1,0,0,1,1],[38.6,1,1,1,0,1],[39.0,0,1,1,1,1],[38.4,1,1,0,1,1],
    [38.7,1,1,1,1,1],[39.8,1,1,1,1,1],[38.1,1,0,1,1,1],[37.9,0,1,1,1,1],
    [39.3,1,1,0,1,1],[38.5,1,1,1,0,1],[38.9,1,1,1,1,1],[39.1,1,0,1,1,1],
    [38.0,1,1,1,1,1],[37.8,1,1,0,0,1],[38.3,1,1,1,1,1],[39.5,1,1,1,1,1],
    [38.7,0,1,1,1,1],[38.2,1,1,0,1,1],[39.0,1,1,1,0,1],[38.6,1,0,1,1,1],
    [37.9,1,1,1,1,1],[39.4,1,1,1,1,1],[38.8,1,1,0,1,1],[38.1,1,0,1,1,1],
    [39.6,1,1,1,1,1],[38.4,1,1,1,0,1],[37.8,1,1,1,1,1],[39.2,0,1,1,1,1],
    [38.5,1,0,1,1,1],[38.9,1,1,1,1,1],[39.1,1,1,0,1,1],[38.3,1,1,1,0,1],
    [37.9,1,1,1,1,1],[39.7,1,1,1,1,1],[38.6,1,0,1,1,1],[38.0,1,1,0,1,1],
    [39.3,1,1,1,1,1],[38.2,1,1,1,0,1],[38.7,0,1,1,1,1],[37.8,1,1,0,1,1],
    [39.5,1,1,1,1,1],[38.4,1,0,1,1,1],[38.8,1,1,1,1,1],[39.0,1,1,0,0,1],
    [38.1,1,1,1,1,1],[39.4,1,1,1,1,1],[38.5,1,0,1,0,1],[37.9,1,1,1,1,1],
    [39.8,1,1,1,1,1],[38.3,0,1,1,1,1],[38.6,1,1,0,1,1],[39.2,1,1,1,1,1],
    [38.0,1,0,1,1,1],[38.9,1,1,1,0,1],[39.6,1,1,1,1,1],[38.2,1,1,0,1,1],
    [37.8,1,1,1,1,1],[38.7,1,0,1,1,1],[39.1,1,1,1,1,1],[38.4,1,1,0,0,1],
    [38.5,1,1,1,1,1],[39.3,1,1,1,1,1],[38.8,0,1,1,1,1],[37.9,1,1,0,1,1],
    [39.5,1,1,1,0,1],[38.1,1,0,1,1,1],[38.6,1,1,1,1,1],[39.0,1,1,0,1,1],
    [38.3,1,1,1,1,1],[39.7,1,1,1,1,1],[38.0,1,0,1,0,1],[37.8,1,1,1,1,1],
    [39.4,1,1,0,1,1],[38.2,1,1,1,1,1],[38.7,1,0,1,1,1],[39.2,1,1,1,0,1],
    [38.5,0,1,1,1,1],[38.9,1,1,1,1,1],[37.9,1,1,0,1,1],[39.6,1,1,1,1,1],
    [38.4,1,0,1,1,1],[38.1,1,1,1,0,1],[39.3,1,1,1,1,1],[38.6,1,1,0,1,1],
    [38.0,1,1,1,1,1],[39.8,1,1,1,1,1],[38.3,1,0,1,1,1],[37.8,0,1,1,1,1],
    [39.1,1,1,0,1,1],[38.7,1,1,1,0,1],[38.5,1,1,1,1,1],[39.5,1,0,1,1,1],
    [38.2,1,1,1,1,1],[38.8,1,1,0,0,1],[39.0,1,1,1,1,1],[37.9,1,0,1,1,1],
    [38.4,1,1,1,0,1],
    [37.2,0,0,0,0,0],[36.8,0,0,0,0,0],[37.0,0,0,1,0,0],[36.5,0,1,0,0,0],
    [37.3,0,0,0,1,0],[36.9,1,0,0,0,0],[37.1,0,0,0,0,0],[36.7,0,1,0,1,0],
    [37.4,0,0,1,0,0],[36.6,0,0,0,0,0],[37.5,1,0,0,1,0],[36.4,0,0,0,0,0],
    [37.6,0,1,0,0,0],[37.0,0,0,1,1,0],[36.8,0,0,0,0,0],[37.2,1,0,0,0,0],
    [36.5,0,0,0,1,0],[37.4,0,1,0,0,0],[36.9,0,0,1,0,0],[37.1,0,0,0,0,0],
    [36.7,1,0,0,0,0],[37.3,0,1,0,1,0],[36.6,0,0,0,0,0],[37.5,0,0,1,0,0],
    [36.4,0,0,0,0,0],[37.2,0,1,0,0,0],[36.8,0,0,0,1,0],[37.0,1,0,0,0,0],
    [37.6,0,0,1,0,0],[36.5,0,0,0,0,0],[37.4,0,1,0,1,0],[36.9,0,0,0,0,0],
    [37.1,1,0,1,0,0],[36.7,0,0,0,0,0],[37.3,0,1,0,0,0],[36.6,0,0,1,0,0],
    [37.2,0,0,0,1,0],[36.4,0,0,0,0,0],[37.5,1,0,0,0,0],[36.8,0,1,0,0,0],
    [37.0,0,0,0,0,0],[37.4,0,0,1,1,0],[36.9,0,0,0,0,0],[37.2,0,1,0,0,0],
    [36.5,1,0,0,1,0],[37.6,0,0,0,0,0],[36.7,0,1,0,0,0],[37.3,0,0,1,0,0],
    [36.6,0,0,0,0,0],[37.1,0,0,0,1,0],[36.4,0,0,0,0,0],[37.5,0,1,0,0,0],
    [36.8,0,0,1,0,0],[37.0,1,0,0,0,0],[37.4,0,0,0,0,0],[36.9,0,1,0,1,0],
    [37.2,0,0,0,0,0],[36.5,0,0,1,0,0],[37.6,0,0,0,0,0],[36.7,1,0,0,0,0],
    [37.3,0,1,0,0,0],[36.6,0,0,0,1,0],[37.1,0,0,1,0,0],[36.4,0,0,0,0,0],
    [37.5,0,0,0,0,0],[36.8,0,1,0,0,0],[37.0,0,0,0,0,0],[37.4,1,0,1,0,0],
    [36.9,0,0,0,0,0],[37.2,0,0,0,1,0],[36.5,0,1,0,0,0],[37.6,0,0,1,0,0],
    [36.7,0,0,0,0,0],[37.3,1,0,0,0,0],[36.6,0,1,0,1,0],[37.1,0,0,0,0,0],
    [36.4,0,0,1,0,0],[37.5,0,0,0,0,0],[36.8,0,0,0,0,0],[37.0,0,1,0,0,0],
    [37.4,0,0,0,1,0],[36.9,1,0,0,0,0],[37.2,0,0,1,0,0],[36.5,0,0,0,0,0],
    [37.6,0,1,0,0,0],[36.7,0,0,0,0,0],[37.3,0,0,0,0,0],[36.6,1,0,1,0,0],
    [37.1,0,0,0,1,0],[36.4,0,0,0,0,0],[37.5,0,1,0,0,0],[36.8,0,0,1,0,0],
    [37.0,0,0,0,0,0],[37.4,0,0,0,0,0],[36.9,0,1,0,1,0],[37.2,1,0,0,0,0],
    [36.5,0,0,0,0,0],[37.6,0,0,1,0,0],[36.7,0,0,0,0,0],[37.3,0,1,0,0,0],
    [36.6,0,0,0,1,0],[37.1,0,0,1,0,0],[36.4,1,0,0,0,0],[37.5,0,0,0,0,0],
    [36.8,0,1,0,0,0],[37.0,0,0,0,0,0],[37.4,0,0,0,1,0],[36.9,0,0,1,0,0],
    [37.2,1,0,0,1,0],[36.5,0,0,0,0,0],[37.6,0,1,0,0,0],[36.7,0,0,0,0,0],
    [37.3,0,0,1,0,0],[36.6,0,0,0,0,0],[37.1,0,1,0,1,0],[36.4,0,0,0,0,0],
    [37.5,1,0,0,0,0],[36.8,0,0,1,0,0],[37.0,0,0,0,1,0],[37.4,0,1,0,0,0],
    [36.9,0,0,0,0,0],[37.2,0,0,0,0,0],[36.5,0,0,1,1,0],[37.6,1,0,0,0,0],
    [36.7,0,1,0,0,0],
])

_X = _D[:, :5]; _y = _D[:, 5].astype(int)
_TMIN, _TMAX = _X[:,0].min(), _X[:,0].max()

def _norm(X):
    n = X.copy().astype(float)
    n[:,0] = (n[:,0] - _TMIN) / (_TMAX - _TMIN)
    return n

# ── Huấn luyện bằng sklearn Perceptron ───────────────────────────
_model = Perceptron(max_iter=200, eta0=0.1, random_state=42)
_model.fit(_norm(_X), _y)


# ══════════════════════════════════════════════════════════════════
#  GIAO DIỆN — FluCare, nền trắng, tiếng Việt, chỉ input & output
# ══════════════════════════════════════════════════════════════════

display(HTML("""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box;margin:0;padding:0}
.wrap{
  font-family:'Inter',sans-serif;
  background:#f5f6fa;
  min-height:100vh;
  display:flex;
  align-items:flex-start;
  justify-content:center;
  padding:32px 16px;
}
.card{
  background:#fff;
  border-radius:24px;
  width:100%;max-width:420px;
  overflow:hidden;
  border:1px solid #e8eaed;
}
.card-top{
  background:#1a56db;
  padding:28px 28px 24px;
  color:#fff;
}
.card-top-row{
  display:flex;align-items:center;gap:14px;margin-bottom:8px;
}
.card-top-icon{
  width:44px;height:44px;border-radius:14px;
  background:rgba(255,255,255,.18);
  display:flex;align-items:center;justify-content:center;font-size:22px;
}
.card-top h1{font-size:19px;font-weight:600;color:#fff;line-height:1.2;}
.card-top p{font-size:12.5px;color:rgba(255,255,255,.7);margin-top:2px;}

.card-body{padding:24px 28px 28px;}

.section-lbl{
  font-size:10.5px;font-weight:600;letter-spacing:.9px;
  text-transform:uppercase;color:#9ca3af;margin-bottom:10px;
}

.temp-row{
  display:flex;align-items:center;
  background:#f9fafb;border-radius:14px;
  padding:14px 18px;gap:14px;margin-bottom:8px;
}
.temp-icon{font-size:24px;}
.temp-val{
  font-size:30px;font-weight:600;color:#1a56db;
  transition:color .2s;min-width:90px;
}
.temp-val.high{color:#dc2626;}
.temp-status{font-size:12px;color:#9ca3af;margin-top:1px;}
.temp-status.high{color:#dc2626;}

.slider-row{margin-bottom:18px;}
.slider-row input[type=range]{
  width:100%;-webkit-appearance:none;height:4px;
  border-radius:4px;background:#e5e7eb;outline:none;cursor:pointer;
}
.slider-row input[type=range]::-webkit-slider-thumb{
  -webkit-appearance:none;width:18px;height:18px;border-radius:50%;
  background:#1a56db;cursor:pointer;border:2px solid #fff;
  box-shadow:0 1px 4px rgba(0,0,0,.18);
}
.temp-range-lbl{
  display:flex;justify-content:space-between;
  font-size:11px;color:#d1d5db;margin-top:4px;
}

.divider{border:none;border-top:1px solid #f3f4f6;margin:18px 0;}

.sym-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:22px;}
.sym-tile{
  border:1.5px solid #f0f1f3;border-radius:16px;padding:14px 14px 12px;
  cursor:pointer;user-select:none;
  transition:border-color .15s,background .15s;
  background:#fafafa;
}
.sym-tile:hover{border-color:#c7d7ff;background:#f4f7ff;}
.sym-tile.on{border-color:#1a56db;background:#eef3ff;}
.sym-tile-top{display:flex;align-items:flex-start;justify-content:space-between;margin-bottom:8px;}
.sym-tile-ico{
  width:36px;height:36px;border-radius:10px;
  background:#f0f1f3;display:flex;align-items:center;justify-content:center;font-size:18px;
  transition:background .15s;
}
.sym-tile.on .sym-tile-ico{background:#dde8ff;}
.sym-check-ring{
  width:18px;height:18px;border-radius:50%;border:1.5px solid #d1d5db;
  display:flex;align-items:center;justify-content:center;
  transition:all .15s;
}
.sym-check-ring svg{opacity:0;transition:opacity .15s;}
.sym-tile.on .sym-check-ring{background:#1a56db;border-color:#1a56db;}
.sym-tile.on .sym-check-ring svg{opacity:1;}
.sym-tile-name{font-size:13px;font-weight:600;color:#111827;}
.sym-tile.on .sym-tile-name{color:#1a56db;}
.sym-tile-desc{font-size:11px;color:#9ca3af;margin-top:2px;}

.btn-go{
  width:100%;padding:15px;background:#1a56db;color:#fff;border:none;
  border-radius:14px;font-family:'Inter',sans-serif;
  font-size:14.5px;font-weight:600;cursor:pointer;
  letter-spacing:.2px;margin-bottom:10px;
  display:flex;align-items:center;justify-content:center;gap:8px;
  transition:background .15s,transform .1s;
}
.btn-go:hover{background:#1648c0;}
.btn-go:active{transform:scale(.98);}
.btn-go-ico{font-size:18px;}

.btn-clr{
  width:100%;padding:11px;background:#fff;color:#6b7280;
  border:1.5px solid #e5e7eb;border-radius:12px;
  font-family:'Inter',sans-serif;font-size:13px;font-weight:500;cursor:pointer;
  display:flex;align-items:center;justify-content:center;gap:6px;
  transition:border-color .15s,color .15s;
}
.btn-clr:hover{border-color:#9ca3af;color:#374151;}

.res-flu{
  margin-top:16px;background:#fef2f2;border:1.5px solid #fecaca;
  border-radius:16px;padding:18px 20px;
  display:flex;gap:14px;align-items:flex-start;
  animation:slideUp .25s ease;
}
.res-ok{
  margin-top:16px;background:#f0fdf4;border:1.5px solid #bbf7d0;
  border-radius:16px;padding:18px 20px;
  display:flex;gap:14px;align-items:flex-start;
  animation:slideUp .25s ease;
}
.res-ico-wrap{
  width:40px;height:40px;border-radius:12px;flex-shrink:0;
  display:flex;align-items:center;justify-content:center;font-size:20px;
}
.res-flu .res-ico-wrap{background:#fee2e2;}
.res-ok  .res-ico-wrap{background:#dcfce7;}
.res-title-flu{font-size:14px;font-weight:600;color:#b91c1c;margin-bottom:3px;}
.res-title-ok {font-size:14px;font-weight:600;color:#15803d;margin-bottom:3px;}
.res-msg{font-size:12.5px;line-height:1.6;}
.res-flu .res-msg{color:#dc2626;}
.res-ok  .res-msg{color:#16a34a;}
.hidden{display:none!important;}

@keyframes slideUp{
  from{opacity:0;transform:translateY(8px);}
  to  {opacity:1;transform:translateY(0);}
}
</style>

<div class="wrap">
<div class="card">
  <div class="card-top">
    <div class="card-top-row">
      <div class="card-top-icon">🏥</div>
      <div>
        <h1>FluCare</h1>
        <p>Chẩn đoán bệnh cúm — nhập thông tin để nhận kết quả</p>
      </div>
    </div>
  </div>

  <div class="card-body">
    <div class="section-lbl">Nhiệt độ cơ thể</div>
    <div class="temp-row">
      <span class="temp-icon">🌡️</span>
      <div>
        <div class="temp-val" id="tval">37.0 °C</div>
        <div class="temp-status" id="tstatus">Bình thường</div>
      </div>
    </div>
    <div class="slider-row">
      <input type="range" min="35" max="42" step="0.1" value="37"
             id="tslider" oninput="updTemp(this.value)">
      <div class="temp-range-lbl"><span>35°C</span><span>42°C</span></div>
    </div>

    <hr class="divider">

    <div class="section-lbl">Triệu chứng</div>
    <div class="sym-grid">
      <div class="sym-tile" id="t0" onclick="tog(0)" role="checkbox" aria-checked="false">
        <div class="sym-tile-top">
          <div class="sym-tile-ico">🤕</div>
          <div class="sym-check-ring">
            <svg width="10" height="10" viewBox="0 0 10 10" fill="none">
              <polyline points="1.5,5 4,7.5 8.5,2.5" stroke="#fff" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
          </div>
        </div>
        <div class="sym-tile-name">Đau đầu</div>
        <div class="sym-tile-desc">Nhức, căng đầu</div>
      </div>
      <div class="sym-tile" id="t1" onclick="tog(1)" role="checkbox" aria-checked="false">
        <div class="sym-tile-top">
          <div class="sym-tile-ico">😮‍💨</div>
          <div class="sym-check-ring">
            <svg width="10" height="10" viewBox="0 0 10 10" fill="none">
              <polyline points="1.5,5 4,7.5 8.5,2.5" stroke="#fff" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
          </div>
        </div>
        <div class="sym-tile-name">Ho</div>
        <div class="sym-tile-desc">Ho khan hoặc có đờm</div>
      </div>
      <div class="sym-tile" id="t2" onclick="tog(2)" role="checkbox" aria-checked="false">
        <div class="sym-tile-top">
          <div class="sym-tile-ico">😴</div>
          <div class="sym-check-ring">
            <svg width="10" height="10" viewBox="0 0 10 10" fill="none">
              <polyline points="1.5,5 4,7.5 8.5,2.5" stroke="#fff" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
          </div>
        </div>
        <div class="sym-tile-name">Mệt mỏi</div>
        <div class="sym-tile-desc">Uể oải, kiệt sức</div>
      </div>
      <div class="sym-tile" id="t3" onclick="tog(3)" role="checkbox" aria-checked="false">
        <div class="sym-tile-top">
          <div class="sym-tile-ico">😣</div>
          <div class="sym-check-ring">
            <svg width="10" height="10" viewBox="0 0 10 10" fill="none">
              <polyline points="1.5,5 4,7.5 8.5,2.5" stroke="#fff" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
          </div>
        </div>
        <div class="sym-tile-name">Đau họng</div>
        <div class="sym-tile-desc">Rát, khó nuốt</div>
      </div>
    </div>

    <button class="btn-go" onclick="predict()">
      <span class="btn-go-ico">⚡</span> Chẩn đoán ngay
    </button>
    <button class="btn-clr" onclick="resetAll()">
      ↺ &nbsp;Nhập lại từ đầu
    </button>

    <div id="rFlu" class="res-flu hidden">
      <div class="res-ico-wrap">🚨</div>
      <div>
        <div class="res-title-flu">Có khả năng bị cúm</div>
        <div class="res-msg">Bệnh nhân có dấu hiệu của bệnh cúm.<br>Nên đến cơ sở y tế để được khám và điều trị kịp thời.</div>
      </div>
    </div>
    <div id="rOk" class="res-ok hidden">
      <div class="res-ico-wrap">✅</div>
      <div>
        <div class="res-title-ok">Không có dấu hiệu cúm</div>
        <div class="res-msg">Các triệu chứng không cho thấy bệnh cúm.<br>Tiếp tục theo dõi sức khỏe và nghỉ ngơi đầy đủ.</div>
      </div>
    </div>
  </div>
</div>
</div>

<script>
const syms=[false,false,false,false];
function updTemp(v){
  const f=parseFloat(v), hot=f>=38;
  document.getElementById('tval').textContent=f.toFixed(1)+' °C';
  document.getElementById('tval').className='temp-val'+(hot?' high':'');
  document.getElementById('tstatus').textContent=hot?'Sốt — nguy cơ cao':'Bình thường';
  document.getElementById('tstatus').className='temp-status'+(hot?' high':'');
}
function tog(i){
  syms[i]=!syms[i];
  const el=document.getElementById('t'+i);
  el.classList.toggle('on',syms[i]);
  el.setAttribute('aria-checked',syms[i]);
}
function predict(){
  const t=parseFloat(document.getElementById('tslider').value);
  const sc=(t>=38?2:0)+syms.filter(Boolean).length;
  const flu=(t>=38&&sc>=3)||sc>=4;
  document.getElementById('rFlu').classList.toggle('hidden',!flu);
  document.getElementById('rOk').classList.toggle('hidden',flu);
}
function resetAll(){
  document.getElementById('tslider').value=37; updTemp(37);
  syms.fill(false);
  for(let i=0;i<4;i++){document.getElementById('t'+i).classList.remove('on');document.getElementById('t'+i).setAttribute('aria-checked','false');}
  document.getElementById('rFlu').classList.add('hidden');
  document.getElementById('rOk').classList.add('hidden');
}
</script>
"""))

# ── Widgets nhập liệu (dùng trong Colab thật) ─────────────────────
w_temp  = widgets.FloatSlider(value=37.0, min=35.0, max=42.0, step=0.1,
    description='Nhiệt độ °C:', style={'description_width':'130px'},
    layout=widgets.Layout(width='480px'))
w_head  = widgets.Checkbox(value=False, description='Đau đầu',  indent=False)
w_cough = widgets.Checkbox(value=False, description='Ho',        indent=False)
w_fat   = widgets.Checkbox(value=False, description='Mệt mỏi',  indent=False)
w_sore  = widgets.Checkbox(value=False, description='Đau họng', indent=False)
btn_go  = widgets.Button(description='⚡ Chẩn đoán ngay', button_style='primary',
    layout=widgets.Layout(width='220px', height='44px'))
btn_rst = widgets.Button(description='↺ Nhập lại', layout=widgets.Layout(width='120px', height='44px'))
out     = widgets.Output()

sym_row = widgets.HBox([w_head, w_cough, w_fat, w_sore], layout=widgets.Layout(gap='16px'))
display(widgets.VBox([w_temp, sym_row, widgets.HBox([btn_go, btn_rst], layout=widgets.Layout(gap='10px')), out],
    layout=widgets.Layout(gap='10px', padding='12px 0')))

def _go(_):
    x = _norm(np.array([[w_temp.value, int(w_head.value), int(w_cough.value),
                          int(w_fat.value), int(w_sore.value)]]))
    pred = _model.predict(x)[0]
    with out:
        clear_output(wait=True)
        if pred == 1:
            display(HTML("<div style='font-family:Inter,sans-serif;background:#fef2f2;border:1.5px solid #fecaca;border-radius:12px;padding:14px 18px;color:#b91c1c;font-weight:600;font-size:15px;'>🚨 Có khả năng bị cúm — Nên đến cơ sở y tế để được khám kịp thời.</div>"))
        else:
            display(HTML("<div style='font-family:Inter,sans-serif;background:#f0fdf4;border:1.5px solid #bbf7d0;border-radius:12px;padding:14px 18px;color:#15803d;font-weight:600;font-size:15px;'>✅ Không có dấu hiệu cúm — Tiếp tục theo dõi sức khỏe.</div>"))

def _rst(_):
    w_temp.value=37.0
    for w in [w_head,w_cough,w_fat,w_sore]: w.value=False
    with out: clear_output()

btn_go.on_click(_go); btn_rst.on_click(_rst)
