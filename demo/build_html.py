"""Build the self-contained interactive Three.js demo page."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "demo" / "interactive" / "episode_data.json"
THREE = ROOT / "demo" / "interactive" / "vendor" / "three.min.js"
OUT = ROOT / "demo" / "interactive" / "index.html"


def main():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    three = THREE.read_text(encoding="utf-8")
    html = TEMPLATE.replace("__THREE_JS__", three).replace("__EPISODE_JSON__", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size/1024/1024:.2f} MB)")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>HAC-PPO 3D episode demo</title>
<style>
  :root{
    --ink:#263238; --muted:#607d8b; --line:#e1e7eb; --bg:#f7f9fb;
    --hac:#1f7a8c; --ppo:#d97706; --danger:#c0392b;
  }
  *{box-sizing:border-box}
  html,body{margin:0;height:100%;overflow:hidden;background:var(--bg);color:var(--ink);
    font-family:"Segoe UI","Microsoft YaHei",system-ui,-apple-system,sans-serif}
  #view{position:fixed;inset:0}
  canvas{display:block}
  .card{position:fixed;background:rgba(255,255,255,.92);border:1px solid var(--line);
    border-radius:10px;box-shadow:0 2px 10px rgba(38,50,56,.06);backdrop-filter:blur(4px)}
  #title{left:18px;top:16px;padding:12px 15px;max-width:380px}
  #title h1{margin:0;font-size:15px;font-weight:600;letter-spacing:.2px}
  #title p{margin:5px 0 0;font-size:11.5px;color:var(--muted);line-height:1.55}
  #legend{left:18px;top:118px;padding:10px 14px;font-size:12px;line-height:1.9}
  .sw{display:inline-block;width:18px;height:2px;vertical-align:middle;margin-right:7px}
  .fine{font-size:9.5px;color:#78909c;line-height:1.45;margin-top:4px;max-width:195px}
  #caption{position:fixed;left:50%;bottom:26px;transform:translateX(-50%);
    background:rgba(255,255,255,.94);border:1px solid var(--line);border-radius:8px;
    padding:7px 14px;font-size:12px;color:#37474f;display:none}
  body.capture #caption.show{display:block}
  body.capture #bar,body.capture #layers,body.capture #note{display:none}
  #panel{right:18px;top:16px;width:268px;padding:13px 15px}
  #panel .who{font-size:13px;font-weight:600;color:var(--hac)}
  #panel .sub{font-size:10.5px;color:var(--muted);margin:2px 0 9px}
  .row{display:flex;justify-content:space-between;font-size:11.5px;padding:3px 0;
    border-bottom:1px solid #f0f3f5}
  .row:last-child{border-bottom:0}
  .row span:first-child{color:var(--muted)}
  .row b{font-weight:600}
  .badge{display:inline-block;padding:1px 7px;border-radius:999px;font-size:10.5px}
  .ok{background:#e8f5e9;color:#2e7d32}
  .no{background:#fdecea;color:#c0392b}
  #bar{left:18px;right:18px;bottom:16px;padding:10px 14px;display:flex;
    align-items:center;gap:12px;flex-wrap:wrap;font-size:12px}
  #bar button{border:1px solid var(--line);background:#fff;color:var(--ink);
    border-radius:7px;padding:5px 12px;font-size:12px;cursor:pointer}
  #bar button:hover{background:#f3f7f9}
  #timeline{flex:1;min-width:180px;accent-color:var(--hac)}
  #bar label{display:flex;align-items:center;gap:5px;cursor:pointer;white-space:nowrap}
  #bar select{border:1px solid var(--line);border-radius:6px;padding:3px 5px;background:#fff}
  .timelab{font-variant-numeric:tabular-nums;color:var(--muted);min-width:88px;text-align:right}
  #layers{position:fixed;left:18px;bottom:78px;padding:8px 13px;font-size:11.5px;
    display:flex;gap:13px;flex-wrap:wrap}
  #layers label{display:flex;align-items:center;gap:5px;cursor:pointer;color:#455a64}
  input[type=checkbox]{accent-color:var(--hac)}
  #note{position:fixed;right:18px;bottom:78px;padding:6px 10px;font-size:10px;color:var(--muted)}
  @media (max-width:900px){#panel{width:220px}#title{max-width:280px}}
</style>
</head>
<body>
<div id="view"></div>

<div id="title" class="card">
  <h1>HAC-PPO 3D 局部修正 · 真实回合</h1>
  <p>seed 101 / episode 2 · 高 LWC 云团 + 风切变<br>
  两方法使用同一场景、同一初始条件；轨迹为闭环策略实际输出，非手工绘制。</p>
</div>

<div id="legend" class="card">
  <div><span class="sw" style="background:var(--hac)"></span>HAC-PPO v3</div>
  <div><span class="sw" style="background:var(--ppo)"></span>PPO</div>
  <div><span class="sw" style="background:#9aa5b1"></span>标称路径（无修正）</div>
  <div><span class="sw" style="background:var(--danger)"></span>h &gt; 0.5 侵入段</div>
  <div><span class="sw" style="background:#2f9fc4"></span>过冷水/结冰潜势</div>
  <div class="fine">结冰分量已包含在 h 中、参与训练；本图层只是该分量的诊断渲染，不是额外观测或代价项。</div>
</div>

<div id="panel" class="card">
  <div class="who" id="p-who">HAC-PPO v3</div>
  <div class="sub" id="p-sub">safety layer + forecast</div>
  <div class="row"><span>任务成功</span><b id="p-succ">--</b></div>
  <div class="row"><span>侵入率</span><b id="p-intr">--</b></div>
  <div class="row"><span>最小净距</span><b id="p-clear">--</b></div>
  <div class="row"><span>CVaR₀.₉ 危险</span><b id="p-cvar">--</b></div>
  <div class="row"><span>能耗</span><b id="p-energy">--</b></div>
  <div class="row"><span>安全层介入</span><b id="p-shield">--</b></div>
  <div class="row"><span>当前时刻</span><b id="p-time">--</b></div>
  <div class="row"><span>当前状态</span><b id="p-state">--</b></div>
</div>

<div id="layers" class="card">
  <label><input type="checkbox" id="l-clouds" checked>云团</label>
  <label><input type="checkbox" id="l-icing" checked>过冷水区</label>
  <label><input type="checkbox" id="l-wind" checked>风场</label>
  <label><input type="checkbox" id="l-sensor" checked>传感器</label>
  <label><input type="checkbox" id="l-nominal" checked>标称路径</label>
  <label><input type="checkbox" id="l-terrain" checked>地形</label>
</div>

<div id="note" class="card">拖动旋转 · 滚轮缩放 · 右键平移</div>
<div id="caption"></div>

<div id="bar" class="card">
  <button id="play">暂停</button>
  <input type="range" id="timeline" min="0" max="1000" value="0">
  <span class="timelab" id="tlabel">0 / 0 s</span>
  <label>速度
    <select id="speed">
      <option value="0.5">0.5×</option>
      <option value="1" selected>1×</option>
      <option value="2">2×</option>
      <option value="4">4×</option>
    </select>
  </label>
  <label><input type="radio" name="method" value="hac_ppo" checked>HAC-PPO</label>
  <label><input type="radio" name="method" value="ppo">PPO</label>
</div>

<script>__THREE_JS__</script>
<script>
const DATA = __EPISODE_JSON__;
const M = DATA.methods;
const V = p => new THREE.Vector3(p[0], p[2], p[1]);
const COL = {hac:0x1f7a8c, ppo:0xd97706, danger:0xc0392b};

const view = document.getElementById('view');
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xf7f9fb);
scene.fog = new THREE.Fog(0xf7f9fb, 55, 120);

const camera = new THREE.PerspectiveCamera(42, innerWidth/innerHeight, 0.1, 300);
const renderer = new THREE.WebGLRenderer({antialias:true, preserveDrawingBuffer:true});
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.outputEncoding = THREE.sRGBEncoding;
view.appendChild(renderer.domElement);

scene.add(new THREE.HemisphereLight(0xffffff, 0x9fb0bd, 0.78));
const sun = new THREE.DirectionalLight(0xffffff, 0.55);
sun.position.set(10, 24, -12);
scene.add(sun);
const fill = new THREE.DirectionalLight(0xffffff, 0.22);
fill.position.set(-12, 10, 14);
scene.add(fill);

const G = {terrain:new THREE.Group(), clouds:new THREE.Group(), icing:new THREE.Group(),
           wind:new THREE.Group(), sensor:new THREE.Group(), nominal:new THREE.Group(),
           paths:new THREE.Group()};
Object.values(G).forEach(g => scene.add(g));

/* ---------------- terrain ---------------- */
(function terrain(){
  const t = DATA.scene.terrain, nx = t.nx, ny = t.ny;
  const pos = [], idx = [];
  for (let j=0;j<ny;j++) for (let i=0;i<nx;i++){
    pos.push(t.x[i], t.h[j*nx+i], t.y[j]);
  }
  for (let j=0;j<ny-1;j++) for (let i=0;i<nx-1;i++){
    const a=j*nx+i, b=a+1, c=a+nx, d=c+1;
    idx.push(a,c,b, b,c,d);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos,3));
  geo.setIndex(idx); geo.computeVertexNormals();
  const mat = new THREE.MeshLambertMaterial({color:0xdde8e5, side:THREE.DoubleSide});
  const mesh = new THREE.Mesh(geo, mat);
  G.terrain.add(mesh);
  const wire = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({color:0xd7e2e5,
    wireframe:true, transparent:true, opacity:0.10}));
  wire.position.y = 0.005;
  G.terrain.add(wire);
})();

/* ---------------- clouds: soft layered volumes ---------------- */
function noisySphere(seed, amp){
  const g = new THREE.SphereGeometry(1, 40, 28);
  const p = g.attributes.position;
  for (let i=0;i<p.count;i++){
    const x=p.getX(i), y=p.getY(i), z=p.getZ(i);
    const n = amp*(Math.sin(4.1*x+seed) + 0.7*Math.sin(5.3*y+2*seed)
              + 0.5*Math.sin(6.7*z+3*seed))/2.2;
    const r = 1 + n;
    p.setXYZ(i, x*r, y*r, z*r);
  }
  g.computeVertexNormals();
  return g;
}
(function clouds(){
  const shells = [
    {geo:noisySphere(0.7, 0.12), scale:1.00, color:0xf3f8fb, op:0.045, off:[0,0,0]},
    {geo:noisySphere(2.3, 0.10), scale:0.80, color:0xe9f2f8, op:0.065, off:[0.05,-0.04,0.03]},
    {geo:noisySphere(4.1, 0.08), scale:0.60, color:0xddebf4, op:0.085, off:[-0.04,0.05,-0.03]}
  ];
  DATA.scene.clouds.forEach(c=>{
    shells.forEach(sh=>{
      const mat = new THREE.MeshPhongMaterial({color:sh.color, transparent:true,
        opacity:sh.op, depthWrite:false, side:THREE.DoubleSide, shininess:2,
        specular:0x000000});
      const m = new THREE.Mesh(sh.geo, mat);
      m.position.copy(V(c.c));
      m.position.x += sh.off[0]; m.position.z += sh.off[2]; m.position.y += sh.off[1];
      m.scale.set(c.r[0]*sh.scale, c.r[2]*sh.scale, c.r[1]*sh.scale);
      G.clouds.add(m);
    });
  });
})();

/* ---------------- supercooled / icing isosurface ---------------- */
function labelSprite(text, color){
  const c = document.createElement('canvas');
  c.width = 480; c.height = 96;
  const ctx = c.getContext('2d');
  ctx.fillStyle = 'rgba(255,255,255,0.94)';
  ctx.strokeStyle = '#cfe3ea'; ctx.lineWidth = 2;
  const x=2, y=2, w=476, h=92, r=16;
  ctx.beginPath();
  ctx.moveTo(x+r,y); ctx.arcTo(x+w,y,x+w,y+h,r); ctx.arcTo(x+w,y+h,x,y+h,r);
  ctx.arcTo(x,y+h,x,y,r); ctx.arcTo(x,y,x+w,y,r); ctx.closePath();
  ctx.fill(); ctx.stroke();
  ctx.font = '34px "Microsoft YaHei","Segoe UI",sans-serif';
  ctx.fillStyle = color; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.fillText(text, 240, 50);
  const tex = new THREE.CanvasTexture(c);
  tex.minFilter = THREE.LinearFilter;
  const spr = new THREE.Sprite(new THREE.SpriteMaterial({map:tex, transparent:true,
    depthWrite:false, depthTest:false}));
  spr.scale.set(3.8, 0.76, 1);
  return spr;
}
(function supercooled(){
  const s = DATA.scene.supercooled;
  if (!s || !s.vertices || !s.faces.length) return;
  const v = s.vertices, pos = new Float32Array(v.length);
  for (let i=0;i<v.length/3;i++){
    pos[3*i] = v[3*i];        // x
    pos[3*i+1] = v[3*i+2];    // z (up)
    pos[3*i+2] = v[3*i+1];    // y
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos,3));
  geo.setIndex(s.faces);
  geo.computeVertexNormals();
  const mat = new THREE.MeshPhongMaterial({color:0x2f9fc4, transparent:true, opacity:0.46,
    depthWrite:false, side:THREE.DoubleSide, shininess:50, specular:0xdff4ff,
    emissive:0x0f4f68, emissiveIntensity:0.18});
  G.icing.add(new THREE.Mesh(geo, mat));
  // Label the diagnostic volume near its centroid.
  let cx=0, cy=0, cz=0, n=0;
  for (let i=0;i<v.length;i+=3){ cx+=v[i]; cy+=v[i+1]; cz+=v[i+2]; n++; }
  cx/=n; cy/=n; cz/=n;
  const lab = labelSprite('过冷水区（诊断）', '#1b7f9e');
  lab.position.set(cx + 1.4, cz + 1.0, cy);
  G.icing.add(lab);
})();

/* ---------------- wind ---------------- */
(function wind(){
  DATA.scene.wind.forEach(layer=>{
    if (layer.z < 1.5) return;
    const p = layer.p, w = layer.w;
    for (let j=0;j<8;j+=2){
      for (let i=0;i<12;i+=3){
        const k = j*12+i;
        const x=p[3*k], y=p[3*k+1], z=p[3*k+2];
        const u=w[3*k], v=w[3*k+1], ww=w[3*k+2];
        const sp = Math.hypot(u,v,ww);
        const dir = new THREE.Vector3(u, ww, v).normalize();
        const len = Math.min(1.35, 0.55 + 0.045*sp);
        const arrow = new THREE.ArrowHelper(dir, V([x,y,z]), len, 0x4d7a94,
          len*0.30, len*0.17);
        arrow.line.material.transparent = true;
        arrow.line.material.opacity = 0.82;
        arrow.cone.material.transparent = true;
        arrow.cone.material.opacity = 0.82;
        G.wind.add(arrow);
      }
    }
  });
  // Thin shear-layer plane at z = 1.9 km.
  const plane = new THREE.Mesh(
    new THREE.PlaneGeometry(18, 16),
    new THREE.MeshBasicMaterial({color:0x78909c, transparent:true, opacity:0.06,
      side:THREE.DoubleSide, depthWrite:false})
  );
  plane.rotation.x = -Math.PI/2;
  plane.position.set(9, 1.9, 0);
  G.wind.add(plane);
})();

/* ---------------- paths ---------------- */
const paths = {};
function tube(points, color, radius=0.032){
  const curve = new THREE.CatmullRomCurve3(points.map(V));
  const geo = new THREE.TubeGeometry(curve, Math.min(1400, points.length*2), radius, 6, false);
  const mat = new THREE.MeshStandardMaterial({color, transparent:true, opacity:0.78,
    roughness:0.9, metalness:0});
  return new THREE.Mesh(geo, mat);
}
['hac_ppo','ppo'].forEach(m=>{
  const p = M[m].p;
  G.paths.add(tube(p, m==='hac_ppo'?COL.hac:COL.ppo));
  paths[m] = p;
  // Overlay contiguous h>0.5 segments as a thicker red volume.
  const h = M[m].hazard;
  let run = [];
  const flush = ()=>{
    if (run.length >= 2) G.paths.add(tube(run.map(i=>p[i]), COL.danger, 0.042));
    else if (run.length === 1){
      const s = new THREE.Mesh(new THREE.SphereGeometry(0.055,10,8),
        new THREE.MeshBasicMaterial({color:COL.danger}));
      s.position.copy(V(p[run[0]])); G.paths.add(s);
    }
    run = [];
  };
  for (let i=0;i<h.length;i++){ if (h[i] > 0.5) run.push(i); else flush(); }
  flush();
});

const nominal = new THREE.Line(
  new THREE.BufferGeometry().setFromPoints(DATA.nominal_path.map(V)),
  new THREE.LineDashedMaterial({color:0x9aa5b1, dashSize:0.35, gapSize:0.22, transparent:true, opacity:0.95})
);
nominal.computeLineDistances();
G.nominal.add(nominal);

/* start / goal */
const start = new THREE.Mesh(new THREE.SphereGeometry(0.1,12,10),
  new THREE.MeshStandardMaterial({color:0x37474f}));
start.position.copy(V(DATA.scene.start)); scene.add(start);
const goal = new THREE.Mesh(new THREE.TorusGeometry(0.34,0.045,10,32),
  new THREE.MeshStandardMaterial({color:0x2e7d32}));
goal.position.copy(V(DATA.scene.goal)); goal.rotation.x = Math.PI/2; scene.add(goal);
const gs = new THREE.Mesh(new THREE.SphereGeometry(0.09,10,8),
  new THREE.MeshStandardMaterial({color:0x2e7d32}));
gs.position.copy(V(DATA.scene.goal)); scene.add(gs);

/* ---------------- UAV / trail / sensor ---------------- */
const uav = {}, trail = {};
['hac_ppo','ppo'].forEach(m=>{
  const col = m==='hac_ppo'?COL.hac:COL.ppo;
  const s = new THREE.Mesh(new THREE.SphereGeometry(0.14,18,14),
    new THREE.MeshStandardMaterial({color:col, emissive:col, emissiveIntensity:0.25}));
  scene.add(s); uav[m]=s;
  const g = new THREE.BufferGeometry().setFromPoints(M[m].p.map(V));
  const l = new THREE.Line(g, new THREE.LineBasicMaterial({color:col, transparent:true, opacity:0.95}));
  l.geometry.setDrawRange(0,1); scene.add(l); trail[m]=l;
});

const sensorGeo = new THREE.BufferGeometry();
const sensorMat = new THREE.PointsMaterial({size:0.11, vertexColors:true,
  transparent:true, opacity:0.95, depthWrite:false, sizeAttenuation:true});
const sensor = new THREE.Points(sensorGeo, sensorMat);
G.sensor.add(sensor);

const cone = new THREE.Mesh(new THREE.ConeGeometry(1.05,2.35,26,1,true),
  new THREE.MeshBasicMaterial({color:0x78909c, transparent:true, opacity:0.055,
    side:THREE.DoubleSide, depthWrite:false, wireframe:true}));
scene.add(cone);

/* ---------------- data helpers ---------------- */
function nearestIndex(arr, x){
  let lo=0, hi=arr.length-1;
  if (x <= arr[0]) return 0;
  if (x >= arr[hi]) return hi;
  while (lo < hi){
    const mid=(lo+hi+1)>>1;
    if (arr[mid] <= x) lo=mid; else hi=mid-1;
  }
  return lo;
}
function sensorFrame(m, t){
  const frames = M[m].sensor;
  let best = 0;
  for (let i=0;i<frames.length;i++){ if (frames[i].t <= t) best=i; else break; }
  return frames[best];
}
function hazardColor(h){
  const a = new THREE.Color(0xfff3c4), b = new THREE.Color(0xd7301f);
  return a.lerp(b, Math.min(Math.max(h,0),1));
}
function setSensor(m, t){
  const f = sensorFrame(m, t);
  const p = f.p, h = f.h, n = h.length;
  const pos = new Float32Array(n*3), col = new Float32Array(n*3);
  for (let k=0;k<n;k++){
    pos[3*k]=p[3*k]; pos[3*k+1]=p[3*k+2]; pos[3*k+2]=p[3*k+1];
    const c = hazardColor(h[k]);
    col[3*k]=c.r; col[3*k+1]=c.g; col[3*k+2]=c.b;
  }
  sensorGeo.setAttribute('position', new THREE.BufferAttribute(pos,3));
  sensorGeo.setAttribute('color', new THREE.BufferAttribute(col,3));
  sensorGeo.attributes.position.needsUpdate = true;
  sensorGeo.attributes.color.needsUpdate = true;
}

/* ---------------- state & UI ---------------- */
const maxT = Math.max(M.hac_ppo.t[M.hac_ppo.t.length-1], M.ppo.t[M.ppo.t.length-1]);
let t = 0, playing = true, speed = 1, active = 'hac_ppo';
const qp = new URLSearchParams(location.search);
if (qp.get('method') === 'ppo' || qp.get('method') === 'hac_ppo') active = qp.get('method');
if (qp.has('t')) t = Math.min(maxT, Math.max(0, Number(qp.get('t')) || 0));
if (qp.get('paused') === '1') playing = false;
if (qp.get('capture') === '1') document.body.classList.add('capture');
document.querySelectorAll('input[name=method]').forEach(el=>{ el.checked = (el.value===active); });
let last = performance.now();

const $ = id => document.getElementById(id);
function fmt(v, d=2){ return Number.isFinite(v) ? v.toFixed(d) : '--'; }

function updatePanel(){
  const mm = M[active].metrics;
  $('p-who').textContent = M[active].label;
  $('p-who').style.color = active==='hac_ppo' ? 'var(--hac)' : 'var(--ppo)';
  $('p-sub').textContent = active==='hac_ppo'
    ? 'residual + safety projection + forecast' : 'ordinary PPO, same platform envelope';
  $('p-succ').innerHTML = mm.success >= 0.5
    ? '<span class="badge ok">成功</span>' : '<span class="badge no">失败</span>';
  $('p-intr').textContent = (100*mm.intrusion_rate).toFixed(1) + '%';
  $('p-clear').textContent = fmt(mm.min_clearance_km) + ' km';
  $('p-cvar').textContent = fmt(mm.cvar_hazard);
  $('p-energy').textContent = fmt(mm.energy_wh,1) + ' Wh';
  $('p-shield').textContent = active==='hac_ppo' ? (mm.shield_interventions + ' steps') : '—';
  $('p-time').textContent = t.toFixed(0) + ' s';
  const win = M[active].correction_window;
  const intr = M[active].salient;
  let state = 'cruise';
  if (active==='hac_ppo' && t>=win[0] && t<=win[1]) state='safety layer active';
  else if (intr.first_intrusion_t!==null && t>=intr.first_intrusion_t && t<=(intr.last_intrusion_t??0)) state='hazard intrusion';
  $('p-state').textContent = state;
  $('p-state').style.color = state==='hazard intrusion' ? 'var(--danger)'
    : (state==='safety layer active' ? 'var(--danger)' : 'var(--ink)');
}

function updateAt(){
  for (const m of ['hac_ppo','ppo']){
    const i = nearestIndex(M[m].t, Math.min(t, M[m].t[M[m].t.length-1]));
    const p = paths[m][i];
    uav[m].position.copy(V(p));
    trail[m].geometry.setDrawRange(0, i+1);
    uav[m].visible = (m===active);
    trail[m].material.opacity = (m===active) ? 1.0 : 0.25;
  }
  const p = M[active].p[nearestIndex(M[active].t, Math.min(t, maxT))];
  const psi = M[active].psi[nearestIndex(M[active].t, Math.min(t, maxT))];
  const gam = M[active].gamma[nearestIndex(M[active].t, Math.min(t, maxT))];
  const fwd = new THREE.Vector3(Math.cos(gam)*Math.cos(psi), Math.sin(gam), Math.cos(gam)*Math.sin(psi));
  cone.position.copy(V(p)).addScaledVector(fwd, 1.15);
  cone.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0), fwd.normalize());
  cone.visible = $('l-sensor').checked;
  setSensor(active, Math.min(t, maxT));
  $('timeline').value = Math.round(1000*t/maxT);
  $('tlabel').textContent = t.toFixed(0) + ' / ' + maxT.toFixed(0) + ' s';
  updatePanel();
}

/* ---------------- controls ---------------- */
const target = new THREE.Vector3(9, 2.3, 0);
let radius = 19, theta = -0.68, phi = 1.02;
function updateCamera(){
  camera.position.set(
    target.x + radius*Math.sin(phi)*Math.sin(theta),
    target.y + radius*Math.cos(phi),
    target.z + radius*Math.sin(phi)*Math.cos(theta)
  );
  camera.lookAt(target);
}
updateCamera();

let drag = null;
renderer.domElement.addEventListener('contextmenu', e=>e.preventDefault());
renderer.domElement.addEventListener('pointerdown', e=>{
  drag = {x:e.clientX, y:e.clientY, pan:(e.button===2 || e.shiftKey), theta, phi,
          target: target.clone()};
  renderer.domElement.setPointerCapture(e.pointerId);
});
renderer.domElement.addEventListener('pointermove', e=>{
  if (!drag) return;
  const dx=e.clientX-drag.x, dy=e.clientY-drag.y;
  if (drag.pan){
    const right = new THREE.Vector3().setFromMatrixColumn(camera.matrix,0);
    const up = new THREE.Vector3().setFromMatrixColumn(camera.matrix,1);
    target.copy(drag.target)
      .addScaledVector(right, -dx*radius*0.0013)
      .addScaledVector(up, dy*radius*0.0013);
  } else {
    theta = drag.theta - dx*0.005;
    phi = Math.min(1.45, Math.max(0.15, drag.phi - dy*0.005));
  }
  updateCamera();
});
addEventListener('pointerup', ()=>drag=null);
renderer.domElement.addEventListener('wheel', e=>{
  e.preventDefault();
  radius = Math.min(60, Math.max(7, radius*Math.exp(e.deltaY*0.0012)));
  updateCamera();
},{passive:false});

$('play').onclick = ()=>{
  playing = !playing;
  $('play').textContent = playing ? '暂停' : '播放';
};
$('timeline').oninput = e=>{
  t = maxT * Number(e.target.value)/1000;
  playing = false; $('play').textContent = '播放'; updateAt();
};
$('speed').onchange = e=>speed = Number(e.target.value);
document.querySelectorAll('input[name=method]').forEach(el=>{
  el.onchange = e=>{ active = e.target.value; updateAt(); };
});
function bindLayer(id, group){
  $(id).onchange = e=>group.visible = e.target.checked;
}
bindLayer('l-clouds', G.clouds); bindLayer('l-icing', G.icing); bindLayer('l-wind', G.wind);
bindLayer('l-terrain', G.terrain); bindLayer('l-nominal', G.nominal);
$('l-sensor').onchange = e=>{
  G.sensor.visible = e.target.checked;
  sensor.visible = e.target.checked;
  cone.visible = e.target.checked;
};

addEventListener('resize', ()=>{
  camera.aspect = innerWidth/innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});

G.nominal.visible = true;
setSensor(active, 0);
updateAt();
$('play').textContent = playing ? '暂停' : '播放';

/* Deterministic API used by the headless frame renderer. */
window.__demoSet = function(tt){
  t = Math.min(maxT, Math.max(0, tt));
  playing = false;
  updateAt();
  renderer.render(scene, camera);
  return true;
};
window.__demoSetMethod = function(m){
  if (m === 'hac_ppo' || m === 'ppo'){
    active = m;
    document.querySelectorAll('input[name=method]').forEach(el=>{ el.checked = (el.value===m); });
    updateAt(); renderer.render(scene, camera);
  }
  return active;
};
window.__demoCaption = function(text){
  const c = document.getElementById('caption');
  c.textContent = text || '';
  c.classList.toggle('show', !!text);
  return true;
};
window.__demoCamera = function(th, ph, ra){
  if (Number.isFinite(th)) theta = th;
  if (Number.isFinite(ph)) phi = ph;
  if (Number.isFinite(ra)) radius = ra;
  updateCamera(); renderer.render(scene, camera);
  return true;
};
window.__demoReady = true;

function animate(now){
  requestAnimationFrame(animate);
  const dt = Math.min((now-last)/1000, 0.1); last = now;
  if (playing){
    t += dt * (maxT/18) * speed;
    if (t > maxT) t = 0;
    updateAt();
  }
  renderer.render(scene, camera);
}
requestAnimationFrame(animate);
</script>
</body>
</html>
"""
