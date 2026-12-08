/* Volumetric upgrade (v2) layered on top of the v1 scene.
   The v1 file is left untouched; this script swaps the ellipsoid clouds for a
   raymarched LWC/icing volume and adds contours, streamlines and map furniture. */
window.__demoReady = false;
const VOL = __VOLUMES__;

/* ---------- remove v1 cloud / icing meshes ---------- */
function clearGroup(g){ while (g.children.length) g.remove(g.children[0]); }
clearGroup(G.clouds); clearGroup(G.icing); clearGroup(G.wind);

/* ---------- 3-D textures ---------- */
function tex3d(b64, w, h, d){
  const bin = atob(b64);
  const arr = new Uint8Array(bin.length);
  for (let i=0;i<bin.length;i++) arr[i] = bin.charCodeAt(i);
  const t = new THREE.DataTexture3D(arr, w, h, d);
  t.format = THREE.RedFormat;
  t.type = THREE.UnsignedByteType;
  t.minFilter = t.magFilter = THREE.LinearFilter;
  t.wrapS = t.wrapT = t.wrapR = THREE.ClampToEdgeWrapping;
  t.unpackAlignment = 1;
  t.needsUpdate = true;
  return t;
}

const CENTER = new THREE.Vector3(9, 2.55, 0);
const HALF = new THREE.Vector3(9, 2.35, 8);
const RES = new THREE.Vector3(VOL.nx, VOL.ny, VOL.nz);

const uniforms = {
  uCloud:   {value: tex3d(VOL.cloud, VOL.nx, VOL.ny, VOL.nz)},
  uIce:     {value: tex3d(VOL.icing, VOL.nx, VOL.ny, VOL.nz)},
  uHalf:    {value: HALF},
  uCenter:  {value: CENTER},
  uRes:     {value: RES},
  uSteps:   {value: 64},
  uOctaves: {value: 3},
  uSigma:   {value: 66.0},
  uShowIce: {value: 1.0}
};

const volumeMat = new THREE.ShaderMaterial({
  glslVersion: THREE.GLSL3,
  uniforms,
  transparent: true,
  depthWrite: false,
  depthTest: false,
  side: THREE.BackSide,
  vertexShader: /* glsl */`
    out vec3 vPos;
    void main(){
      vPos = position;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */`
    precision highp float;
    precision highp sampler3D;
    in vec3 vPos;
    out vec4 fragColor;

    uniform sampler3D uCloud;
    uniform sampler3D uIce;
    uniform vec3 uHalf;
    uniform vec3 uCenter;
    uniform vec3 uRes;
    uniform int uSteps;
    uniform int uOctaves;
    uniform float uSigma;
    uniform float uShowIce;

    float hash13(vec3 p){
      p = fract(p * 0.1031);
      p += dot(p, p.yzx + 33.33);
      return fract((p.x + p.y) * p.z);
    }
    float vnoise(vec3 x){
      vec3 i = floor(x), f = fract(x);
      f = f*f*(3.0-2.0*f);
      float n000 = hash13(i);
      float n100 = hash13(i + vec3(1,0,0));
      float n010 = hash13(i + vec3(0,1,0));
      float n110 = hash13(i + vec3(1,1,0));
      float n001 = hash13(i + vec3(0,0,1));
      float n101 = hash13(i + vec3(1,0,1));
      float n011 = hash13(i + vec3(0,1,1));
      float n111 = hash13(i + vec3(1,1,1));
      return mix(mix(mix(n000,n100,f.x), mix(n010,n110,f.x), f.y),
                 mix(mix(n001,n101,f.x), mix(n011,n111,f.x), f.y), f.z);
    }
    float fbm(vec3 p){
      float s = 0.0, a = 0.55;
      for (int i=0;i<3;i++){
        if (i >= uOctaves) break;
        s += a * vnoise(p);
        p = p * 2.03 + vec3(1.7, 2.3, 3.1);
        a *= 0.5;
      }
      return s;
    }

    void main(){
      vec3 ro = cameraPosition - uCenter;
      vec3 rd = normalize(vPos - ro);
      vec3 inv = 1.0 / rd;
      vec3 t0 = (-uHalf - ro) * inv;
      vec3 t1 = ( uHalf - ro) * inv;
      vec3 tmin = min(t0, t1), tmax = max(t0, t1);
      float tn = max(max(tmin.x, tmin.y), tmin.z);
      float tf = min(min(tmax.x, tmax.y), tmax.z);
      tn = max(tn, 0.0);
      if (tf <= tn) discard;

      float stepLen = (tf - tn) / float(uSteps);
      float jitter = hash13(vec3(gl_FragCoord.xy, 7.0));
      vec3 acc = vec3(0.0);
      float T = 1.0;
      vec3 lightDir = normalize(vec3(-0.55, 0.80, 0.22));
      float cosT = dot(rd, lightDir);
      float g = 0.55;
      float hg = (1.0 - g*g) / (12.566 * pow(max(1.0 + g*g - 2.0*g*cosT, 0.001), 1.5));
      vec3 ambient = vec3(0.40, 0.47, 0.60);
      float prevIce = -1.0;

      for (int i=0;i<128;i++){
        if (i >= uSteps) break;
        float tt = tn + (float(i) + jitter) * stepLen;
        vec3 p = ro + rd * tt;
        vec3 uvw = (p + uHalf) / (2.0 * uHalf);
        if (any(lessThan(uvw, vec3(0.0))) || any(greaterThan(uvw, vec3(1.0)))) continue;

        vec3 wp = uvw * vec3(9.0, 7.0, 6.0);
        vec3 warp = vec3(vnoise(wp), vnoise(wp + 17.0), vnoise(wp + 31.0)) - 0.5;
        vec3 suvw = uvw + warp * 0.030;
        float lwc = texture(uCloud, suvw).r;
        float ice = texture(uIce, suvw).r * uShowIce;
        bool iceEdge = (prevIce - 0.45) * (ice - 0.45) < 0.0;
        prevIce = ice;
        float n = fbm(uvw * vec3(30.0, 26.0, 20.0));
        float n2 = vnoise(uvw * vec3(45.0, 38.0, 30.0));
        float base = smoothstep(0.10, 0.18, lwc);
        float den = base * (0.15 + 1.80 * n) * (0.85 + 0.30 * n2);
        float iceLow = smoothstep(0.15, 0.30, ice);
        float iceHigh = smoothstep(0.45, 0.62, ice);
        den = max(den, iceLow * 0.55 + iceHigh * 1.55);
        den *= smoothstep(0.55, 1.05, p.y + uCenter.y);
        den = clamp(den, 0.0, 1.6);
        if (den < 0.004) continue;

        vec3 e = 1.6 / uRes;
        float dx = texture(uCloud, suvw + vec3(e.x,0,0)).r - lwc;
        float dy = texture(uCloud, suvw + vec3(0,e.y,0)).r - lwc;
        float dz = texture(uCloud, suvw + vec3(0,0,e.z)).r - lwc;
        vec3 nrm = normalize(vec3(-dx, -dy, -dz) + vec3(0.0, 0.0, 0.002));
        vec3 bump = vec3(vnoise(uvw * 45.0), vnoise(uvw * 45.0 + 13.0),
                         vnoise(uvw * 45.0 + 29.0)) - 0.5;
        nrm = normalize(nrm + bump * 0.22);
        float ndl = clamp(dot(nrm, lightDir) * 0.5 + 0.5, 0.0, 1.0);
        float sun = pow(ndl, 1.50) * (0.75 + 1.70 * hg);
        if (uSteps > 32){
          float shadow = 0.0;
          for (int s=1;s<=3;s++){
            shadow += texture(uCloud, suvw + lightDir * (float(s) * 0.055)).r;
          }
          sun *= (0.25 + 0.75 * exp(-shadow * 1.4));
        }
        vec3 cloudCol = ambient + vec3(1.0, 0.985, 0.95) * sun * 1.15;
        cloudCol = clamp(cloudCol, 0.0, 1.35);

        float iceCore = smoothstep(0.45, 0.62, ice);
        vec3 nrmIce = nrm;
        if (iceCore > 0.001){
          float ix = texture(uIce, suvw + vec3(e.x,0,0)).r - ice;
          float iy = texture(uIce, suvw + vec3(0,e.y,0)).r - ice;
          float iz = texture(uIce, suvw + vec3(0,0,e.z)).r - ice;
          nrmIce = normalize(vec3(-ix, -iy, -iz) + vec3(0.0, 0.0, 0.002));
        }
        float rim = pow(1.0 - abs(dot(nrmIce, -rd)), 1.6);
        vec3 iceLowCol = vec3(0.32, 0.68, 0.88);
        vec3 iceHighCol = mix(vec3(0.30, 0.86, 0.98), vec3(0.88, 1.0, 1.0), rim);
        iceHighCol *= (0.85 + 0.45 * ndl);
        iceHighCol += vec3(0.30, 0.90, 1.0) * rim * 1.50;
        vec3 col = mix(cloudCol, iceLowCol, iceLow * 0.70);
        col = mix(col, iceHighCol, iceHigh);
        if (iceEdge) col = mix(col, vec3(0.10, 0.78, 1.0), 1.0);

        float iceA = max(iceLow * 0.34, iceHigh * 0.95);
        float a = max(1.0 - exp(-den * uSigma * stepLen), iceA);
        acc += T * a * col;
        T *= (1.0 - a);
        if (T < 0.012) break;
      }

      float alpha = 1.0 - T;
      if (alpha < 0.002) discard;
      float dist = length(cameraPosition - (uCenter + vPos));
      alpha *= exp(-pow(max(dist - 60.0, 0.0) * 0.015, 2.0));
      fragColor = vec4(clamp(acc / max(alpha, 0.001), 0.0, 1.0), alpha);
    }
  `
});
const volume = new THREE.Mesh(new THREE.BoxGeometry(HALF.x*2, HALF.y*2, HALF.z*2), volumeMat);
volume.position.copy(CENTER);
volume.renderOrder = 5;
volume.frustumCulled = false;
G.clouds.add(volume);
G.paths.traverse(o=>{ o.renderOrder = 30; });
G.sensor.traverse(o=>{ o.renderOrder = 31; });
G.nominal.traverse(o=>{ o.renderOrder = 32; });

/* crisp diagnostic icing isosurface (Fresnel shell) */
let iceBox = null;
(function iceShell(){
  if (!VOL.ice_vertices || !VOL.ice_indices) return;
  function decode(b64, Ctor){
    const bin = atob(b64);
    const buf = new ArrayBuffer(bin.length);
    const u8 = new Uint8Array(buf);
    for (let i=0;i<bin.length;i++) u8[i] = bin.charCodeAt(i);
    return new Ctor(buf);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(decode(VOL.ice_vertices, Float32Array), 3));
  geo.setIndex(new THREE.BufferAttribute(decode(VOL.ice_indices, Uint32Array), 1));
  geo.computeVertexNormals();
  geo.computeBoundingBox();
  iceBox = geo.boundingBox.clone();
  const mat = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, depthTest: false, side: THREE.DoubleSide,
    vertexShader: `varying vec3 vN; varying vec3 vV;
      void main(){ vN = normalize(normalMatrix * normal);
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vV = normalize(-mv.xyz);
        gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `varying vec3 vN; varying vec3 vV;
      void main(){
        float f = pow(1.0 - abs(dot(normalize(vN), normalize(vV))), 2.0);
        vec3 c = mix(vec3(0.06, 0.50, 0.78), vec3(0.70, 0.97, 1.0), f);
        gl_FragColor = vec4(c, 0.08 + 0.40 * f); }`
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.renderOrder = 4;
  mesh.frustumCulled = false;
  G.icing.add(mesh);
})();

/* ---------- thicker, brighter flight paths ---------- */
(function pathsV2(){
  clearGroup(G.paths);
  const COLH = 0x0f9d84, COLP = 0xe8781e, DANGER = 0xd9534f;
  function tube(points, color, radius, opacity){
    const curve = new THREE.CatmullRomCurve3(points.map(V));
    const geo = new THREE.TubeGeometry(curve, Math.min(1400, points.length*2), radius, 8, false);
    const mat = new THREE.MeshStandardMaterial({color, emissive:color, emissiveIntensity:0.16,
      roughness:0.62, metalness:0, transparent:true, opacity:opacity === undefined ? 0.97 : opacity});
    return new THREE.Mesh(geo, mat);
  }
  ['hac_ppo','ppo'].forEach(m=>{
    const p = M[m].p, col = m === 'hac_ppo' ? COLH : COLP;
    G.paths.add(tube(p, col, 0.042));
    const h = M[m].hazard;
    let run = [];
    const flush = ()=>{
      if (run.length >= 2) G.paths.add(tube(run.map(i=>p[i]), DANGER, 0.058, 0.45));
      else if (run.length === 1){
        const s = new THREE.Mesh(new THREE.SphereGeometry(0.07,10,8),
          new THREE.MeshBasicMaterial({color:DANGER, transparent:true, opacity:0.6}));
        s.position.copy(V(p[run[0]])); G.paths.add(s);
      }
      run = [];
    };
    for (let i=0;i<h.length;i++){ if (h[i] > 0.5) run.push(i); else flush(); }
    flush();
  });
  G.paths.traverse(o=>{ o.renderOrder = 30; });
  Object.values(uav).forEach(s=>{
    s.scale.setScalar(1.3);
    if (s.material) s.material.emissiveIntensity = 0.55;
  });
})();

/* ---------- nominal path / goal emphasis ---------- */
if (typeof nominal !== 'undefined' && nominal.material){
  nominal.material.color.set(0x7f8d99);
  nominal.material.opacity = 0.80;
  nominal.material.dashSize = 0.30;
  nominal.material.gapSize = 0.18;
  nominal.material.needsUpdate = true;
}
if (typeof goal !== 'undefined'){
  goal.scale.setScalar(1.25);
  if (goal.material) { goal.material.emissive = new THREE.Color(0x2e7d32); goal.material.emissiveIntensity = 0.35; }
}

/* ---------- diagnostic icing volume + compact DOM annotation ---------- */
(function icingLabel(){
  if (!iceBox) return;
  const bracket = new THREE.Box3Helper(iceBox, 0x2fb9d6);
  bracket.material.transparent = true;
  bracket.material.opacity = 0.42;
  bracket.material.depthTest = false;
  bracket.renderOrder = 41;
  G.icing.add(bracket);

  const note = document.createElement('div');
  note.id = 'icingnote';
  note.innerHTML = '<b>结冰体积质心（诊断）</b>' +
    '<span>&gt;0.15 区域 / &gt;0.45 亮核 · 已参与 h 与训练</span>';
  document.body.appendChild(note);

  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.id = 'icingleader';
  svg.innerHTML = '<polyline fill="none" stroke="#2fb9d6" stroke-width="1" ' +
    'stroke-dasharray="3 3" opacity="0.8"/>' +
    '<circle r="2.2" fill="#2fb9d6"/>';
  document.body.appendChild(svg);
  const line = svg.querySelector('polyline');
  const dot = svg.querySelector('circle');

  const panelEl = document.getElementById('panel');
  if (panelEl) note.style.top = (panelEl.getBoundingClientRect().bottom + 10) + 'px';
  document.head.insertAdjacentHTML('beforeend', `<style>
    #icingnote{position:fixed;right:16px;left:auto;top:208px;width:268px;padding:7px 9px;z-index:20;
      background:rgba(255,255,255,.94);border:1px solid #d7e7ee;border-radius:7px;
      font:12px/1.45 "Microsoft YaHei","Segoe UI",sans-serif;color:#3f5a66;
      box-shadow:0 2px 8px rgba(40,70,85,.05)}
    #icingnote b{display:block;font-size:12.5px;color:#147f9c;margin-bottom:2px;font-weight:600}
    #icingnote span{display:block;font-size:10.8px;color:#5b7480;white-space:nowrap}
    #icingleader{position:fixed;inset:0;pointer-events:none;z-index:19}
  </style>`);

  function tick(){
    requestAnimationFrame(tick);
    const v = iceBox.getCenter(new THREE.Vector3()).project(camera);
    if (v.z < -1 || v.z > 1){ svg.style.display = 'none'; return; }
    svg.style.display = 'block';
    const x = (v.x * 0.5 + 0.5) * innerWidth;
    const y = (-v.y * 0.5 + 0.5) * innerHeight;
    const r = note.getBoundingClientRect();
    line.setAttribute('points', `${r.left - 2},${r.top + 18} ${x},${y}`);
    dot.setAttribute('cx', x); dot.setAttribute('cy', y);
  }
  tick();
})();

/* ---------- terrain: shadows + contours ---------- */
scene.background = null;
if (scene.fog) scene.fog.color.set(0xe9f2f8);
(function skyGradient(){
  const sky = new THREE.Mesh(
    new THREE.SphereGeometry(90, 32, 16),
    new THREE.ShaderMaterial({
      side: THREE.BackSide, depthWrite: false, depthTest: false,
      vertexShader: `varying vec3 vP; void main(){ vP = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
      fragmentShader: `varying vec3 vP; void main(){
        float h = normalize(vP).y;
        vec3 top = vec3(0.55, 0.72, 0.88);
        vec3 bot = vec3(0.93, 0.97, 1.0);
        gl_FragColor = vec4(mix(bot, top, smoothstep(-0.06, 0.75, h)), 1.0); }`
    })
  );
  sky.renderOrder = -100;
  scene.add(sky);
})();
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
let sunLight = null;
scene.traverse(o=>{
  if (o.isDirectionalLight && !sunLight && o.intensity >= 0.5) sunLight = o;
});
if (sunLight){
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(2048, 2048);
  sunLight.target.position.set(9, 0, 0);
  scene.add(sunLight.target);
  const sc = sunLight.shadow.camera;
  sc.left = -22; sc.right = 22; sc.top = 22; sc.bottom = -22; sc.near = 1; sc.far = 80;
  sunLight.shadow.bias = -0.0009;
}
G.terrain.children.forEach((o, i)=>{
  if (o.isMesh){ o.castShadow = true; o.receiveShadow = true;
    if (o.material && o.material.color) o.material.color.set(0xd7e6e3); }
});

(function contours(){
  const t = DATA.scene.terrain, nx = t.nx, ny = t.ny;
  const segs = [];
  const levels = [0.1, 0.2, 0.3, 0.4, 0.5];
  function edge(i1, j1, i2, j2, lev){
    const h1 = t.h[j1*nx+i1], h2 = t.h[j2*nx+i2];
    if ((h1 < lev) === (h2 < lev)) return;
    const u = (lev - h1) / (h2 - h1);
    segs.push(t.x[i1] + u*(t.x[i2]-t.x[i1]), lev + 0.012, t.y[j1] + u*(t.y[j2]-t.y[j1]));
  }
  levels.forEach(lev=>{
    for (let j=0;j<ny-1;j++) for (let i=0;i<nx-1;i++){
      const before = segs.length;
      edge(i,j, i+1,j, lev);
      edge(i+1,j, i+1,j+1, lev);
      edge(i+1,j+1, i,j+1, lev);
      edge(i,j+1, i,j, lev);
      if (segs.length - before !== 6) segs.length = before;
    }
  });
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(segs, 3));
  G.terrain.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({
    color: 0x5f878a, transparent: true, opacity: 0.34})));
})();

/* ---------- wind streamlines ---------- */
(function streamlines(){
  const layer = DATA.scene.wind.find(w=>Math.abs(w.z-1.9)<0.01) || DATA.scene.wind[0];
  const pts = layer.p, wv = layer.w, n = pts.length/3;
  const nxp = 12, nyp = 8;
  const xs = [], ys = [];
  for (let j=0;j<nyp;j++){ ys.push(pts[(j*nxp)*3+1]); }
  for (let i=0;i<nxp;i++){ xs.push(pts[i*3]); }
  const x0 = xs[0], x1 = xs[nxp-1], y0 = ys[0], y1 = ys[nyp-1];
  function sample(x, y){
    const fi = (x-x0)/(x1-x0)*(nxp-1), fj = (y-y0)/(y1-y0)*(nyp-1);
    const i = Math.max(0, Math.min(nxp-2, Math.floor(fi)));
    const j = Math.max(0, Math.min(nyp-2, Math.floor(fj)));
    const u = fi-i, v = fj-j;
    const k00=(j*nxp+i)*3, k10=k00+3, k01=k00+nxp*3, k11=k01+3;
    const lerp=(a,b,t)=>a+(b-a)*t;
    const U = lerp(lerp(wv[k00],wv[k10],u), lerp(wv[k01],wv[k11],u), v);
    const Vv = lerp(lerp(wv[k00+1],wv[k10+1],u), lerp(wv[k01+1],wv[k11+1],u), v);
    return [U, Vv];
  }
  const mat = new THREE.LineBasicMaterial({color:0x4d7a94, transparent:true, opacity:0.38});
  for (let sj=0;sj<4;sj++) for (let si=0;si<5;si++){
    let x = 1.0 + si*3.6, y = -6.4 + sj*3.9;
    const line = [];
    for (let s=0;s<44;s++){
      line.push(x, layer.z, y);
      const [U,Vv] = sample(x,y);
      const sp = Math.hypot(U,Vv) + 1e-4;
      x += U/sp*0.20; y += Vv/sp*0.20;
      if (x<0.4||x>17.6||y<-7.6||y>7.6) break;
    }
    if (line.length >= 6){
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(line,3));
      G.wind.add(new THREE.Line(g, mat));
    }
  }
})();

/* ---------- ruler + scale bar ---------- */
function smallLabel(text, color){
  const c = document.createElement('canvas');
  c.width = 240; c.height = 64;
  const ctx = c.getContext('2d');
  ctx.fillStyle = 'rgba(255,255,255,0.92)';
  ctx.strokeStyle = '#d7e2e6'; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.rect(2,2,236,60); ctx.fill(); ctx.stroke();
  ctx.font = '28px "Microsoft YaHei","Segoe UI",sans-serif';
  ctx.fillStyle = color; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.fillText(text, 120, 33);
  const tex = new THREE.CanvasTexture(c);
  tex.minFilter = THREE.LinearFilter;
  const spr = new THREE.Sprite(new THREE.SpriteMaterial({map:tex, transparent:true,
    depthWrite:false, depthTest:false}));
  spr.scale.set(1.15, 0.31, 1);
  return spr;
}
(function furniture(){
  const mat = new THREE.MeshBasicMaterial({color:0x90a4ae, transparent:true, opacity:0.55});
  const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.022,0.022,4.2,8), mat);
  rod.position.set(15.95, 2.1, -6.9);
  scene.add(rod);
  for (let h=1; h<=4; h++){
    const tick = new THREE.Mesh(new THREE.BoxGeometry(0.24,0.025,0.025), mat);
    tick.position.set(15.95, h, -6.9);
    scene.add(tick);
    const lab = smallLabel(h + ' km', '#546e7a');
    lab.position.set(15.10, h, -6.9);
    scene.add(lab);
  }
  const bar = new THREE.Mesh(new THREE.BoxGeometry(2.0,0.035,0.035),
    new THREE.MeshBasicMaterial({color:0x546e7a, transparent:true, opacity:0.62}));
  bar.position.set(15.05, 0.16, -6.9);
  scene.add(bar);
  [-0.55, 0.55].forEach(dx=>{
    const cap = new THREE.Mesh(new THREE.BoxGeometry(0.035,0.16,0.035),
      new THREE.MeshBasicMaterial({color:0x546e7a, transparent:true, opacity:0.62}));
    cap.position.set(15.05 + dx*1.0, 0.22, -6.9);
    scene.add(cap);
  });
  const lab = smallLabel('2 km', '#455a64');
  lab.position.set(15.05, 0.55, -6.9);
  scene.add(lab);
})();

/* ---------- UI ---------- */
const title = document.querySelector('#title h1');
if (title) title.textContent = 'HAC-PPO 3D 局部修正 · 体渲染 v2';
const sub = document.querySelector('#title p');
if (sub) sub.innerHTML = 'seed 101 / episode 2 · 192×128×64 LWC/结冰纹理 raymarch<br>体渲染与网页同一场景；轨迹为闭环策略实际输出，非手工绘制。';

const legend = document.getElementById('legend');
if (legend) legend.innerHTML = `
  <div><span class="sw" style="background:#0f9d84"></span>HAC-PPO v3</div>
  <div><span class="sw" style="background:#e8781e"></span>PPO</div>
  <div><span class="sw" style="background:#8a97a2"></span>标称路径（无修正）</div>
  <div><span class="sw" style="background:#d9534f"></span>h &gt; 0.5 侵入段</div>
  <div><span class="sw" style="background:#ffffff;border:1px solid #dbe7ee;height:9px;border-radius:4px"></span>云团体积（raymarch）</div>
  <div><span class="sw" style="background:#8fd6ea;height:9px;border-radius:4px"></span>icing &gt; 0.15 诊断体积</div>
  <div><span class="sw" style="background:#2fb9d6;height:9px;border-radius:4px"></span>icing &gt; 0.45 亮核</div>
  <div class="fine">结冰分量已包含在 h=max(...,icing,...) 中、参与训练；两级体渲染只是该分量的诊断可视化，不是额外观测或代价项。</div>`;

const volumeLegend = document.createElement('div');
volumeLegend.id = 'vollegend';
volumeLegend.innerHTML = `
  <b>体积渲染图例</b>
  <div class="row"><span>LWC 密度</span><span class="grad"></span><span>0–2.8 g/m³</span></div>
  <div class="row"><span class="dot" style="background:#8fd6ea"></span><span>icing &gt; 0.15 诊断体积</span></div>
  <div class="row"><span class="dot" style="background:#2fb9d6"></span><span>icing &gt; 0.45 亮核</span></div>`;
document.body.appendChild(volumeLegend);
document.head.insertAdjacentHTML('beforeend', `<style>
  #vollegend{position:fixed;right:16px;bottom:62px;z-index:20;background:rgba(255,255,255,.92);
    border:1px solid #dbe7ee;border-radius:9px;padding:8px 11px;color:#42545e;
    font:11.5px/1.7 "Microsoft YaHei","Segoe UI",sans-serif;box-shadow:0 2px 8px rgba(40,70,85,.06)}
  #vollegend b{display:block;font-size:11.5px;color:#2f4954;margin-bottom:3px}
  #vollegend .row{display:flex;align-items:center;gap:6px;white-space:nowrap}
  #vollegend .grad{width:58px;height:8px;border-radius:4px;
    background:linear-gradient(90deg,#eef5f8,#c8e2ec,#8fc3d6)}
  #vollegend .dot{width:10px;height:10px;border-radius:3px;display:inline-block}
</style>`);

const bar = document.getElementById('bar');
if (bar){
  const lab = document.createElement('label');
  lab.innerHTML = '体积质量 <select id="quality"><option value="high" selected>高</option><option value="low">低</option></select>';
  bar.appendChild(lab);
  lab.querySelector('select').onchange = e=>window.__demoQuality(e.target.value);
}
window.__demoQuality = function(q){
  const high = q !== 'low';
  uniforms.uSteps.value = high ? 64 : 32;
  uniforms.uOctaves.value = high ? 3 : 1;
  uniforms.uSigma.value = high ? 66.0 : 38.0;
  if (window.__demoRender) window.__demoRender();
  return high ? 'high' : 'low';
};
window.__demoRender = ()=>renderer.render(scene, camera);

const icingBox = document.getElementById('l-icing');
if (icingBox) icingBox.onchange = e=>{
  uniforms.uShowIce.value = e.target.checked ? 1.0 : 0.0;
};

const note = document.getElementById('note');
if (note) note.textContent = '拖动旋转 · 滚轮缩放 · 体渲染质量可切换';

target.set(7.8, 2.55, -0.1);
window.__demoCamera(-0.55, 0.96, 17.5);

window.__demoReady = true;
