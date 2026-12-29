// Adapted from tritant's Stem Mixer (see LICENSE), web/stem_mixer.js
// (4d50597f580ee153a36a8d118f58eba1f8dd2e5f). Stereo metering, EQ bands and log graph.
const keys=['low','mid','high']
const names={low:'Graves',mid:'Médiums',high:'Aigus'}
const colors=['#73baff','#ffbb68','#ceabff']
const defaults=()=>({
  enabled:false,
  low:{on:true,freq:100,gain:0},
  mid:{on:true,freq:1000,gain:0,q:.7},
  high:{on:true,freq:8000,gain:0}
})
const clamp=(n,lo,hi)=>Math.max(lo,Math.min(hi,n))
function restored(value){
  const result=defaults()
  result.enabled=value?.enabled===true
  for(const key of keys){
    const band=value?.[key],dest=result[key]
    dest.on=band?.on!==false
    if(Number.isFinite(band?.freq))dest.freq=clamp(Math.round(band.freq),20,20000)
    if(Number.isFinite(band?.gain))dest.gain=clamp(Math.round(10*band.gain)/10,-18,18)
    if(key==='mid'&&Number.isFinite(band?.q))dest.q=clamp(Math.round(10*band.q)/10,.1,12)
  }
  return result
}
const freqAt=x=>20*1000**x
const logPosition=f=>Math.log10(f/20)/3

// Same normalized coefficients as mastering_eq.py, including the original shelf bandwidth.
export function coefficients(key,{freq,gain,q},rate=48000){
  const A=10**(gain/40),w=2*Math.PI*freq/rate,s=Math.sin(w),c=Math.cos(w)
  if(key==='mid'){
    const alpha=s/(2*q),a0=1+alpha/A
    return [[(1+alpha*A)/a0,-2*c/a0,(1-alpha*A)/a0],[1,-2*c/a0,(1-alpha/A)/a0]]
  }
  const sign=key==='low'?1:-1
  const t=2*Math.sqrt(A)*s*Math.sinh(Math.LN2/2*w/s)
  const p=A+1,m=A-1,b=p-sign*m*c,a=p+sign*m*c
  return [[A*(b+t)/(a+t),2*A*(sign*m-p*c)/(a+t),A*(b-t)/(a+t)],
          [1,-2*(sign*m+p*c)/(a+t),(a-t)/(a+t)]]
}
const active=(e,k)=>e?.enabled&&e[k].on&&Math.abs(e[k].gain)>.01
export const hasEQ=e=>keys.some(k=>active(e,k))
export function response(sections,f){
  const w=2*Math.PI*f/48000,c=Math.cos(w),s=Math.sin(w)
  const power=([x,y,z])=>((x+z)*c+y)**2+((x-z)*s)**2
  let sum=0
  for(const [b,a] of sections)sum+=10*Math.log10(power(b)/power(a))
  return sum
}

// B arrives already equalized by the shared preview/export DSP.
function liveGraph(ctx,a,b){
  let selected=null
  const splitter=ctx.createChannelSplitter(2)
  const meters=[0,1].map(ch=>{
    const analyser=ctx.createAnalyser()
    analyser.fftSize=8192
    analyser.smoothingTimeConstant=.7
    splitter.connect(analyser,ch)
    return {analyser,data:new Float32Array(analyser.frequencyBinCount)}
  })
  return {meters,select(side){
    const src=side?b:a
    if(selected===src)return
    selected?.disconnect(splitter)
    src.connect(splitter)
    selected=src
  },close(){
    selected?.disconnect(splitter)
    splitter.disconnect()
  }}
}

export function masterEQ(host,changed,graphs){
  let eq=defaults(),side=1,live=null,curve=[],locked=true
  host.innerHTML=`
    <div class="sm-eq-titlebar">
      <label class="check"><input type="checkbox" class="sm-eq-enable">Égaliseur paramétrique</label>
      <span class="sm-eq-legend">Courbe du master · dB</span>
      <span class="sm-eq-spectrum"></span>
      <button type="button" class="sm-eq-reset">Réinitialiser l’EQ</button>
    </div>
    <div class="sm-eq-body">
      <canvas class="sm-eq-graph" aria-label="Spectre stéréo et courbe de correction du master de 20 Hz à 20 kHz"></canvas>
      <div class="sm-eq-bands">${keys.map((band,i)=>{
        const cfg=eq[band],label=names[band]
        return `<div class="sm-eq-band" data-band="${band}" style="--band:${colors[i]}">
          <div class="sm-eq-bandlbl">${label}</div>
          <output class="sm-eq-dbval">${cfg.gain.toFixed(1)} dB</output>
          <input class="sm-eq-slider" type="range" orient="vertical" aria-label="Gain ${label} en dB"
                 min="-18" max="18" step="0.1" value="${cfg.gain}" title="Double-clic pour revenir à 0 dB">
          <button type="button" class="sm-eq-onoff" aria-label="Bande ${label}">ON</button>
          <label><input class="sm-eq-freq" type="number" aria-label="Fréquence ${label}" min="20" max="20000" step="1" value="${cfg.freq}">Hz</label>
          ${band==='mid'?'<label><input class="sm-eq-q" type="number" min="0.1" max="12" step="0.1" value="0.7" aria-label="Facteur Q des médiums">Q</label>':'<small>Plateau</small>'}
        </div>`
      }).join('')}</div>
    </div>
    <small class="sm-eq-tip"></small>`
  const $=s=>host.querySelector(s)
  const cv=$('.sm-eq-graph'),ctx=cv.getContext('2d')
  const enable=$('.sm-eq-enable'),reset=$('.sm-eq-reset')
  const spectrum=$('.sm-eq-spectrum'),tip=$('.sm-eq-tip')
  const controls=[...host.querySelectorAll('.sm-eq-band')].map(bandEl=>{
    const band=bandEl.dataset.band
    const slider=bandEl.querySelector('.sm-eq-slider')
    const dbVal=bandEl.querySelector('.sm-eq-dbval')
    const onBtn=bandEl.querySelector('.sm-eq-onoff')
    const freq=bandEl.querySelector('.sm-eq-freq'),q=bandEl.querySelector('.sm-eq-q')
    slider.addEventListener('input',()=>{
      eq[band].gain=parseFloat(slider.value)
      refresh()
    })
    slider.addEventListener('dblclick',()=>{
      eq[band].gain=0
      refresh()
    })
    onBtn.addEventListener('click',()=>{
      eq[band].on=!eq[band].on
      refresh()
    })
    for(const [node,key] of [[freq,'freq'],[q,'q']]){
      if(!node)continue
      node.oninput=()=>{
        if(node.validity.valid&&Number.isFinite(node.valueAsNumber)){
          eq[band][key]=node.valueAsNumber
          refresh(true,node)
        }
      }
      node.onchange=node.onblur=()=>{node.value=eq[band][key]}
      node.onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();node.blur()}}
    }
    return ()=>{
      const cfg=eq[band]
      dbVal.textContent=cfg.gain.toFixed(1).replace('.',',')+' dB'
      slider.value=cfg.gain
      onBtn.setAttribute('aria-pressed',String(cfg.on))
      onBtn.textContent=cfg.on?'ON':'OFF'
      onBtn.disabled=locked||!eq.enabled
      slider.disabled=freq.disabled=onBtn.disabled||!cfg.on
      if(q)q.disabled=slider.disabled
      bandEl.classList.toggle('inactive',slider.disabled)
      if(freq!==editing)freq.value=cfg.freq
      if(q&&q!==editing)q.value=cfg.q
    }
  })
  let editing=null
  function sync(){
    enable.disabled=reset.disabled=locked
    enable.checked=eq.enabled
    controls.forEach(update=>update())
    host.classList.toggle('sm-engaged',hasEQ(eq))
    cv.classList.toggle('interactive',!locked&&eq.enabled)
    tip.textContent=eq.enabled?'Glisse un point pour régler la fréquence et le gain. Double-clique sur un curseur pour revenir à 0 dB.':
      'Active l’égaliseur pour ajuster le master. Le spectre suit la piste écoutée.'
  }
  function refresh(notify=true,field=null){
    editing=field
    sync()
    editing=null
    const sections=keys.filter(k=>active(eq,k)).map(k=>coefficients(k,eq[k]))
    curve=Array.from({length:1025},(_,i)=>response(sections,freqAt(i/1024)))
    if(notify)changed()
    draw()
  }
  enable.oninput=()=>{eq.enabled=enable.checked;refresh()}
  reset.onclick=()=>{eq={...defaults(),enabled:eq.enabled};refresh()}

  let geometry=null,drag=null,lastFrame=0
  function draw(){
    const width=cv.clientWidth,height=cv.clientHeight
    if(!width||!height)return
    const scale=Math.min(2,window.devicePixelRatio||1)
    if(cv.width!==Math.round(width*scale)||cv.height!==Math.round(height*scale)){
      cv.width=Math.round(width*scale)
      cv.height=Math.round(height*scale)
    }
    ctx.setTransform(scale,0,0,scale,0,0)
    ctx.clearRect(0,0,width,height)
    const W=width-68,H=height-40
    if(W<40||H<30)return
    ctx.save()
    ctx.translate(34,17)
    const xForFreq=f=>logPosition(f)*W
    const yForDb=db=>H/2-db/18*(H/2)
    geometry={W,H,xForFreq,yForDb}
    ctx.fillStyle='#a5bad2'
    ctx.font='11px system-ui'
    ctx.textBaseline='middle'
    ctx.textAlign='right'
    for(const db of [-18,-12,-6,0,6,12,18]){
      const y=yForDb(db)
      ctx.strokeStyle=db===0?'#55718c':'#283a50'
      ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(W,y);ctx.stroke()
      ctx.fillText((db>0?'+':'')+db,-7,y)
    }
    ctx.fillStyle='#80decb'
    ctx.textAlign='left'
    for(const db of [0,-24,-48,-72,-96])ctx.fillText(String(db),W+6,-db*H/96)
    ctx.textAlign='center'
    for(const f of (W<420?[20,100,1000,10000,20000]:[20,50,100,200,500,1000,2000,5000,10000,20000])){
      const x=xForFreq(f)
      ctx.strokeStyle='#293c52'
      ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,H);ctx.stroke()
      ctx.fillStyle='#a5bad2'
      ctx.fillText(f>=1000?f/1000+'k':String(f),x,H+13)
    }
    ctx.save()
    ctx.beginPath();ctx.rect(0,0,W,H);ctx.clip()
    if(live){
      const [l,r]=live.meters
      const binHz=48000/l.analyser.fftSize
      const fill=ctx.createLinearGradient(0,0,0,H)
      fill.addColorStop(0,'rgba(63,215,189,.66)')
      fill.addColorStop(1,'rgba(63,215,189,.04)')
      ctx.beginPath()
      let prev=Math.round(20/binHz)
      for(let x=0;x<=W;x++){
        const end=Math.round(freqAt(x/W)/binHz)
        let db=-96
        for(let i=prev;i<=end;i++)db=Math.max(db,l.data[i],r.data[i])
        prev=end
        const y=clamp(-db*H/96,0,H)
        if(x===0)ctx.moveTo(x,y);else ctx.lineTo(x,y)
      }
      ctx.strokeStyle='#73ddc1'
      ctx.lineWidth=1.2
      ctx.stroke()
      ctx.lineTo(W,H);ctx.lineTo(0,H);ctx.closePath()
      ctx.fillStyle=fill;ctx.fill()
    }
    ctx.strokeStyle=hasEQ(eq)?'#ff9f0a':'#4a9eff'
    ctx.lineWidth=2
    ctx.beginPath()
    curve.forEach((v,i)=>{
      const x=i*W/1024,y=yForDb(v)
      if(!i)ctx.moveTo(x,y);else ctx.lineTo(x,y)
    })
    ctx.stroke()
    ctx.restore()
    if(eq.enabled)keys.forEach((key,i)=>{
      const b=eq[key]
      if(!b.on)return
      const x=xForFreq(b.freq),y=yForDb(b.gain)
      const actual=clamp(yForDb(curve[Math.round(logPosition(b.freq)*1024)]),0,H)
      ctx.strokeStyle=colors[i]
      ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x,actual);ctx.stroke()
      ctx.beginPath();ctx.arc(x,y,drag===key?7:5,0,Math.PI*2)
      ctx.fillStyle=colors[i];ctx.fill()
      ctx.strokeStyle='#091320';ctx.lineWidth=1.7;ctx.stroke()
    })
    ctx.restore()
  }
  function move(e){
    if(!drag||locked||!eq.enabled||!geometry)return
    const {W,H}=geometry
    const r=cv.getBoundingClientRect()
    const x=(e.clientX-r.left)*cv.clientWidth/r.width-34
    const y=(e.clientY-r.top)*cv.clientHeight/r.height-17
    eq[drag].freq=Math.round(freqAt(clamp(x/W,0,1)))
    eq[drag].gain=Math.round(clamp(18-36*y/H,-18,18)*10)/10
    refresh()
  }
  cv.onpointerdown=e=>{
    if(!eq.enabled||locked||!geometry||e.button!==0||!e.isPrimary)return
    const {xForFreq,yForDb}=geometry
    const x=e.offsetX-34,y=e.offsetY-17
    let best=19
    for(const key of keys){
      const b=eq[key]
      const d=Math.hypot(x-xForFreq(b.freq),y-yForDb(b.gain))
      if(b.on&&d<best){best=d;drag=key}
    }
    if(drag){cv.setPointerCapture(e.pointerId);e.preventDefault()}
  }
  cv.onpointermove=e=>{if(cv.hasPointerCapture(e.pointerId))move(e)}
  cv.onlostpointercapture=()=>{drag=null;draw()}
  const observer=new ResizeObserver(draw)
  observer.observe(cv)
  function stop(){
    live?.close()
    live=null
    draw()
  }
  refresh(false)
  return {
    settings:()=>structuredClone(eq),
    fill(value){eq=restored(value);refresh(false)},
    lock(value){if(value!==locked){locked=value;sync()}},
    monitor(nextSide){
      side=nextSide
      spectrum.textContent='Spectre '+(side?'master':'source')+' · dBFS'
      live?.select(side)
    },
    connect(ctx,a,b){
      live=liveGraph(ctx,a,b)
      live.select(side)
    },
    tick(time){
      const now=performance.now()
      if(live&&now-lastFrame>=33){
        lastFrame=now
        for(const m of live.meters)m.analyser.getFloatFrequencyData(m.data)
        graphs?.tick(live.meters,side,time)
        draw()
      }
    },
    stop,
    dispose(){observer.disconnect();stop()}
  }
}
