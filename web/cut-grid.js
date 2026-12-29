// Shared by Flash > Couper and Insérer. The selected file and its Web Audio buffer stay
// owned by the editor. No worker or audio source survives a tool change.
import {meters,estimateMeter,firstBeat} from './cut-adaptive.js'
import {flashFrames,pointSeconds} from './selection.js'
import {insertGrid,sourceGrid} from './insert-grid.js'
export {estimateMeter}

const clamp=(v,lo,hi)=>Math.max(lo,Math.min(hi,v))
const secondsText=v=>v.toFixed(3).replace('.',',')
const color={bar:'#ffc369',beat:'#68bbff',cut:'#ff8a84',wave:'#7ce1ca'}
const svg=d=>'<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+d+'"/></svg>'
const loopIcon=svg('M17 2l4 4-4 4M21 6H8a5 5 0 0 0-5 5m4 11-4-4 4-4m-4 4h13a5 5 0 0 0 5-5')
const body=`
<div class="cgHead">
  <b>${svg('M2 12h3l3-8 4 16 4-13 3 5h3')}Grille rythmique</b>
  <span class="cgStatus" role="status">Analyse du tempo…</span>
  <output class="cgConfidence" aria-live="polite" style="font-size:12px;font-weight:600" title="Confiance estimée selon la régularité des accents et la différence entre les mesures possibles."></output>
  <div class="cgLegend"><span>Mesure</span><span>Temps</span><span>À retirer</span></div>
</div>
<div class="cgBar">
  <label><span class="cgLabel">Tempo (BPM)</span><input class="cgTempo" type="number" min="25" max="300" step="0.01" placeholder="BPM" aria-label="Tempo en BPM"></label>
  <div class="cgRates"><button class="cgHalf" aria-label="Diviser le tempo par deux">÷2</button><button class="cgDouble" aria-label="Doubler le tempo">×2</button></div>
  <button class="cgAuto" title="Rétablir le tempo, la mesure et le premier temps détectés">↻ Auto</button>
  <label>Temps / mesure<select class="cgMeter"><option value="" disabled hidden>…</option>${meters.map(n=>n===6?'<option>6/4</option><option>6/8</option>':'<option>'+n+'</option>').join('')}</select></label>
  <label>Premier temps (s)<input class="cgOrigin" type="number" min="0" step="0.001" value="0"></label>
  <button class="cgSet" title="Prendre la position du lecteur comme premier temps de la mesure">Au curseur</button>
  <button type="button" class="cgRecalc" style="color:#95f5de;background:#183c3e;border-color:#3e958a;gap:6px" title="Relancer l’analyse du morceau en conservant les réglages manuels, le zoom et la sélection">
    ${svg('M21 10a9 9 0 0 0-16-4L3 9m0-6v6h6M3 14a9 9 0 0 0 16 4l2-3m0 6v-6h-6')}Recalculer la grille
  </button>
  <div class="cgSnap" role="group" aria-label="Magnétisme">
    ${svg('M4 3v10a8 8 0 0 0 16 0V3h-5v10a3 3 0 0 1-6 0V3zM4 8h5m6 0h5')}
    <button data-snap="off" title="Pas de Flash uniquement, 80 ms">Libre</button><button data-snap="beat">Temps</button><button data-snap="bar">Mesure</button>
  </div>
</div>
<div class="cgPlot"></div>
<div class="cgZoom"><button class="cgLess" aria-label="Dézoomer">−</button><button class="cgMore" aria-label="Zoomer">+</button>
  <button class="cgFull">Tout</button><output class="cgFactor">×1</output>
  <input type="range" min="0" max="10000" value="0" aria-label="Déplacer la vue">
  <output class="cgWindow"></output></div>
<div class="cgBottom"><button class="cgLoop" disabled aria-pressed="false"></button><span class="cgActual"></span><span class="cgDrift"></span></div>
<div class="cgHelp">Molette pour zoomer · Glisse un bord pour ajuster · Double-clic pour effacer · La boucle saute la sélection avant reconstruction par Flash.</div>`

// Match Section.at exactly, including Python's ties to even and the last
// incomplete frame. Returning a zero end tells Studio to keep the true EOF.
export function flashTime(t,seconds){
  const total=Math.ceil(seconds*25-1e-8)
  const frames=t>=total/25-.02?total:Math.min(total,flashFrames(t))
  return frames===total?seconds:frames/25
}

// Listen to real audio on either side of the actual cut. The splice is
// sample-scheduled by one looping buffer, independently of the UI frame rate.
export function splicePreview(ctx,buffer,a,b){
  const rate=buffer.sampleRate,n=buffer.length
  const head=clamp(Math.round(a*rate),0,n),tail=clamp(Math.round(b*rate),0,n)
  const left=Math.min(head,4*rate),right=Math.min(n-tail,4*rate)
  if(head>=tail||left+right===0)throw Error('Choisis une partie à retirer.')
  const clip=ctx.createBuffer(buffer.numberOfChannels,left+right,rate)
  for(let c=0;c<clip.numberOfChannels;c++){
    const src=buffer.getChannelData(c),out=clip.getChannelData(c)
    out.set(src.subarray(head-left,head))
    out.set(src.subarray(tail,tail+right),left)
    // Only the loop boundary fades. The actual splice stays audible.
    const fade=Math.min(Math.floor(out.length/4),Math.round(rate*.02),left||right,right||left)
    for(let i=0;i<fade;i++){
      const ramp=i/Math.max(1,fade-1)
      out[i]*=ramp
      out[out.length-1-i]*=ramp
    }
  }
  return {clip,position:t=>t<left/rate?(head-left)/rate+t:tail/rate+t-left/rate}
}

export function cutGrid(canvas,player,seconds,overview,state,parentView,joinAt,insert=null,remember=()=>{}){
  const box=document.createElement('div')
  box.className='cutGrid'
  box.innerHTML=body
  const $=s=>box.querySelector(s)
  canvas.before(box)
  $('.cgPlot').append(canvas)
  const bpm=$('.cgTempo'),origin=$('.cgOrigin'),meter=$('.cgMeter'),pan=$('input[type=range]')
  const status=$('.cgStatus'),loop=$('.cgLoop'),actual=$('.cgActual')
  const recalc=$('.cgRecalc')
  const point=insert&&canvas.getRootNode().querySelector('[data-key="cut"]')
  if(insert){
    box.style.setProperty('--remove','#c3a6ff')
    $('.cgLegend span:last-child').textContent='Insertion'
    $('.cgHelp').textContent='Molette pour zoomer · Clique ou glisse pour placer le point. La boucle lit les quatre secondes de chaque côté sur le morceau source.'
  }
  const start=canvas.getRootNode().querySelector('[data-key="start"]')
  const end=canvas.getRootNode().querySelector('[data-key="end"]')
  // Never feed unchecked saved values into the fixed-grid stepping loop.
  if(!Number.isFinite(state.bpm)||state.bpm<25||state.bpm>300){
    state.fixed=false
    delete state.bpm
  }
  // Distinguish an unknown downbeat from an explicit zero. A manual tempo
  // changes the pulse spacing without pinning the first beat to the intro.
  if(Number.isFinite(state.origin))state.origin=clamp(state.origin,0,seconds)
  else{delete state.origin;state.manual=false}
  if(!meters.includes(state.meter)){
    state.meter=4
    state.meterDetected=false
  }
  function persist(){
    const saved={snap:mode()}
    if(state.manual)saved.manual=true
    // Keep a detected origin as a fallback on reload, free to be reanalysed.
    if((state.manual||state.fixed)&&Number.isFinite(state.origin)){
      saved.origin=state.origin
      // The downbeat alone does not say whether earlier bars exist.
      if(typeof state.freeIntro==='boolean')saved.freeIntro=state.freeIntro
    }
    if(state.fixed)Object.assign(saved,{fixed:true,bpm:state.bpm})
    // A fixed BPM does not make the initial four-beat placeholder a detection.
    if(state.manualMeter||state.fixed&&state.meterDetected){
      Object.assign(saved,{manualMeter:!!state.manualMeter,meter:state.meter,compound:compound()})
      if(!state.manualMeter)saved.meterDetected=true
    }
    remember(saved)
  }
  origin.max=seconds
  let left=0,span=seconds,peaks=overview,density=overview.length/seconds,worker,observer,detected=null,frame=0
  // A redraw keeps the exact viewport. A new cut inherits magnification
  // and follows its join instead of copying obsolete absolute coordinates.
  const viewSource=state.view||parentView
  if(viewSource){
    span=clamp(seconds/viewSource.factor,Math.min(seconds,.8),seconds)
    const relative=clamp((joinAt-viewSource.left)/viewSource.span,.15,.85)
    left=clamp(state.view?state.view.left:joinAt-relative*span,0,seconds-span)
  }
  let paint,get,commit,stop,signal,playing=false,estimate=null
  const hasTempo=()=>!!state.bpm&&(state.fixed||!!detected)
  const pendingMeter=()=>!state.manualMeter&&!state.meterDetected&&!detected&&!state.fail
  const hasGrid=()=>hasTempo()&&(Number.isFinite(state.origin)||state.fail)
  const canSnap=key=>key==='off'||hasGrid()&&(key!=='bar'||!pendingMeter())
  const mode=()=>state.snap||'beat'
  const compound=()=>meter.value==='6/8'
  const sixFour=()=>meter.value==='6/4'
  const step=()=>(compound()?30:60)/(state.bpm||120)
  const anchor=()=>state.origin||0
  const at=x=>clamp(left+x*span,0,seconds)
  function inputPoint(){
    const t=pointSeconds(point)
    // Keep an unchanged position, even if the project's grid has moved.
    // Preview typed values using the same snapping as the change handler.
    return Number.isFinite(t)&&t!==insert.point()&&point.matches(':focus')?snap(t):t
  }
  const pointTime=()=>flashTime(inputPoint(),seconds)
  const range=()=>insert?[Math.max(0,pointTime()-4),Math.min(seconds,pointTime()+4)]:get().map((t,i)=>i===1&&t===seconds?seconds:flashTime(t,seconds))
  const valid=()=>{const [a,b]=get();return a>=0&&b>a&&b<=seconds}
  // One timeline for painting, snapping, selection moves and duration
  // checks. Times are unrounded until they reach Flash's 80 ms boundary.
  let beats=[],bars=[],slots=[],first=0,freeUntil=0
  function nearest(points,t){
    let lo=0,hi=points.length
    while(lo<hi){
      const mid=(lo+hi)>>1
      if(points[mid]<t)lo=mid+1
      else hi=mid
    }
    return lo>0&&(lo===points.length||t-points[lo-1]<points[lo]-t)?lo-1:lo
  }
  function timeline(){
    beats=[];bars=[];slots=[];first=0;freeUntil=0
    if(!hasGrid())return
    const map=state.grid,m=state.meter
    // A stitched grid can contain a partial bar at the second seam. A fixed
    // tempo still has to respect that phase change, just like adaptive tempo.
    if(insert&&map?.slots){
      const aligned=sourceGrid(detected,seconds,state)
      if(!aligned)return
      beats=aligned.times;slots=aligned.slots
      if(aligned.free)freeUntil=beats[0]
      bars=beats.filter((t,i)=>slots[i]%m===0)
      return
    }
    if(map&&!state.fixed){
      // A new downbeat regroups the existing local pulses and nudges
      // their phase. Only a manual BPM explicitly fixes the spacing.
      const k=state.manual?nearest(map.times,anchor()):map.first
      const delta=state.manual?anchor()-map.times[k]:0
      // Only 6/8 uses eighths. Keep every other detected eighth for
      // any quarter-note meter, anchored at the selected downbeat.
      const halve=!compound()&&map.compound
      const double=compound()&&!map.compound
      first=0
      for(let i=halve?k%2:0;i<map.times.length;i+=halve?2:1){
        const t=map.times[i]+delta
        if(t>seconds)break
        if(t>=0){
          if(i<k)first++
          beats.push(t)
        }
        if(double&&i+1<map.times.length){
          const half=t+(map.times[i+1]-map.times[i])/2
          if(half>=0&&half<=seconds){
            if(i<k)first++
            beats.push(half)
          }
        }
      }
    }else{
      const dt=step()
      // Older grids saved the first downbeat without an intro flag.
      // Don't extrapolate backwards while its scan is pending.
      const unknown=state.freeIntro==null&&!state.fail
      first=state.freeIntro===true||unknown?0:Math.floor(anchor()/dt+1e-8)
      if(unknown)freeUntil=anchor()
      for(let i=-first;anchor()+i*dt<=seconds;i++)beats.push(Math.max(0,anchor()+i*dt))
    }
    if(state.freeIntro===true)freeUntil=beats[0]||0
    // A three-eighth pickup changes the bar phase without adding any
    // extra clicks or compressing the subdivision spacing. A manually
    // chosen origin or fixed tempo takes precedence over detected resets.
    const resets=compound()&&map?.compound&&!state.fixed&&!state.manual?map.restarts:null
    let extra=0,next=0
    slots=beats.map((t,i)=>{
      if(resets?.[next]===i){extra+=3;next++}
      return i-first+extra
    })
    if(!pendingMeter())bars=beats.filter((t,i)=>slots[i]%m===0)
  }
  const points=()=>mode()==='bar'?bars:beats
  function indexAt(t){
    const list=points()
    if(!list.length||mode()==='off'||t<freeUntil-.04)return -1
    const index=nearest(list,t)
    // Let a trailing decay be edited freely beyond the last detected bar.
    const unit=step()*(mode()==='bar'?state.meter:1)
    if(t>list.at(-1)+unit/2)return -1
    return index
  }
  function snap(t){
    if(t<=0||t>=seconds)return clamp(t,0,seconds)
    const i=indexAt(t)
    return flashTime(i<0?t:points()[i],seconds)
  }
  function localBar(position){
    if(!hasTempo()||pendingMeter()||!(position>0&&position<=seconds))return 0
    const t=flashTime(position,seconds)
    if(!t)return 0
    const m=state.meter
    // Use one complete local measure, even at EOF. Never count an incomplete
    // pickup or a 6/8 phase reset as a whole bar. Each 6/8 grid tick is an eighth.
    if(!state.fixed&&state.grid&&beats.length>m&&t>=freeUntil){
      const i=clamp(nearest(beats,t)-Math.floor(m/2),0,beats.length-1-m)
      if(slots[i+m]-slots[i]===m)return beats[i+m]-beats[i]
    }
    return step()*m
  }
  function refresh(regrid=false){
    if(insert){
      const position=inputPoint(),t=flashTime(position,seconds),ok=t>0&&position<=seconds
      loop.disabled=!ok
      insert.update(position,localBar,regrid,state.fail,state.fixed&&pendingMeter())
      const length=canvas.getRootNode().querySelector('[data-key="insertLength"]').valueAsNumber
      const added=flashFrames(length)/25
      actual.textContent=ok?'Insertion à '+secondsText(t)+' s'+(added>0?
        '   /   +'+secondsText(added)+' s   /   Total ≈ '+secondsText(seconds+added)+' s':''):
        'Place le point d’insertion après le début du morceau'
      return
    }
    const [a,b]=range()
    const can=valid()&&a<b&&(a>0||b<seconds)
    loop.disabled=!can
    const drift=$('.cgDrift')
    drift.textContent=''
    if(can&&state.bpm&&mode()!=='off'&&a>0&&b<seconds){
      const i=indexAt(a),j=indexAt(b)
      if(i>=0&&j>i){
        const count=j-i,ms=Math.round(1000*((b-a)-(points()[j]-points()[i])))
        drift.textContent=count+(mode()==='bar'?(count===1?' mesure':' mesures'):' temps')+
          (ms?'  '+(ms>0?'+':'−')+Math.abs(ms)+' ms':' · durée exacte')
      }
    }
    actual.textContent=can?'Flash · '+secondsText(a)+' → '+secondsText(b)+' s   /   −'+secondsText(b-a)+' s':
      'Sélectionne le passage à retirer · Pas Flash de 80 ms'
  }
  function loopState(on){
    playing=on
    loop.setAttribute('aria-pressed',String(on))
    loop.innerHTML=loopIcon+(on?'Arrêter la boucle':insert?'Boucle autour du point':'Boucle avant IA')
  }
  // A worker can finish while a numeric edit is still in progress.
  const editing=new Set()
  function bindNumber(field,apply){
    field.oninput=()=>editing.add(field)
    field.onchange=()=>{editing.delete(field);apply()}
    field.onblur=()=>{if(editing.delete(field))apply()}
  }
  function sync(regrid=false){
    // Keep four beats selectable as an explicit override during analysis.
    meter.value=pendingMeter()?'':state.meter===6?(state.compound?'6/8':'6/4'):String(state.meter)
    timeline()
    if(insert&&beats.length&&(detected||state.fail)){
      state.snapshot={times:beats,slots,origin:anchor(),seconds,bpm:state.bpm,meter:state.meter,
        compound:compound(),fixed:!!state.fixed,free:!!state.freeIntro,confidence:estimate?.confidence||0}
    }
    const ready=hasTempo()
    if(!editing.has(bpm))bpm.value=ready?state.bpm:''
    if(!editing.has(origin))origin.value=Number.isFinite(state.origin)||state.fail?Math.round(anchor()*1000)/1000:''
    const adaptive=state.grid&&!state.fixed
    $('.cgLabel').textContent=compound()||sixFour()?'BPM à la noire':adaptive?'BPM moyen':'Tempo (BPM)'
    bpm.title=adaptive?'Modifier le tempo passe en grille fixe. Auto rétablit le suivi du tempo.':''
    // Show effective snapping without overwriting the user's preference.
    for(const button of box.querySelectorAll('[data-snap]')){
      button.disabled=!canSnap(button.dataset.snap)
      button.setAttribute('aria-pressed',String(button.dataset.snap===(canSnap(mode())?mode():'off')))
    }
    $('.cgAuto').disabled=!detected
    $('.cgHalf').disabled=!ready||state.bpm<50
    $('.cgDouble').disabled=!ready||state.bpm>150
    refresh(regrid)
    const label=adaptive?'Grille adaptative'+(state.manual?' · repère manuel':''):
      state.fixed?'Tempo fixe · manuel':detected?'Tempo fixe · premier temps estimé':state.fail?'Tempo à régler':'Analyse du tempo…'
    const dotted=ready&&compound()?(state.bpm*2/3).toLocaleString('fr-FR',{maximumFractionDigits:1}):''
    status.textContent=label+(!ready?' · magnétisme libre':!hasGrid()?' · analyse du premier temps':compound()?' · 6/8 · '+dotted+' BPM à la noire pointée':
      sixFour()?' · 6/4 · '+(state.bpm/2).toLocaleString('fr-FR',{maximumFractionDigits:1})+' BPM à la blanche':'')+
      (freeUntil&&state.freeIntro?' · intro libre jusqu’à '+secondsText(freeUntil)+' s':'')
    const badge=$('.cgConfidence')
    const manualLabel=state.manualMeter?'Manuel · '+meter.value+(state.meter===6?'':' temps'):''
    const score=estimate?.confidence||0
    badge.style.color=score>=75?'#82ebc5':score>=45?'#ffd087':'#ffaf96'
    const suggestion=estimate?
      (state.manualMeter?'Estimation · ':'')+estimate.meter+(estimate.compound?' croches':' temps')+' · confiance '+score+' %':
      state.fixed&&!state.manualMeter&&state.meterDetected?'Dernière mesure détectée · '+meter.value:
      pendingMeter()?'Analyse de la mesure…':
      detected||state.fail?'Confiance insuffisante'+(state.manualMeter?'':' · 4 temps par défaut'):''
    badge.textContent=[manualLabel,suggestion].filter(Boolean).join('  /  ')
    paint()
  }
  function updateMeter(regrid=true){
    if(detected){
      const map=state.grid
      estimate=map||estimateMeter(detected,state.bpm,state.manual?state.origin:detected.phase)
      if(!state.manualMeter){
        if(estimate){
          state.meter=estimate.meter
          state.compound=!!estimate.compound
          state.meterDetected=true
        }else if(!state.fixed||!state.meterDetected){
          state.meter=4
          state.compound=false
          state.meterDetected=false
        }
      }
      if(!state.manual)state.origin=map?map.origin??map.times[map.first]:Math.min(seconds,firstBeat(detected,state.meter))
    }
    sync(regrid)
  }
  function auto(){
    if(!detected)return
    state.manual=state.fixed=state.manualMeter=false
    state.bpm=state.grid?.bpm||detected.bpm
    updateMeter()
    persist()
  }
  function manualTempo(){
    if(!Number.isFinite(bpm.valueAsNumber)){
      bpm.value=hasTempo()?state.bpm:''
      return
    }
    state.fixed=true
    state.bpm=+clamp(bpm.valueAsNumber,25,300).toFixed(2)
    updateMeter()
    persist()
  }
  function manualOrigin(){
    state.manual=true
    state.origin=clamp(+(origin.valueAsNumber||0).toFixed(3),0,seconds)
    updateMeter()
    persist()
  }
  function zoom(scale,fraction=.5){
    const t=at(fraction)
    span=clamp(span*scale,Math.min(seconds,.8),seconds)
    left=clamp(t-span*fraction,0,seconds-span)
    view()
  }
  const windowLabel=$('.cgWindow')
  function updateView(){
    state.view={factor:seconds/span,left,span}
    windowLabel.textContent=left.toFixed(2)+' – '+(left+span).toFixed(2)+' s'
    pan.value=span===seconds?0:left/(seconds-span)*10000
  }
  function view(){
    updateView()
    $('.cgFactor').textContent='×'+Number(state.view.factor.toFixed(1))
    pan.disabled=span===seconds
    $('.cgLess').disabled=$('.cgFull').disabled=pan.disabled
    $('.cgMore').disabled=span<=.8
    paint()
  }
  // Selection previews already repaint every frame. Native audio's timeupdate
  // is too sparse for a smooth scroll when only a second is visible.
  let followFrame=0,freeView=false,wasListening=false,previousTime=0
  function animate(){
    followFrame=0
    if(!signal.aborted&&!player.paused&&span<seconds)paint()
  }
  function follow(time){
    // During Web Audio previews the native player is paused and the editor
    // supplies the position of the preview buffer instead.
    const listening=playing||!player.paused||Math.abs(time-player.currentTime)>.001
    if(!player.paused&&span<seconds&&!followFrame&&!signal.aborted)
      followFrame=requestAnimationFrame(animate)
    if(!listening||!wasListening)freeView=false
    wasListening=listening
    const jumped=time<previousTime-.01||time>previousTime+span*.5
    previousTime=time
    if(span>=seconds||!listening||canvas.matches(':active')||pan.matches(':active'))return
    const fraction=(time-left)/span
    if(freeView&&(fraction<0||fraction>=1))return
    freeView=false
    // Keep a little space ahead of the playhead. After a seek or a loop
    // jump, show the next passage immediately instead of scrolling over it.
    if(fraction>=0&&fraction<=.86)return
    const cursor=jumped||fraction<0||fraction>1 ? .15 : .86
    const target=clamp(time-span*cursor,0,seconds-span)
    if(left!==target){left=target;updateView()}
  }
  function draw(g,time){
    const w=canvas.clientWidth,h=canvas.clientHeight
    if(!w||!h)return
    follow(time)
    const scale=Math.min(3,Math.max(1,window.devicePixelRatio||1))
    if(canvas.width!==Math.round(w*scale))canvas.width=Math.round(w*scale)
    if(canvas.height!==Math.round(h*scale))canvas.height=Math.round(h*scale)
    g.setTransform(canvas.width/w,0,0,canvas.height/h,0,0)
    const x=t=>(t-left)*w/span,mid=h/2+3
    g.fillStyle='#0c1828';g.fillRect(0,0,w,h)
    const [a,b]=range(),has=!insert&&valid()&&a<b&&(a>0||b<seconds)
    if(has){
      g.fillStyle='#fe736224';g.fillRect(x(a),0,x(b)-x(a),h)
    }
    for(let i=0;i<w;i++){
      const j=Math.floor(at(i/w)*density),k=Math.ceil(at((i+1)/w)*density)
      let val=0
      for(let f=j;f<k;f++)val=Math.max(val,peaks[f]||0)
      const size=Math.max(.6,Math.min(1,val)*(h/2-26))
      g.fillStyle=has&&i>=x(a)&&i<x(b)?color.cut:color.wave
      g.fillRect(i,mid-size,1,size*2)
    }
    g.font='11px system-ui'
    if(hasGrid()){
      const dt=step(),m=state.meter,pitch=w*dt/span
      const grouped=!pendingMeter()
      const skip=Math.max(1,Math.ceil(51/(pitch*m)))
      if(state.freeIntro&&freeUntil>left){
        const width=Math.min(w,x(freeUntil))
        g.fillStyle='#b595ff17';g.fillRect(0,0,width,h-20)
        if(width>65){g.fillStyle='#d5bcff';g.fillText('Intro libre',4,13)}
      }
      for(let j=nearest(beats,left);j<beats.length&&beats[j]<=left+span;j++){
        const i=slots[j],pos=Math.floor(x(beats[j]))+.5,bar=grouped&&i%m===0
        if(!bar&&pitch<4)continue
        const hue=bar?color.bar:color.beat
        g.fillStyle=hue+(bar?'b0':'58');g.fillRect(pos,bar?18:23,1,h-42)
        g.fillStyle=hue;g.fillRect(pos,bar?16:21,bar?2:1,bar?9:4)
        if(bar&&i%(m*skip)===0)g.fillText(i<0?'−'+(-i/m):'M'+(1+i/m),pos+4,13)
        else if(grouped&&!bar&&pitch>35)g.fillText(String(1+(i%m+m)%m),pos+3,16)
      }
    }
    const interval=[.1,.2,.5,1,2,5,10,15,30,60,120,300,600].find(n=>n*w/span>=71)||600
    for(let i=Math.ceil(left/interval);i*interval<=left+span;i++){
      const t=i*interval,pos=x(t)
      g.fillStyle='#9fb7cf';g.fillRect(pos,h-19,1,4)
      g.fillText(Math.floor(t/60)+':'+(t%60).toFixed(interval<1?1:0).padStart(interval<1?4:2,'0'),pos+3,h-5)
    }
    if(has)for(const t of [a,b]){
      const pos=clamp(x(t),1,w-1)
      if(x(t)<-.01||x(t)>w+.01)continue
      g.fillStyle=color.cut;g.fillRect(pos-1,0,2,h)
      g.fillRect(pos+(t===a?0:-9),t===a?0:h-14,9,14)
    }
    if(insert&&pointTime()>0&&pointTime()>=left&&pointTime()<=left+span){
      const pos=clamp(x(pointTime()),2,w-2)
      g.fillStyle='#c3a6ff';g.fillRect(pos-2,0,4,h)
      const tag=clamp(pos-9,0,w-18)
      g.fillRect(tag,0,18,18)
      g.fillStyle='#22173f';g.fillRect(tag+4,8,10,2);g.fillRect(tag+8,4,2,10)
    }
    if(time>=left&&time<=left+span+1e-7){
      g.fillStyle='#fff';g.fillRect(Math.min(w-2,x(time)),0,2,h)
    }
    g.setTransform(1,0,0,1,0,0)
  }
  // One worker at a time, including when a cold History load needs the
  // parent of a result. Transfer small packets, never retain a chain of WAVs.
  function scan(buffer,source,point){
    return new Promise((resolve,reject)=>{
      signal.throwIfAborted()
      const rate=buffer.sampleRate,frames=buffer.length
      const extra=source?frames-Math.round(source.seconds*rate):0
      const start=Math.min(frames-extra,Math.round(point*rate))
      const passage=extra>0&&start>=0&&point<=source.seconds+.04?{start,end:start+extra}:null
      const job=worker=new Worker(new URL('./cut-analysis.js',import.meta.url),{type:'module'})
      const abort=()=>done(null,signal.reason)
      function done(data,error){
        signal.removeEventListener('abort',abort)
        job.terminate()
        if(worker===job)worker=null
        if(error)reject(error)
        else resolve(data)
      }
      signal.addEventListener('abort',abort,{once:true})
      job.onerror=job.onmessageerror=()=>done(null,Error('Analyse indisponible'))
      let offset=0
      job.onmessage=({data})=>{
        if(signal.aborted||worker!==job)return
        try{
          if(data.next){
            if(offset>=frames){job.postMessage({done:true});return}
            const size=rate*5
            const copy=i=>buffer.getChannelData(i).slice(offset,offset+size)
            const l=copy(0),r=buffer.numberOfChannels>1?copy(1):l
            job.postMessage({left:l,right:r},r===l?[l.buffer]:[l.buffer,r.buffer])
            offset+=size
            return
          }
          if(data.passage){
            const grid=insertGrid(source,start/rate,frames/rate,data.passage)
            if(grid)data.rhythm={grid,bpm:grid.bpm}
          }
          done(data)
        }catch(error){done(null,error)}
      }
      job.postMessage({rate,frames,insert:passage})
    })
  }
  async function parentGrid(parents){
    let source=null
    for(let i=parents.length-1;i>=0;i--){
      const parent=parents[i]
      if(parent.snapshot){source=parent.snapshot;continue}
      const audio=await parent.load(signal)
      const {rhythm}=await scan(audio,source,parents[i+1]?.at)
      source=sourceGrid(rhythm,audio.duration,parent.settings)
      if(source&&!signal.aborted)parent.cache?.(source)
    }
    return source
  }
  async function analyse(load,again=false){
    if(signal.aborted||recalc.disabled)return
    recalc.disabled=true
    recalc.setAttribute('aria-busy','true')
    if(again){
      // The four-beat fallback after an unsuccessful scan is not a detection.
      if(state.fail){state.fail=false;sync()}
      status.textContent='Recalcul de la grille…'
    }
    function finish(){
      worker?.terminate()
      worker=null
      recalc.disabled=false
      recalc.removeAttribute('aria-busy')
    }
    function noRhythm(error){
      state.fail=!detected
      // An explicit retry can still resolve the duration from a manual BPM.
      // Opening the editor alone must preserve the historical selection.
      const manualRetry=Boolean(again&&insert&&state.fixed&&hasTempo())
      sync(manualRetry)
      if(manualRetry)status.textContent=(error?'Analyse indisponible':'Tempo non détecté')+' · '+status.textContent
      else if(error)status.textContent=detected?'Échec du recalcul · grille conservée':'Analyse indisponible · réessaie'
      else if(again&&detected)status.textContent='Tempo indéterminé · grille conservée'
    }
    const fail=()=>{
      if(signal.aborted)return
      finish()
      noRhythm(true)
    }
    try{
      const parents=insert?.sources?.()||[]
      let source=null
      if(parents.length){
        try{source=await parentGrid(parents)}
        catch{if(signal.aborted)return} // Deleted parent: analyse the available WAV.
      }
      if(signal.aborted)return
      const buffer=await load()
      if(signal.aborted)return
      const data=await scan(buffer,source,parents[0]?.at)
      if(signal.aborted)return
      finish()
      peaks=data.peaks
      density=buffer.sampleRate/128
      if(!data.rhythm)return noRhythm(false)
      detected=data.rhythm
      state.grid=detected.grid||null
      state.freeIntro=state.grid?.free===true
      state.fail=false
      if(!state.fixed)state.bpm=state.grid?.bpm||detected.bpm
      const followOrigin=state.manual&&state.grid?.slots&&state.origin===source.origin&&state.origin!==state.grid.origin
      if(followOrigin)state.origin=state.grid.origin
      updateMeter(again)
      if(state.fixed||followOrigin)persist()
      if(again)status.textContent='Recalculée · '+status.textContent
    }catch{fail()}
  }
  function bind(api){
    get=api.get;commit=api.commit;stop=api.stop;paint=api.paint;signal=api.signal
    loopState(false)
    const home=document.createElement('button')
    home.type='button'
    home.className='cgHome'
    home.style.cssText='color:#95f5de;border-color:#3e958a;background:#183c3e;gap:6px'
    home.innerHTML=svg('M5 5v14M19 5L8 12l11 7z')+'Retour au début'
    home.onclick=()=>{
      stop()
      player.currentTime=0
      left=0
      view()
    }
    player.before(home)
    signal.addEventListener('abort',()=>home.remove(),{once:true})
    loop.onclick=()=>playing?stop():api.listen(loop,range())
    // Pointer capture prevents the browser's normal blur. Commit pending
    // numeric edits before the waveform picks the nearest beat.
    canvas.addEventListener('pointerdown',e=>{
      if(!e.isPrimary||e.button!==0)return
      const field=canvas.getRootNode().activeElement
      if(field&&(field===bpm||field===origin||field===point||field.dataset?.key==='insertBars'))field.blur()
    },{capture:true,signal})
    bindNumber(bpm,manualTempo)
    bindNumber(origin,manualOrigin)
    $('.cgHalf').onclick=()=>{bpm.value=(+bpm.value/2).toFixed(2);manualTempo()}
    $('.cgDouble').onclick=()=>{bpm.value=(+bpm.value*2).toFixed(2);manualTempo()}
    meter.onchange=()=>{
      state.manualMeter=true
      state.meter=parseInt(meter.value,10)
      state.compound=compound()
      updateMeter()
      persist()
    }
    $('.cgSet').onclick=()=>{origin.value=player.currentTime.toFixed(3);manualOrigin()}
    $('.cgAuto').onclick=auto
    recalc.onclick=()=>analyse(api.load,true)
    for(const button of box.querySelectorAll('[data-snap]'))
      button.onclick=()=>{state.snap=button.dataset.snap;sync();persist()}
    if(!insert){
      // Moving the whole cut can put the first typed edge past the other.
      // Snap all edited edges together once they form a valid range again.
      const pending=new Set(valid()?[]:[start,end])
      for(const field of [start,end])field.addEventListener('change',()=>{
        pending.add(field)
        if(!valid())return
        const [a,b]=range(),[x,y]=get()
        const from=pending.has(start)?snap(x):a
        const to=pending.has(end)?snap(y):b
        pending.clear()
        // Keep a collapsed selection disabled, including at the file end.
        const left=field===start?Math.min(from,to):from
        const right=field===end?Math.max(from,to):to
        commit(left,right===seconds?0:right)
      },{signal})
    }
    $('.cgMore').onclick=()=>zoom(.5,clamp((player.currentTime-left)/span,0,1))
    $('.cgLess').onclick=()=>zoom(2)
    $('.cgFull').onclick=()=>zoom(Infinity)
    // Let the user inspect another passage until playback catches up.
    pan.oninput=()=>{freeView=true;left=(seconds-span)*pan.valueAsNumber/10000;view()}
    canvas.addEventListener('wheel',e=>{
      e.preventDefault();e.stopPropagation()
      const r=canvas.getBoundingClientRect()
      zoom(e.deltaY<0 ? .75 : 4/3,clamp((e.clientX-r.left)/r.width,0,1))
    },{passive:false,signal})
    player.addEventListener('play',()=>{freeView=false;paint()},{signal})
    player.addEventListener('seeking',()=>{freeView=false;paint()},{signal})
    observer=new ResizeObserver(()=>{cancelAnimationFrame(frame);frame=requestAnimationFrame(paint)})
    observer.observe(canvas)
    signal.addEventListener('abort',()=>{
      worker?.terminate()
      observer.disconnect()
      cancelAnimationFrame(frame)
      cancelAnimationFrame(followFrame)
    },{once:true})
    sync();view()
    analyse(api.load)
  }
  function shift(t,begin,size){
    const list=points(),i=indexAt(begin),j=indexAt(begin+size),k=indexAt(t)
    if(i>=0&&j>i&&k>=0&&Math.abs(list[i]-begin)<=.040001&&Math.abs(list[j]-begin-size)<=.040001){
      // A snapped selection keeps its number of beats, even in a ritardando.
      const from=Math.min(k,list.length-1-(j-i))
      const a=flashTime(list[from],seconds),b=flashTime(list[from+j-i],seconds)
      if(b>a)return [a,b===seconds?0:b]
    }
    const a=flashTime(Math.min(snap(t),seconds-size),seconds)
    const b=a+size>=seconds-1e-8?seconds:flashTime(a+size,seconds)
    return b>a?[a,b===seconds?0:b]:[begin,begin+size]
  }
  return {bind,draw,refresh,range,at,snap,shift,loopState,splicePreview,get span(){return span}}
}
