// All times resolve to stereo sample boundaries. A selection belongs only
// to this listening session. It never sets edit points or trims an export.
const rate=48000
const clock=t=>Math.floor(t/60)+':'+String(Math.floor(t%60)).padStart(2,'0')
const precise=t=>clock(t)+','+String(Math.floor(t*1000)%1000).padStart(3,'0')

export function timeline({start,pause,jump,loopEnabled=false,onLoopChange}){
  const bar=document.createElement('div')
  bar.id='masterTransport'
  bar.innerHTML='<div class="masterPlay">'+
    '<button type="button" id="masterHome" title="Retour au début du morceau" aria-label="Retour au début du morceau">⏮</button>'+
    '<button type="button" id="masterPlay" class="primary">▶ Lecture</button>'+
    '<button type="button" id="masterPause">Ⅱ Pause</button>'+
    '<button type="button" id="masterStop">■ Stop</button>'+
    '<button type="button" id="masterLoop" aria-pressed="false">↻ Boucle</button>'+
    '<input type="range" id="masterSeek" aria-label="Position dans le mastering" min="0" max="1" value="0" step="0.001">'+
    '<output id="masterTime">0:00 / 0:00</output></div>'+
    '<div class="masterReadouts"><small id="masterRegion"></small>'+
    '<button type="button" id="masterClear" hidden>Effacer la zone</button>'+
    '<small id="masterMonitor"></small></div>'
  const $=s=>bar.querySelector(s)
  const play=$('#masterPlay'),hold=$('#masterPause'),stop=$('#masterStop'),home=$('#masterHome')
  const loop=$('#masterLoop'),clear=$('#masterClear'),region=$('#masterRegion')
  const seek=$('#masterSeek'),stamp=$('#masterTime')
  let duration=0,now=0,range=null,repeating=loopEnabled===true,drag=null,mode='idle',paint=()=>{}
  function repeat(enabled){
    if(repeating===enabled)return
    repeating=enabled
    onLoopChange?.()
  }
  const points=()=>repeating?(range??[0,duration]):null
  function state(next){
    mode=next
    play.disabled=!duration||mode!=='idle'
    play.textContent=mode==='loading'?'Chargement…':'▶ Lecture'
    hold.disabled=mode==='idle'
    stop.disabled=home.disabled=loop.disabled=seek.disabled=!duration
  }
  function time(t){
    now=t
    seek.value=t
    stamp.textContent=clock(t)+' / '+clock(duration)
    paint()
  }
  function display(){
    const area=drag?.preview??range
    loop.setAttribute('aria-pressed',String(repeating))
    loop.title=area?'Répéter la zone sélectionnée':'Répéter le morceau entier'
    clear.hidden=!range
    region.textContent=area?'Zone · '+precise(area[0])+' – '+precise(area[1])+' · '+(area[1]-area[0]).toFixed(2).replace('.',',')+' s':
      repeating?'Boucle · morceau entier':'Clic pour se déplacer · Glisser pour boucler une zone'
    paint()
  }
  function navigate(t,resume=true){
    if(repeating&&range&&(t<range[0]||t>=range[1]))repeat(false)
    display()
    jump(t,resume)
  }
  play.onclick=start
  hold.onclick=pause
  stop.onclick=()=>navigate(points()?.[0]??0,false)
  home.onclick=()=>navigate(0)
  loop.onclick=()=>{
    repeat(!repeating)
    const bounds=points()
    navigate(bounds&&(now<bounds[0]||now>=bounds[1])?bounds[0]:now)
  }
  function clearRange(){
    range=null
    repeat(false)
    navigate(now)
  }
  clear.onclick=clearRange
  let resume=false
  seek.oninput=()=>{
    resume=resume||mode!=='idle'
    const t=+seek.value
    navigate(t,false)
  }
  seek.onchange=()=>{
    if(resume){resume=false;start()}
  }
  function overlay(g,w,h){
    const area=drag?.preview??range
    if(!area||!duration)return
    const [a,b]=area.map(t=>t/duration*w)
    const active=repeating||drag?.preview
    g.fillStyle='rgba(6,15,28,.48)'
    g.fillRect(0,0,a,h);g.fillRect(b,0,w-b,h)
    g.fillStyle=active?'rgba(75,231,197,.21)':'rgba(190,205,225,.09)'
    g.fillRect(a,0,b-a,h)
    g.fillStyle=active?'#adffe6':'#b4bbc8'
    g.fillRect(a,0,2,h);g.fillRect(b-2,0,2,h)
    g.fillRect(a,0,9,16);g.fillRect(b-9,h-16,9,16)
  }
  function attach(canvas,redraw){
    paint=redraw
    drag=null
    const at=e=>{
      const r=canvas.getBoundingClientRect()
      return Math.round(rate*duration*Math.min(1,Math.max(0,(e.clientX-r.left)/(r.width||1))))/rate
    }
    function edge(t){
      if(!range)return null
      const [a,b]=range.map(x=>Math.abs(t-x))
      return Math.min(a,b)*canvas.clientWidth<7*duration?range[a<b?1:0]:null
    }
    canvas.onpointerdown=e=>{
      if(!duration||drag||!e.isPrimary||e.button!==0)return
      e.preventDefault()
      const t=at(e)
      drag={id:e.pointerId,x:e.clientX,anchor:edge(t)??t}
      canvas.setPointerCapture(e.pointerId)
    }
    canvas.onpointermove=e=>{
      if(!drag){canvas.style.cursor=edge(at(e))==null?'crosshair':'ew-resize';return}
      if(e.pointerId!==drag.id)return
      if(!drag.preview&&Math.abs(drag.x-e.clientX)<3)return
      const a=drag.anchor,b=at(e)
      if(Math.abs(a-b)>=.01)drag.preview=[Math.min(a,b),Math.max(a,b)]
      display()
    }
    canvas.onpointerup=e=>{
      if(drag?.id!==e.pointerId)return
      canvas.onpointermove(e)
      const area=drag.preview
      drag=null
      if(area){range=area;repeat(true)}
      navigate(area?area[0]:at(e))
    }
    canvas.onpointercancel=canvas.onlostpointercapture=e=>{
      if(drag?.id===e.pointerId){drag=null;display()}
    }
    canvas.ondblclick=clearRange
    display()
    return {position:()=>now,overlay}
  }
  state('idle')
  display()
  return {bar,attach,points,state,time,get loopEnabled(){return repeating},monitor:$('#masterMonitor'),init(seconds){
    duration=seconds
    seek.max=duration
    state(mode)
    display()
  }}
}
