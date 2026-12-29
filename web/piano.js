// Quarter notes and microseconds per quarter note. Note positions stay
// in seconds for the audio preview, including imported tempo changes.
export function staffMeter(meter){
  const found=/^([1-9]|[12]\d|3[0-2])\/(1|2|4|8|16)$/.exec(String(meter))
  const bar=found?16*Number(found[1])/Number(found[2]):0
  if(bar<2||bar>64)return {name:'4/4',bar:16,group:4}
  return {name:found[0],bar,group:found[2]==='8'&&Number(found[1])%3===0?6:4}
}

export function midiSize(parts,map){
  return JSON.stringify(parts).length+(map?JSON.stringify(map).length:0)
}

export function validateTempoMap(map){
  if(map==null)return
  if(!Array.isArray(map)||!map.length||map.some((p,i)=>!Array.isArray(p)||p.length!==2||
    !Number.isFinite(p[0])||(i?p[0]<=map[i-1][0]:p[0]!==0)||
    !Number.isInteger(p[1])||p[1]<1||p[1]>0xffffff))
    throw Error('Carte de tempo MIDI invalide.')
}

export function midiClock(map){
  const sections=[]
  for(const [beat,us] of map){
    const prev=sections.at(-1)
    const time=prev?prev.time+(beat-prev.beat)*prev.rate:0
    sections.push({beat,time,rate:us/1e6})
  }
  function at(key,value){
    let lo=0,hi=sections.length
    while(hi-lo>1){
      const mid=(lo+hi)>>1
      if(sections[mid][key]<=value)lo=mid
      else hi=mid
    }
    return sections[lo]
  }
  return {
    beats(t){const s=at('time',t);return s.beat+(t-s.time)/s.rate},
    seconds(b){const s=at('beat',b);return s.time+(b-s.beat)*s.rate}
  }
}

// Display 1–128 in the menu, store the corresponding MIDI byte (0–127).
const families=[
  ['Pianos','Piano à queue','Piano brillant','Piano électrique à queue','Piano bastringue','Piano électrique 1','Piano électrique 2','Clavecin','Clavinet'],
  ['Percussions chromatiques','Célesta','Glockenspiel','Boîte à musique','Vibraphone','Marimba','Xylophone','Cloches tubulaires','Dulcimer'],
  ['Orgues et anches libres','Orgue à tirettes','Orgue à percussion','Orgue rock','Orgue d’église','Harmonium','Accordéon','Harmonica','Bandonéon'],
  ['Guitares','Guitare classique (nylon)','Guitare folk (acier)','Guitare jazz','Guitare électrique claire','Guitare étouffée','Guitare overdrive','Guitare saturée','Harmoniques de guitare'],
  ['Basses','Basse acoustique','Basse électrique aux doigts','Basse au médiator','Basse fretless','Basse slap 1','Basse slap 2','Basse synthé 1','Basse synthé 2'],
  ['Cordes et timbales','Violon','Alto','Violoncelle','Contrebasse','Cordes en trémolo','Cordes en pizzicato','Harpe','Timbales'],
  ['Ensembles et voix','Ensemble de cordes 1','Ensemble de cordes 2','Cordes synthé 1','Cordes synthé 2','Chœur « Ah »','Voix « Ouh »','Voix synthétique','Accent orchestral'],
  ['Cuivres','Trompette','Trombone','Tuba','Trompette avec sourdine','Cor','Ensemble de cuivres','Cuivres synthé 1','Cuivres synthé 2'],
  ['Bois à anche','Saxophone soprano','Saxophone alto','Saxophone ténor','Saxophone baryton','Hautbois','Cor anglais','Basson','Clarinette'],
  ['Flûtes et sifflets','Piccolo','Flûte traversière','Flûte à bec','Flûte de Pan','Bouteille soufflée','Shakuhachi','Sifflet','Ocarina'],
  ['Synthés solo','Onde carrée','Dent de scie','Calliope','Chiff','Charang','Voix solo','Quintes','Basse et solo'],
  ['Nappes synthétiques','New age','Chaleureuse','Polysynthé','Chorale','Cordes frottées','Métallique','Halo','Balayage'],
  ['Effets synthétiques','Pluie','Bande originale','Cristal','Atmosphère','Brillance','Gobelins','Échos','Science-fiction'],
  ['Instruments traditionnels','Sitar','Banjo','Shamisen','Koto','Kalimba','Cornemuse','Violon folk','Shanai'],
  ['Percussions','Clochette','Agogô','Steel drums','Wood-block','Taiko','Tom mélodique','Tambour synthétique','Cymbale inversée'],
  ['Bruitages','Glissement sur les cordes','Souffle','Bord de mer','Chant d’oiseau','Téléphone','Hélicoptère','Applaudissements','Coup de feu']
]
function populateInstruments(select){
  select.append(new Option('Batterie · canal 10','drums'))
  let program=0
  for(const [label,...names] of families){
    const group=document.createElement('optgroup')
    group.label=label
    for(const name of names){
      group.append(new Option(String(program+1).padStart(3,'0')+' · '+name,program))
      program++
    }
    select.append(group)
  }
}
function instrumentId(part){
  if(part.drums)return 'drums'
  const n=part.program
  return Number.isInteger(n)&&n>=0&&n<=127?String(n):'0'
}

export function piano(container,c,notify,changed,seek,direct=false){
  if(!c.parts?.length)c.parts=[{name:'Melody',notes:[]}]
  container.innerHTML=`
    <div class="rollTools">
      <select aria-label="Piste MIDI active"></select>
      <label class="rollInstrument">Instrument <select aria-label="Instrument MIDI de la piste active"></select></label>
      <label>Tempo <input type="number" min="25" max="300" step="any" title="Tempo en BPM"></label>
      <button>Annuler la dernière édition</button>
      <label class="check"><input type="checkbox" class="rollAll" checked> Toutes les pistes</label>
    </div>
    <div class="rollOutput">
      <label>Sortie MIDI <select aria-label="Sortie MIDI"></select></label>
      <button type="button" class="rollScan" title="Actualiser les sorties disponibles sans demander d’autorisation">Actualiser</button>
      <button type="button" class="rollWeb" title="Autoriser le navigateur à accéder aux périphériques MIDI">Activer Web MIDI</button>
      <small role="status"></small>
    </div>
    <div class="rollTracks" hidden></div>
    <div class="rollRuler" title="Clique pour écouter à partir de cet endroit"><div></div></div>
    <div class="rollFrame">
      <div class="rollWindow">
        <div id="piano" tabindex="0" aria-label="Grille MIDI"><canvas height="1024"></canvas></div>
        <div class="rollPlayhead" aria-hidden="true" hidden></div>
      </div>
      <div class="rollBar" role="scrollbar" aria-controls="piano" aria-orientation="vertical" aria-label="Hauteur des notes" tabindex="0"><span></span></div>
      <div class="rollBar" role="scrollbar" aria-controls="piano" aria-orientation="horizontal" aria-label="Défilement dans le temps" tabindex="0"><span></span></div>
    </div>`
  const el=container.querySelector('canvas'),g=el.getContext('2d'),sel=container.querySelector('select'),tempo=container.querySelector('input')
  const instrument=container.querySelector('.rollInstrument select')
  populateInstruments(instrument)
  const timbres=new Map(Array.from(instrument.options,o=>[o.value,o.text]))
  const viewport=el.parentElement,marker=container.querySelector('.rollPlayhead')
  const all=container.querySelector('.rollAll'),legend=container.querySelector('.rollTracks')
  const ruler=container.querySelector('.rollRuler'),ticks=ruler.firstElementChild
  let pendingSeek,pressed,follow=true,expectedLeft=0
  function cancelSeek(){
    if(drag?.moved){Object.assign(drag.n,drag.original);paint()}
    clearTimeout(pendingSeek);pressed=null;drag=null
  }
  function startAt(seconds){
    cancelSeek()
    follow=true
    seek(Math.max(0,seconds))
  }
  ruler.onclick=e=>{
    const rect=ruler.getBoundingClientRect()
    startAt((viewport.scrollLeft+(e.clientX-rect.left)*ruler.offsetWidth/rect.width-1)/scale)
  }
  function playhead(seconds){
    if(seconds==null){marker.hidden=true;follow=true;return}
    const x=seconds*scale,width=viewport.clientWidth
    if(!width)return
    const here=x-viewport.scrollLeft
    if(follow&&!drag&&(here<0||here>width*.75)){
      viewport.scrollLeft=Math.max(0,Math.min(el.width-width,x-width*.75))
      expectedLeft=viewport.scrollLeft
    }
    marker.style.transform='translateX('+(x-viewport.scrollLeft)+'px)'
    marker.hidden=false
  }
  const bars=Array.from(container.querySelectorAll('.rollBar'),bar=>scrollbar(bar,viewport))
  const syncBars=()=>{
    ticks.style.transform='translateX('+(-viewport.scrollLeft)+'px)'
    bars.forEach(sync=>sync())
  }
  let initialScroll=true
  const resize=new ResizeObserver(()=>{
    if(initialScroll&&viewport.clientHeight&&viewport.scrollHeight>viewport.clientHeight){
      viewport.scrollTop=375
      initialScroll=false
    }
    syncBars()
  })
  viewport.addEventListener('scroll',()=>{
    // Let the user browse ahead during playback without snapping back.
    if(!marker.hidden&&Math.abs(viewport.scrollLeft-expectedLeft)>1)follow=false
    expectedLeft=viewport.scrollLeft
    syncBars()
  })
  resize.observe(viewport)
  let ix=0,drag,undo=[],scale,clock,rulerEnd
  const notes=()=>c.parts[ix].notes
  const clampTempo=v=>Math.min(300,Math.max(25,Number(v)||120))
  const displayBpm=us=>Math.round(60e9/us)/1000
  const bpm=()=>c.midiTempoMap?displayBpm(c.midiTempoMap[0][1]):clampTempo(c.bpm)
  function resetClock(){
    tempo.value=bpm()
    tempo.title=c.midiTempoMap?.length>1?'Tempo initial. Modifier ce champ remplace les changements de tempo par un tempo fixe.':'Tempo en BPM'
    clock=midiClock(c.midiTempoMap||[[0,60e6/bpm()]])
  }
  const snap=x=>clock.seconds(Math.round(clock.beats(x)*4)/4)
  const undoButton=container.querySelector('button')
  function record(change){
    if(direct)return
    const history=undo[ix]??=[]
    history.push(change)
    if(history.length>30)history.shift()
    undoButton.disabled=false
  }
  const save=(...edit)=>record(edit)
  const color=i=>i===0?'#78dfc3':'hsl('+((164+137.508*i)%360)+' 85% 72%)'
  function syncInstrument(){
    instrument.value=instrumentId(c.parts[ix])
    instrument.title=instrument.selectedOptions[0].text+' · Sortie MIDI et export .mid'
    // ABC undo can restore another voice while the current one stays selected.
    if(direct){
      for(const button of legend.children)button.title=button.textContent+' · '+timbres.get(instrumentId(c.parts[button.value]))
    }else legend.children[ix].title=sel.options[ix].text+' · '+instrument.selectedOptions[0].text
  }
  function highlight(){
    syncInstrument()
    undoButton.disabled=direct?!c.history.length:!undo[ix]?.length
    legend.hidden=!all.checked
    for(const button of legend.children)button.setAttribute('aria-pressed',+button.value===ix)
  }
  function drawRuler(end){
    const step=[1,2,5,10,15,30].find(t=>t*scale>=67)||60
    ticks.replaceChildren()
    for(let s=0;s<end;s+=step){
      const label=document.createElement('span')
      label.style.left=s*scale+'px'
      label.textContent=Math.floor(s/60)+':'+String(s%60).padStart(2,'0')
      ticks.append(label)
    }
  }
  function paint(){
    // Playback includes every track, even when the visible part ends early.
    let end=28
    for(const part of c.parts)for(const note of part.notes)end=Math.max(end,note[1]+4)
    scale=Math.min(75,15000/end)
    const width=Math.ceil(scale*end)
    if(end!==rulerEnd){drawRuler(end);rulerEnd=end}
    if(el.width!==width){el.width=width;syncBars()}
    else g.clearRect(0,0,width,el.height)
    for(let i=0;i<128;i++){
      g.fillStyle=[1,3,6,8,10].includes((127-i)%12)?'#101926':'#1c2b3c'
      g.fillRect(0,i*8,el.width,7)
    }
    const beats=clock.beats(end)
    for(let beat=0;beat<beats;beat+=Math.max(1,Math.ceil(beats/width))){
      g.fillStyle='#28394c'
      g.fillRect(clock.seconds(beat)*scale,0,1,el.height)
    }
    // The clock counts quarter notes, the score counts sixteenths.
    const bar=staffMeter(c.staffMeter).bar/4
    g.fillStyle='#465b74'
    for(let beat=0;beat<beats;beat+=bar*Math.max(1,Math.ceil(beats/(bar*width))))
      g.fillRect(clock.seconds(beat)*scale,0,1,el.height)
    function drawTrack(i){
      g.fillStyle=all.checked?color(i):'#78dfc3'
      for(const [a,b,n] of c.parts[i].notes)
        g.fillRect(a*scale,(127-n)*8,Math.max(2,(b-a)*scale-1),7)
    }
    if(all.checked){
      g.globalAlpha=.55
      for(let i=0;i<c.parts.length;i++)if(i!==ix)drawTrack(i)
      g.globalAlpha=1
    }
    drawTrack(ix)
  }
  function load(data){
    if(!data.parts.length)throw Error('Aucune note.')
    const map=data===c?c.midiTempoMap:data.tempoMap
    validateTempoMap(map)
    if(!direct&&midiSize(data.parts,map)>360000)
      throw Error('Fichier MIDI trop grand pour les paramètres du node.')
    if(data!==c)c.staffMeter=staffMeter(data.meter).name
    cancelSeek();c.parts=data.parts;ix=0;undo=[];all.checked=true
    if(map)c.midiTempoMap=map
    else delete c.midiTempoMap
    resetClock()
    sel.replaceChildren(...c.parts.map((p,i)=>new Option(p.name||'Piste '+(i+1),i)))
    legend.replaceChildren(...c.parts.map((p,i)=>{
      const button=document.createElement('button')
      button.type='button';button.value=i;button.textContent=sel.options[i].text
      button.title=button.textContent+' · '+timbres.get(instrumentId(p))
      button.style.setProperty('--track',color(i))
      button.onclick=()=>{if(ix!==i){sel.selectedIndex=i;sel.onchange()}}
      return button
    }))
    highlight();paint();viewport.scrollTop=375;viewport.scrollLeft=0;syncBars()
  }
  function pos(e){
    const rect=el.getBoundingClientRect()
    return [(e.clientX-rect.left)*el.width/rect.width/scale,127-Math.floor((e.clientY-rect.top)*128/rect.height)]
  }
  const hit=([x,y])=>notes().findIndex(([a,b,n])=>n===y&&x>=a&&x<=b)
  sel.onchange=()=>{cancelSeek();ix=+sel.value;highlight();paint()}
  all.onchange=()=>{highlight();paint()}
  function setInstrument(fields){
    const part=c.parts[ix]
    const next={...part}
    delete next.program
    delete next.drums
    Object.assign(next,fields)
    const parts=c.parts.slice()
    parts[ix]=next
    if(midiSize(parts,c.midiTempoMap)>360000){
      syncInstrument()
      notify('Limite de taille du piano roll atteinte.',true)
      return false
    }
    cancelSeek()
    c.parts[ix]=next
    syncInstrument()
    changed('instrument')
    return true
  }
  instrument.onchange=()=>{
    const part=c.parts[ix],id=instrument.value
    if(id===instrumentId(part))return
    const drums=id==='drums',fields={program:drums?0:Number(id),drums}
    if(direct){
      cancelSeek()
      return applyABC('instrument',null,fields)
    }
    const old={}
    for(const key of ['program','drums'])if(Object.hasOwn(part,key))old[key]=part[key]
    if(setInstrument(fields))record({instrument:old})
  }
  // The ABC editor owns its own history. Re-parse after every edit so
  // cursor positions and undo always refer to the displayed source.
  if(direct){
    tempo.disabled=c.midiTempoMap.length>1
    undoButton.textContent='Annuler la dernière édition ABC'
  }
  function applyABC(kind,before,after,rollback){
    try{
      if(c.change(kind,ix,before,after)==='instrument'){
        highlight();changed('instrument');return
      }
    }
    catch(error){
      rollback?.();resetClock();paint();highlight()
      notify(error.message,true)
      return
    }
    resetClock();paint();highlight();changed('abc')
  }
  tempo.onchange=()=>{
    if(direct)return applyABC('tempo',null,clampTempo(tempo.value))
    c.midiTempoMap=[[0,Math.round(60e6/clampTempo(tempo.value))]]
    resetClock();paint();changed()
  }
  undoButton.onclick=()=>{
    if(direct)return applyABC('undo')
    const change=undo[ix]?.pop()
    if(!change)return
    if(change.instrument){
      if(!setInstrument(change.instrument))undo[ix].push(change)
      highlight()
      return
    }
    notes().splice(...change)
    highlight();paint();changed('notes')
  }
  el.ondblclick=e=>{
    cancelSeek()
    const p=pos(e),i=hit(p)
    const before=notes()[i]
    if(i>=0){save(i,0,notes()[i]);notes().splice(i,1)}
    else{
      if(p[0]>=600||p[0]<0)return
      if(notes().length>=8000)return notify('Limite de 8 000 notes pour cette piste.',true)
      if(c.parts.reduce((n,part)=>n+part.notes.length,0)>=32000)
        return notify('Limite de 32 000 notes pour le projet.',true)
      const start=Math.min(600,snap(p[0])),note=[start,Math.min(601,clock.seconds(clock.beats(start)+.5)),p[1],95]
      if(midiSize(c.parts,c.midiTempoMap)+JSON.stringify(note).length+1>360000)
        return notify('Limite de taille du piano roll atteinte.',true)
      save(notes().length,1);notes().push(note)
    }
    if(direct)return applyABC('notes',before,i<0?notes().at(-1):null,()=>i<0?notes().pop():notes().splice(i,0,before))
    paint();changed('notes')
  }
  el.onpointerdown=e=>{
    if(e.button!==0||!e.isPrimary)return
    cancelSeek()
    pressed={x:e.clientX,y:e.clientY,id:e.pointerId}
    const p=pos(e),n=notes()[hit(p)]
    if(!n)return
    drag={n,p,resize:(n[1]-p[0])*scale<5,original:[...n]}
    el.setPointerCapture(e.pointerId)
  }
  el.onpointermove=e=>{
    if(!pressed||e.pointerId!==pressed.id||!drag||!e.buttons)return
    if(!drag.moved&&Math.hypot(e.clientX-pressed.x,e.clientY-pressed.y)<3)return
    const {n,p,original,resize}=drag,[x,y]=pos(e)
    if(!drag.moved){save(notes().indexOf(n),1,original);drag.moved=true}
    if(resize)n[1]=Math.min(601,Math.max(clock.seconds(clock.beats(n[0])+.25),snap(x)))
    else{
      const duration=original[1]-original[0]
      const delta=Math.round((clock.beats(x)-clock.beats(p[0]))*4)/4
      n[0]=Math.max(0,Math.min(600-duration,clock.seconds(clock.beats(original[0])+delta)))
      n[1]=n[0]+duration;n[2]=Math.max(0,Math.min(127,y))
    }
    paint()
  }
  el.onpointerup=el.onpointercancel=e=>{
    if(!pressed||e.pointerId!==pressed.id)return
    if(e.type==='pointercancel')return cancelSeek()
    if(drag?.moved){
      const {original,n}=drag
      if(direct)applyABC('notes',original,n,()=>Object.assign(n,original))
      else changed('notes')
    }
    else if(e.type==='pointerup'&&Math.hypot(e.clientX-pressed.x,e.clientY-pressed.y)<3){
      // A second press cancels this seek before the double-click edit.
      const seconds=pos(e)[0]
      pendingSeek=setTimeout(()=>startAt(seconds),330)
    }
    pressed=null;drag=null
  }
  load(c)
  let left=0,top=375
  function remember(){
    cancelSeek()
    resize.disconnect()
    left=el.parentElement.scrollLeft
    top=el.parentElement.scrollTop
    drag=null
  }
  function attach(slot){
    slot.replaceWith(container)
    if(bpm()!==Number(tempo.value)){
      resetClock()
      paint()
    }
    el.parentElement.scrollLeft=left
    el.parentElement.scrollTop=top
    resize.observe(viewport);syncBars()
  }
  return {owner:c,remember,attach,load,playhead,startAt,cancelSeek,dispose:()=>{cancelSeek();resize.disconnect()},data:()=>({tempo:bpm(),tempoMap:c.midiTempoMap,meter:staffMeter(c.staffMeter).name,parts:c.parts})}
}

// Keep the scroll handles visible even with auto-hiding OS scrollbars.
// Pointer deltas use the screen size of the track, including graph zoom.
function scrollbar(bar,view){
  const vertical=bar.getAttribute('aria-orientation')==='vertical'
  const pos=vertical?'scrollTop':'scrollLeft'
  const size=vertical?'clientHeight':'clientWidth'
  const extent=vertical?'scrollHeight':'scrollWidth'
  const edge=vertical?'top':'left',length=vertical?'height':'width'
  const thumb=bar.firstElementChild
  let max=0,fraction=1,grab=null
  function sync(){
    if(!bar[size])return
    max=Math.max(0,view[extent]-view[size])
    fraction=max?Math.min(1,Math.max(28/bar[size],view[size]/view[extent])):1
    thumb.style[length]=fraction*100+'%'
    thumb.style[edge]=(max?(1-fraction)*view[pos]/max:0)*100+'%'
    bar.setAttribute('aria-valuemax',max)
    bar.setAttribute('aria-valuenow',Math.round(view[pos]))
    bar.setAttribute('aria-disabled',!max)
    bar.tabIndex=max?0:-1
  }
  function pointer(e){
    const rect=bar.getBoundingClientRect()
    return ((vertical?e.clientY:e.clientX)-rect[edge])/rect[length]
  }
  function move(e){
    if(grab===null||fraction===1)return
    view[pos]=max*(pointer(e)-grab)/(1-fraction)
    sync()
  }
  bar.onpointerdown=e=>{
    if(e.button!==0||!max)return
    bar.setPointerCapture(e.pointerId)
    grab=e.target===thumb?pointer(e)-(1-fraction)*view[pos]/max:fraction/2
    move(e)
  }
  bar.onpointermove=move
  bar.onlostpointercapture=bar.onpointercancel=bar.onpointerup=()=>{grab=null}
  bar.onkeydown=e=>{
    const jump={Home:0,End:max,PageDown:view[pos]+view[size],PageUp:view[pos]-view[size],
      [vertical?'ArrowDown':'ArrowRight']:view[pos]+32,[vertical?'ArrowUp':'ArrowLeft']:view[pos]-32}
    if(Object.hasOwn(jump,e.key)){e.preventDefault();view[pos]=jump[e.key];sync()}
  }
  bar.onwheel=e=>{
    e.preventDefault()
    const delta=vertical?e.deltaY:(e.deltaX||e.deltaY)
    view[pos]+=delta*(e.deltaMode===1?16:e.deltaMode===2?view[size]:1)
  }
  return sync
}
