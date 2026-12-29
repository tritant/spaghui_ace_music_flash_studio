// The audio clock and parallel sources follow the transport in tritant's Stem Mixer (see LICENSE).
// This component knows only about two WAVs and a render service, never about a node or model.
import {masterEQ,hasEQ} from './mastering-eq.js'
import {transport} from './mastering-live.js'
import {masteringRack} from './mastering-fx.js'
import {presets} from './mastering-presets.js'
import {displays,section,setExpanded,setSlider} from './mastering-graphs.js'
import {timeline} from './mastering-timeline.js'
const number=x=>x.toFixed(1).replace('.',',')
const level=v=>v.lufs==null?'Silence':number(v.lufs)+' LUFS'
// Fast path for the exact stereo float format written by scipy.io.wavfile.
// The PCM starts at byte 58 (unaligned). Keep all float peaks, even above 1.
function studioFrames(bytes,fileSize=bytes.byteLength){
  if(bytes.byteLength<58||fileSize<=58)return 0
  const wav=new DataView(bytes)
  const tag=i=>String.fromCharCode(...new Uint8Array(bytes,i,4))
  const size=fileSize-58
  if(tag(0)!=='RIFF'||tag(8)!=='WAVE'||tag(12)!=='fmt '||wav.getUint32(16,true)!==18||
     wav.getUint16(20,true)!==3||wav.getUint16(22,true)!==2||wav.getUint32(24,true)!==48000||
     wav.getUint16(32,true)!==8||wav.getUint16(34,true)!==32||tag(38)!=='fact'||
     tag(50)!=='data'||wav.getUint32(54,true)!==size||size%8)return 0
  return size/8
}
function studioFloat(ctx,bytes){
  const frames=studioFrames(bytes)
  if(!frames||ctx.sampleRate!==48000)return null
  const wav=new DataView(bytes)
  const buffer=ctx.createBuffer(2,frames,48000)
  const left=buffer.getChannelData(0),right=buffer.getChannelData(1)
  for(let i=0,pos=58;i<left.length;i++,pos+=8){
    left[i]=wav.getFloat32(pos,true)
    right[i]=wav.getFloat32(pos+4,true)
  }
  return buffer
}

export function masteringPanel({summary,context,player,interrupt,fetchTrack,service,save,filename,preferences={},remember,onPublished,exportSignal,onBackgroundExport}){
  const panel=document.createElement('details')
  panel.id='mastering'
  panel.innerHTML=summary+
    '<div class="masterBody">'+
      '<div class="masterPresets">'+
        '<label for="masterPreset">Preset</label><select id="masterPreset" disabled></select>'+
        '<button type="button" class="primary" id="masterPresetSave" disabled>Enregistrer le preset</button>'+
        '<button type="button" id="masterPresetRevert" disabled>Annuler les essais</button>'+
        '<small id="masterPresetNote" role="status"></small>'+
      '</div>'+
      '<fieldset class="masterRack" disabled>'+
        '<div class="masterClean">'+
          '<input type="checkbox" id="masterDenoise">'+
          '<label class="editAmount">Réduction<input type="range" id="masterDb" aria-label="Réduction de bruit du master" min="0" max="12" step="0.5" value="3"><output>3 dB</output></label>'+
        '</div>'+
        '<div class="masterEQ"><div class="eqHost"></div></div>'+
      '</fieldset>'+
      '<div class="row masterActions">'+
        '<button type="button" id="masterReset" disabled>Réinitialiser le master</button>'+
        '<button type="button" id="masterExport" class="primary" disabled>↓ Exporter le master · WAV</button>'+
      '</div>'+
      '<small id="masterStatus" role="status">Mesure des niveaux…</small>'+
    '</div>'
  const $=selector=>panel.querySelector(selector)
  const track=timeline({start,pause,jump,loopEnabled:preferences.loopEnabled,onLoopChange:persist})
  const monitor=track.monitor
  // The transport remains visible even when the mastering rack is folded.
  const playbackError=document.createElement('small')
  playbackError.setAttribute('role','alert')
  playbackError.className='bad'
  playbackError.hidden=true
  monitor.before(playbackError)
  const power=document.createElement('button')
  power.type='button'
  power.id='masterPower'
  power.setAttribute('role','switch')
  power.setAttribute('aria-label','Chaîne de mastering')
  $('summary .editHeading').append(power)
  const monitorStrip=document.createElement('span')
  monitorStrip.className='masterStrip'
  monitorStrip.innerHTML='<span class="masterVolume" title="Volume d’écoute uniquement · Le WAV reste inchangé">'+
    '<span>Master</span><input id="masterVolume" type="range" min="0" max="100" step="1" aria-label="Volume d’écoute du mastering">'+
    '<output for="masterVolume"></output></span>'+
    '<span id="masterVu" role="img" aria-label="Niveaux gauche et droit en dBFS" title="Niveau moyen et crêtes de l’écoute en dBFS">'+
    ['G','D'].map(ch=>'<span class="vuRow"><span>'+ch+'</span><span class="vuBar"></span><output>−∞</output></span>').join('')+
    '</span><span class="vuUnit">dBFS</span>'
  $('summary .editToggle').before(monitorStrip)
  const volume=$('#masterVolume'),meter=$('#masterVu')
  volume.value=Number.isFinite(preferences.volume)?preferences.volume:Math.round(player.volume*100)
  function showVolume(){
    volume.nextElementSibling.textContent=volume.value+' %'
    volume.setAttribute('aria-valuetext',volume.value+' %')
  }
  showVolume()
  monitorStrip.onclick=e=>{e.preventDefault();e.stopPropagation()}
  const denoise=$('#masterDenoise'),db=$('#masterDb')
  const reset=$('#masterReset'),download=$('#masterExport')
  const status=$('#masterStatus'),controls=$('.masterRack')
  const preset=$('#masterPreset'),note=$('#masterPresetNote')
  const savePreset=$('#masterPresetSave'),revert=$('#masterPresetRevert')
  let draft=null,baseline='',original=''
  let edits={}
  for(const [id,entry] of Object.entries(presets)){
    preset.add(new Option(entry.label,id))
    const saved=preferences.edits?.[id]
    if(saved&&typeof saved==='object')edits[id]=saved
  }
  preset.value=typeof preferences.selected==='string'&&Object.hasOwn(presets,preferences.selected)?preferences.selected:'personal'
  const lifetime=new AbortController(),{signal}=lifetime
  let info=null,raw=null,bypassed=preferences.bypassed===true
  let busy=false,playing=false,offset=0,duration=0
  let exported=null,neutral=true
  let loading=null,rack=null
  const graphs=displays()
  const eq=masterEQ($('.eqHost'),change,graphs)
  const denoiseCard=section($('.masterClean'),'denoise','Débruitage',denoise)
  const eqBox=$('.sm-eq-enable')
  eqBox.parentNode.remove()
  const eqCard=section($('.masterEQ'),'eq','Égaliseur paramétrique',eqBox,true)
  graphs.add(denoiseCard.body,'denoise',()=>({depth:+db.value}),(_,v)=>setSlider(db,v))
  function sections(){
    return [...panel.querySelectorAll('.fxOpen')].map(button=>[button.closest('[data-part]').dataset.part,button])
  }
  function expanded(){
    return Object.fromEntries(sections().map(([key,b])=>[key,b.getAttribute('aria-expanded')==='true']))
  }
  function restoreSections(values){
    for(const [key,b] of sections())if(typeof values?.[key]==='boolean')setExpanded(b,values[key])
  }
  function preferencesFor(versions,trial){
    return {selected:preset.value,edits:{...versions},draft:trial,bypassed,loopEnabled:track.loopEnabled,
      volume:+volume.value,expanded:expanded(),open:panel.open}
  }
  function persist(){
    if(!info||signal.aborted)return
    remember(preferencesFor(edits,draft))
  }
  panel.addEventListener('masterfold',persist)
  // Store every control, including bypassed modules, separately from the live DSP request.
  function snapshot(){
    return {denoising:denoise.checked,db:+db.value,eq:eq.settings(),rack:rack.snapshot()}
  }
  function presetLabel(){
    const id=preset.value
    note.classList.remove('bad')
    note.classList.toggle('trial',!!draft)
    note.textContent=draft?(JSON.stringify(draft)===original?
      'Réglages d’origine en écoute. Enregistre pour remplacer ta version.':
      'Essai non enregistré. Changer de preset abandonne cet essai.'):presets[id].note
    reset.textContent=id==='personal'?'Réinitialiser le master':'Charger le preset d’origine'
    for(const opt of preset.options){
      const label=presets[opt.value].label+(opt.value!=='personal'&&edits[opt.value]?' · ma version':'')
      if(opt.text!==label)opt.text=label
    }
  }
  function fillChain(chain){
    denoise.checked=chain.denoising!==false
    db.value=Number.isFinite(chain.db)?chain.db:3
    eq.fill(chain.eq)
    rack.fill(chain.rack)
  }
  function applyPreset(folds,trial=null){
    const id=preset.value
    fillChain(presets[id].chain)
    original=JSON.stringify(snapshot())
    if(edits[id])fillChain(edits[id])
    baseline=edits[id]?JSON.stringify(snapshot()):original
    draft=null
    if(trial&&typeof trial==='object'){
      fillChain(trial)
      updateDraft()
    }
    restoreSections(folds)
    presetLabel()
    refresh()
  }
  preset.onchange=()=>{
    if(!info||busy)return
    applyPreset(expanded())
    persist()
  }
  savePreset.onclick=()=>{
    if(!info||busy||signal.aborted)return
    const id=preset.value,current=snapshot()
    const next=JSON.stringify(current),versions={...edits}
    const restoring=!!edits[id]&&next===original
    if(next===original)delete versions[id]
    else versions[id]=current
    try{remember(preferencesFor(versions,null),true)}
    catch(error){
      note.classList.add('bad')
      note.textContent='Enregistrement impossible. '+error.message
      return
    }
    edits=versions
    baseline=next
    draft=null
    presetLabel()
    state()
    note.textContent=presets[id].label+(restoring?' · Réglages d’origine rétablis':' · Version enregistrée')
  }
  revert.onclick=()=>{
    if(!info||busy||signal.aborted)return
    // Restore the complete snapshot captured at selection/save, including
    // disabled bands. Never read the current draft back as a new edit.
    const folds=expanded()
    fillChain(JSON.parse(baseline))
    restoreSections(folds)
    draft=null
    presetLabel()
    refresh()
    try{
      remember(preferencesFor(edits,null),true)
      note.textContent=presets[preset.value].label+' · Essais annulés'
    }catch(error){
      note.classList.add('bad')
      note.textContent='Essais annulés à l’écoute. Projet non mis à jour. '+error.message
    }
  }
  function loadTrial(chain){
    const folds=expanded()
    fillChain(chain)
    restoreSections(folds)
    change()
  }
  function report(message,bad=false){
    status.textContent=message
    status.classList.toggle('bad',bad)
  }
  const showTime=track.time
  const engine=transport({context,service,eq,graphs,showTime,meter,onError(e){
    playbackError.hidden=false
    playbackError.textContent=e.message
  },onStop(t){
    graphs.stop()
    offset=t>=duration&&!track.points()?0:t
    playing=false
    track.state('idle')
    showTime(offset)
  }})
  function pause(){
    loading?.abort()
    loading=null
    engine.stop()
    track.state('idle')
  }
  function settings(){
    const eqState=eq.settings()
    const amount=bypassed||!denoise.checked?0:+db.value
    return {denoising:amount>0,db:amount,eq:!bypassed&&hasEQ(eqState)?eqState:null,
      rack:bypassed?{}:rack.settings()}
  }
  function gains(){
    // This fader exists only downstream of the WAV, on either monitor path.
    const gain=+volume.value/100
    return neutral?[gain,0]:[0,gain]
  }
  function showPower(){
    power.textContent=bypassed?'OFF':'ON'
    power.setAttribute('aria-checked',String(!bypassed))
    power.title=bypassed?'Activer toute la chaîne':'Couper toute la chaîne et écouter la source'
  }
  showPower()
  function listenState(){
    if(!info)return
    eq.monitor(neutral?0:1)
    const target=settings().rack.target
    const db=info.source.lufs==null||target==null?0:target-info.source.lufs
    monitor.textContent=neutral?(bypassed?'OFF':'ON')+' · Source sans traitement · '+level(info.source):
      exported?'ON · WAV exporté · '+describe(exported.stats):
      'ON · Direct · '+(target==null?'Normalisation désactivée':'Gain fixe '+(db>0?'+':'')+number(db)+' dB')
    engine.update(gains())
  }
  function state(){
    controls.disabled=busy||!info
    eq.lock(controls.disabled)
    db.disabled=!denoise.checked
    denoise.disabled=controls.disabled
    db.nextElementSibling.textContent=db.value.replace('.',',')+' dB'
    preset.disabled=reset.disabled=savePreset.disabled=controls.disabled
    revert.disabled=controls.disabled||!draft
    download.disabled=controls.disabled
    download.textContent=neutral?'↓ Exporter la source · WAV':'↓ Exporter le master · WAV'
    eqCard.sync()
    denoiseCard.sync()
    if(denoise.checked)denoiseCard.summary.textContent=db.value.replace('.',',')+' dB'
  }
  function updateDraft(){
    const current=snapshot()
    draft=JSON.stringify(current)===baseline?null:current
  }
  function change(){
    if(!info||busy||signal.aborted)return
    updateDraft()
    presetLabel()
    refresh()
    persist()
  }
  function describe(stats){
    return level(stats)+(stats.truePeak==null?'':' · '+stats.truePeak.toFixed(2).replace('.',',')+' dBTP')
  }
  function refresh(){
    if(!info||busy)return
    const params=settings()
    neutral=!params.denoising&&!params.eq&&!Object.keys(params.rack).length
    if(exported&&exported.key!==JSON.stringify(params))exported=null
    state()
    graphs.levels([info.source,exported?.stats??(neutral?info.source:{lufs:params.rack.target??null,target:true})],!!exported&&!neutral)
    engine.change(params,neutral,exported)
    listenState()
    report(neutral?'Source à gain unitaire · Aucun traitement.':exported?
      'Lecture du WAV exporté · '+describe(exported.stats):
      'Écoute en direct · Le WAV conserve les réglages et le gain entendus.')
  }
  async function measure(){
    if(info||busy||signal.aborted)return
    busy=true
    try{
      const data=await (await service({action:'measure'},signal)).json()
      if(signal.aborted)return
      if(!data.source.frames)throw Error('Piste vide.')
      rack=masteringRack(controls,data.rackSchema,change,graphs)
      info=data
      duration=info.source.frames/48000
      track.init(duration)
      offset=Math.min(player.currentTime||0,duration)
      showTime(offset)
      busy=false
      applyPreset(preferences.expanded,preferences.draft)
    }catch(e){
      busy=false
      if(!signal.aborted)report(e.message+' · Ferme puis rouvre le panneau pour réessayer.',true)
    }
  }
  let wasOpen=preferences.open!==false
  panel.ontoggle=()=>{
    if(signal.aborted)return
    if(panel.open!==wasOpen){
      wasOpen=panel.open
      if(info)persist()
      else rememberHeader()
    }
    // Folding only changes the layout. Playback has its own controls.
    if(panel.open&&!info)measure()
  }
  function rememberHeader(){
    remember({...preferences,open:panel.open,bypassed,volume:+volume.value})
  }
  volume.oninput=()=>{
    showVolume()
    if(info){
      engine.update(gains())
      persist()
    }else rememberHeader()
  }
  power.onclick=event=>{
    event.preventDefault()
    event.stopPropagation()
    bypassed=!bypassed
    showPower()
    if(info){
      refresh()
      persist()
    }else rememberHeader()
  }
  denoise.oninput=db.oninput=change
  function jump(t,resume=true){
    const restart=resume&&(playing||!!loading)
    pause()
    offset=Math.min(duration,Math.max(0,t))
    showTime(offset)
    if(restart)start()
  }
  function beginPlayback(){
    if(!loading?.loaded||signal.aborted)return
    const loop=track.points()
    if(loop&&(offset<loop[0]||offset>=loop[1]))offset=loop[0]
    if(offset>=duration)offset=0
    offset=Math.round(offset*48000)/48000
    playing=true
    track.state('playing')
    engine.start(raw,offset,gains(),settings(),loop,neutral,exported)
    loading=null
  }
  async function start(){
    if(playing||loading||!info||signal.aborted)return
    playbackError.hidden=true
    const job=loading=new AbortController()
    try{
      interrupt()
      track.state('loading')
      const ctx=context()
      await ctx.resume()
      if(job.signal.aborted)return
      if(!raw){
        const bytes=await fetchTrack(job.signal)
        if(job.signal.aborted)return
        const decoded=studioFloat(ctx,bytes)??await ctx.decodeAudioData(bytes)
        if(job.signal.aborted)return
        if(decoded.numberOfChannels!==2||decoded.sampleRate!==48000||decoded.length!==info.source.frames)
          throw Error('Le fichier audio ne correspond plus à la piste sélectionnée.')
        raw=decoded
      }
      if(signal.aborted||job.signal.aborted)return
      job.loaded=true
      beginPlayback()
    }catch(e){
      if(!job.signal.aborted){
        pause()
        report('Lecture impossible · '+e.message,true)
      }
    }
  }
  download.onclick=async()=>{
    if(!info||busy||signal.aborted)return
    if(exported){save(exported.blob,filename);return}
    const params=settings()
    busy=true
    state()
    power.disabled=true
    report('Export du morceau entier avec les réglages de l’écoute…')
    const result=(message,bad=false)=>{
      if(signal.aborted)onBackgroundExport?.(message,bad)
      else report(message,bad)
    }
    try{
      // Only the Studio owns the export. Leaving this panel still stops
      // monitoring, but the original track, settings and filename stay fixed.
      const response=await service({action:'render',...params},exportSignal)
      const stats=JSON.parse(response.headers.get('X-Master-Levels'))
      const blob=await response.blob()
      if(exportSignal?.aborted)return
      if(stats?.frames!==info.source.frames||blob.size!==58+8*stats.frames)throw Error('Master incomplet.')
      // A detached player only needs the WAV header to validate the download.
      const bytes=await (signal.aborted?blob.slice(0,58):blob).arrayBuffer()
      if(exportSignal?.aborted)return
      const buffer=signal.aborted?null:studioFloat(context(),bytes)
      if((signal.aborted?studioFrames(bytes,blob.size):buffer?.length)!==stats.frames)throw Error('WAV invalide.')
      save(blob,filename)
      if(!response.headers.get('X-Master-Take')){
        result('Téléchargement lancé, mais le Studio n’a pas pu enregistrer le WAV dans l’historique. Réessaie l’export.',true)
        return
      }
      if(!signal.aborted){
        exported={key:JSON.stringify(params),stats,blob,buffer}
        busy=false
        refresh()
      }
      result('WAV exporté et ajouté à l’historique · '+describe(stats))
      onPublished?.()
    }catch(e){
      if(!exportSignal?.aborted)result('Export interrompu · '+e.message,true)
    }finally{
      if(!signal.aborted){
        busy=false
        power.disabled=false
        state()
      }
    }
  }
  reset.onclick=()=>loadTrial(presets[preset.value].chain)
  return {panel,track,pause,measure,dispose(){
    lifetime.abort()
    exported=null
    pause()
    eq.dispose()
    graphs.dispose()
    raw=null
  }}
}
