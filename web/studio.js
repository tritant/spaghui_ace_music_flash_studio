import {editSelection,flashFrames,pointSeconds} from './selection.js'
import {masteringPanel} from './mastering.js'
import {renderStaves,staffMeter,abcCursor} from './staff.js'
import {midiPlayer} from './midi-output.js'
import {THEMES} from './visuals-themes.js'
import {piano,validateTempoMap,midiSize} from './piano.js'
const scoreLF=text=>text.replace(/\r\n?/g,'\n')
// Identify the two roles in the Flash guide, independently of the file
// name, the tab it came from and the instruments in a separate MIDI.
const abcFormatError='ABC incompatible. Il faut une seule partition Flash avec les deux voix « Vocal » et « Ins ».'
function musicSyntax(segment){
  if(/[/A-Ga-gzZxX,'\]]0+(?!\d)/.test(segment))return false
  const plain=segment.replace(/\|\]|\[\||\[\d+(?:[,-]\d+)*/g,'')
    .replace(/\[(?:\s*[\^_=]*[A-Ga-g][,']*[0-9/]*-?)+\s*\]/g,'')
    .replace(/\{\/?(?:[\^_=]*[A-Ga-g][,']*[0-9/]*-?\s*)+\}/g,'')
  return !/[\[\]{}!+]/.test(plain)
}
function validField(kind,value){
  value=value.trim()
  if(kind==='K')return /^(?:[A-G][#b♯♭]?\s*(?:maj(?:or)?|m(?:in(?:or)?)?|ion(?:ian)?|aeo(?:lian)?|dor(?:ian)?|phr(?:ygian)?|lyd(?:ian)?|mix(?:olydian)?|loc(?:rian)?)?|none|HP)(?=\s|$)/i.test(value)
  if(kind==='L')return /^[1-9]\d*\s*\/\s*[1-9]\d*$/.test(value)
  if(kind==='M')return /^(?:C\|?|none|(?:[1-9]\d*(?:\s*\+\s*[1-9]\d*)*|\(\s*[1-9]\d*(?:\s*\+\s*[1-9]\d*)*\s*\))\s*\/\s*[1-9]\d*)$/i.test(value)
  if(kind==='Q')return /^(?:(?:C(?:[1-9]\d*)?|[1-9]\d*\s*\/\s*[1-9]\d*(?:\s+[1-9]\d*\s*\/\s*[1-9]\d*)*)\s*=\s*)?(?:[1-9]\d*(?:\.\d+)?|0\.0*[1-9]\d*)$/i.test(value)
  return true
}
function flashScore(text,melody=false){
  if(typeof text!=='string'||text.length>262144)return false
  let tunes=0,body=false,voice=''
  const seen=new Set(),written=new Set()
  const select=id=>{
    if(id!=='Vocal'&&id!=='Ins')return false
    seen.add(id);voice=id
    return true
  }
  for(const raw of scoreLF(text).replace(/^\uFEFF/,'').split('\n')){
    const line=raw.replace(/"[^"]*"|%.*$/g,'').trim()
    if(!line)continue
    if(/^[KLMQ]:/.test(line)&&!validField(line[0],line.slice(2)))return false
    if(line.startsWith('X:')&&(body||++tunes>1))return false
    if(line.startsWith('V:')){
      if(!select(line.slice(2).trim().split(/\s/)[0]))return false
      continue
    }
    if(line.startsWith('K:')){
      if(!body){body=true;voice=seen.values().next().value}
    }
    if(!body||/^[a-zA-Z]:(?![|:])/.test(line))continue
    // A silent voice is part of the guide. Never count annotations,
    // comments or the chord names above a staff as a written melody.
    for(const [,kind,value] of line.matchAll(/\[([KLMQ]):([^\]]*)\]/g)){
      if(!validField(kind,value))return false
    }
    const music=line.replace(/![^!]*!|\+[^+]*\+|\[[A-UW-Za-z]:[^\]]*\]/g,'')
    for(const segment of music.split(/(?=\[V:)/)){
      const change=segment.match(/^\[V:\s*([^\s\]]+)[^\]]*\]/)
      if(change&&!select(change[1]))return false
      const notes=segment.slice(change?.[0].length||0)
      if(/[^A-Ga-gzZxXyHLMOPSTuv~.0-9\s|:\[\]{}()^_=,'\/<>+&\\!*-]/.test(notes)||!musicSyntax(notes))return false
      if(/[A-Ga-gzZxX]/.test(notes)){
        if(!voice)return false
        written.add(voice)
      }
    }
  }
  return body&&(written.size===2||melody&&written.size===1)
}

const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))
const uid=()=>[...crypto.getRandomValues(new Uint8Array(16))].map(x=>x.toString(16).padStart(2,'0')).join('')
// Keep the names and their order stable for saved workflows and tab actions.
const studioTabs=[
  ['Cover','#79beff','M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0M5.5 11A7 7 0 0 1 11 5.5M18.5 13a7 7 0 0 1-5.5 5.5'],
  ['Composer','#68e1c4','M9 18V6l12-3v12M9 10l12-3M9 18a3.3 2.7 0 1 1-6.6 0 3.3 2.7 0 1 1 6.6 0M21 15a3.3 2.7 0 1 1-6.6 0 3.3 2.7 0 1 1 6.6 0'],
  ['Partition','#bf9cff','M5 2h10l5 5v15H5a1 1 0 0 1-1-1V3a1 1 0 0 1 1-1ZM14 2v6h6M13 16v-6l3 1M13 16a2.5 2 0 1 1-5 0 2.5 2 0 1 1 5 0'],
  ['Édition','#ffb76e','M9 6a3.4 3.4 0 1 1-6.8 0 3.4 3.4 0 1 1 6.8 0M9 18a3.4 3.4 0 1 1-6.8 0 3.4 3.4 0 1 1 6.8 0M8 8l13 12M8 16 21 4'],
  ['Pistes','#65d9ee','M4 3v10m0 4v4M12 3v4m0 4v10M20 3v8m0 4v6M1.5 13h5v4h-5zM9.5 7h5v4h-5zM17.5 11h5v4h-5z'],
  ['Voix','#ff99ba','M8.5 5.5a3.5 3.5 0 1 1 7 0V11a3.5 3.5 0 0 1-7 0ZM5 11a7 7 0 0 0 14 0M12 18v4m-4 0h8'],
  ['Historique','#a7acff','M3 4v6h6M3.3 10a9 9 0 1 1 1 7M12 7v5l3.5 2.5'],
  ['Export','#95e4a5','M12 2v13m-5-5 5 5 5-5M3 15v4a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-4'],
  ['Réglages','#bbcbdf','M9.5 2h5l.6 2.6 2 .9 2.4-1.1L22 8.6l-2 1.9v3l2 1.9-2.5 4.2-2.4-1.1-2 .9-.6 2.6h-5l-.6-2.6-2-.9-2.4 1.1L2 15.4l2-1.9v-3L2 8.6l2.5-4.2 2.4 1.1 2-.9ZM15.5 12a3.5 3.5 0 1 1-7 0 3.5 3.5 0 1 1 7 0']
]
const tabs=studioTabs.map(([name])=>name)
const tabBar=studioTabs.map(([name,tone,icon],i)=>
  '<button type="button" data-act="tab:'+i+'" style="--tone:'+tone+'">'+
  '<svg aria-hidden="true" viewBox="0 0 24 24"><path d="'+icon+'"/></svg><span>'+esc(name)+'</span></button>').join('')
const modes={mastering:'Mastering',resume:'Reprendre',cover:'Générer le cover',compose:'Composer',partition:'Générer la partition',score:'Générer la partition',plan:'Générer le plan',transcribe:'Transcrire en ABC',separate:'Séparer les pistes',mix:'Enregistrer le mix',retake:'Créer une nouvelle version',edit:'Appliquer sur une copie',midi:'Générer le MIDI multipiste',asr:'Transcrire les paroles',svc:'Convertir la voix',svs:'Synthétiser le chant'}
const composeScores=[['auto','Automatique'],['abc','Partition ABC de l’éditeur'],['none','Sans partition']]
const sheetModels=[
  ['sheetsage2','SheetSage2'],
  ['refined','SheetSage2 Refined'],
  ['refined_beats','Refined + HeadBeats'],
  ['refined_beats_melody','Refined + HeadBeats + HeadMelody']
]
const seedModes=[['fixed','Fixe'],['randomize','Aléatoire (Randomize)'],['increment','Incrémenter (+1)'],['decrement','Décrémenter (−1)']]
const randomSeed=()=>{
  const [hi,lo]=crypto.getRandomValues(new Uint32Array(2))
  return (hi&0x1fffff)*2**32+lo
}
const influenceDefaults={influence:0,influenceSrc:'',influenceStart:0,influenceSeconds:30,influenceFull:false,influenceNoVocals:false,influenceLyrics:false}
const stylePlacements=[['slot','Référence · par défaut'],['turn','Échange précédent'],['both','Les deux']]
const styleFields=['mode','stylePlacement','styleAuto','styleStart']
const flashEdits=[['rewrite','Réécrire'],['continue','Continuer'],['insert','Insérer'],['cut','Couper'],['vary','Variation']]
const manualEdits=[['trim','Garder la sélection'],['cut','Couper net'],['silence','Silence'],['gain','Volume'],['fadein','Fondu entrant'],['fadeout','Fondu sortant'],['replace','Remplacer par un autre audio']]
const defaults={editFamily:'flash',flashEdit:'continue',songTextKey:'',importLyrics:'',editLyricsChanged:false,editHissy:false,editCaption:'',editLyrics:'',editNextLine:'',insertCaption:'',insertInstrumental:false,editDuration:0,editLength:0,insertLength:8,editStrength:100,loraLM:'',loraLMStrength:1,loraDiT:'',loraDiTStrength:1,seed:42,seedMode:'fixed',coverStems:false,stems:false,sep:'htdemucs-6s',...influenceDefaults,musicGraphs:true,abcMotifs:true,coverLanguage:'',coverPlan:false,mode:'cover',title:'',duration:0,batch:1,composeScore:'none',scoreSource:'audio',transpose:0,octave:0,editSteps:16,editSolver:'midpoint',depth:2,rows:[],start:0,end:0,edit:'trim',gain:0,fade:.1,cut:0,pitch:0,planSampling:[30,.9,1,0,1],abcSampling:[30,.9,.7,100,1.005],musicSampling:[100,.95,1,50,1.2]}
const stemNames={s_drums:'Batterie',s_bass:'Basse',s_other:'Autres',s_vocals:'Voix',s_vocal:'Voix',s_instrumental:'Accompagnement',s_piano:'Piano',s_guitar:'Guitare',master:'Master'}
const short=f=>stemNames[f.split('.')[0]]||f.replace(/^s_/,'').replace(/\.wav$/,'')
const option=(v,label,sel,tip='')=>'<option value="'+esc(v)+'" '+(tip?'title="'+esc(tip)+'" ':'')+(v===sel?'selected':'')+'>'+esc(label)+'</option>'
const fourStems=['Voix','Batterie','Basse','Autres instruments']
const sixStems=[...fourStems,'Guitare','Piano']
const vocalStems=['Voix','Accompagnement']
const retiredSeparator=id=>/^deformer(?:[-_][ms])?(?:[-_](?:f32|f16|bf16))?$/i.test(id.trim())
const separators=new Map([
  ['',['HDemucs',fourStems]],['htdemucs',['HTDemucs',fourStems]],
  ['htdemucs-6s',['HTDemucs 6s',sixStems]],['bs-roformer-sw',['BS-RoFormer SW',sixStems]],
  ['bs-roformer',['BS-RoFormer',vocalStems]],['mel-roformer',['Mel-RoFormer',vocalStems]],
  ['dbs',['DBS',['Dialogues','Musique','Effets sonores']]]
])
function separatorChoice([id,status]){
  const item=separators.get(id)
  if(!item)return [id,id+status,'Séparateur personnalisé']
  const [name,stems]=item
  const label=name+' · '+stems.length+' pistes'
  return [id,label+status,label+'\n'+stems.join(', ')]
}
// Match cover.score_fields: Flash uses # for sharps and ♭ for flats.
const keyNames={C:'Do',D:'Ré',E:'Mi',F:'Fa',G:'Sol',A:'La',B:'Si'}
const commonKeys='C C# D♭ D D# E♭ E F F# G♭ G G# A♭ A A# B♭ B'.split(' ')
const rareKeys=['B#','F♭','E#','C♭']
function keyChoices(roots,minor){
  return roots.map(root=>{
    const accidental=root.slice(1).replace('#','♯')
    const value=root+(minor?' minor':' major')
    const label=keyNames[root[0]]+accidental+(minor?' mineur':' majeur')
    return [value,label+' ('+root.replace('#','♯')+(minor?'m':'')+')']
  })
}
const keyGroups=[
  ['Tonalités majeures',keyChoices(commonKeys,false)],
  ['Tonalités mineures',keyChoices(commonKeys,true)],
  ['Autres écritures',[...keyChoices(rareKeys,false),...keyChoices(rareKeys,true)]]
]
const meterGroups=[
  ['Mesures simples',['2/4','3/4','4/4','2/2','3/8']],
  ['Mesures composées',['6/8','9/8','12/8','6/4']],
  ['Autres mesures',['5/4','7/4','5/8','7/8']]
]
function meterSelect(current){
  let value=String(current??'').trim().replace(/\s*\/\s*/g,'/')
  if(/^\d+(?:\.0+)?$/.test(value)&&Number(value)>0){
    const beats=Number(value)
    value=beats+'/'+([6,9,12].includes(beats)?8:4)
  }
  const custom=value!==''&&!meterGroups.some(([,items])=>items.includes(value))
  let choices=option('','Automatique',value)
  for(const [name,items] of meterGroups){
    choices+='<optgroup label="'+name+'">'+items.map(v=>option(v,v,value)).join('')+'</optgroup>'
  }
  choices+=option('custom','Personnalisée…',custom?'custom':value)
  return '<label>Signature rythmique<select data-key="timesignature">'+choices+'</select></label>'+
    '<label id="customMeter"'+(custom?'':' style="display:none"')+'>Mesure personnalisée'+
    '<input aria-label="Mesure personnalisée" placeholder="Ex. 11/8" maxlength="9" value="'+esc(custom?value:'')+'"></label>'
}
function keySelect(current=''){
  let choices=option('','Automatique',current)
  // Older projects allowed free text. Keep the saved spelling and value.
  if(current&&!keyGroups.some(([,keys])=>keys.some(([v])=>v===current))){
    choices+=option(current,current+' · enregistré',current)
  }
  for(const [name,keys] of keyGroups){
    choices+='<optgroup label="'+name+'">'+keys.map(([v,label])=>option(v,label,current)).join('')+'</optgroup>'
  }
  return '<label>Tonalité<select data-key="keyscale">'+choices+'</select></label>'
}
const act=(id,text,cl='')=>'<button class="'+cl+'" data-act="'+esc(id)+'">'+esc(text)+'</button>'
const launch=(id)=>act('run:'+id,modes[id],'primary')
const saveBlob=(blob,name)=>{
  const a=document.createElement('a')
  a.href=URL.createObjectURL(blob);a.download=name;a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),60000)
}

// Keep the stored units used by existing workflows and generation settings.
const influencePercent=value=>Math.round(Math.max(0,Math.min(10,Number(value)||0))*10)

const renderModes=['cover','compose']
const renderSolvers=[['midpoint','Midpoint · ACE'],['ab3','AB3'],['euler','Euler']]
const defaultSteps=solver=>solver==='ab3'?15:16
const validSteps=value=>Number.isInteger(value)&&value>=1&&value<=100

// Discard obsolete controls when opening a workflow or reusing an old take.
// ACE Music v0.4.1 src/web/editor.js. Apache-2.0, adapted for the Studio editor.
const sung = (line) => line && !/^(\[[^\]]*\]\s*)+$/.test(line);

/** The sung lines of the lyrics as [number from 1, words]. */
function sungLines(lyrics) {
  return lyrics.trim().split("\n").map((line, index) => [index + 1, line.trim()]).filter(([, line]) => sung(line));
}

/** The number of the first line after the changed ones; one past the last line when nothing
 * follows them. 0 when no line changed or the first changed one begins a verse, as in
 * line_after_edit of lm/contract.py. */
function lineAfterEdit(old, now) {
  const [before, after] = [old, now].map((text) => text.trim().split("\n").map((line) => line.trim()));
  if (before.join("\n") === after.join("\n")) return 0;
  let kept = 0;
  while (kept < Math.min(before.length, after.length) && before.at(-1 - kept) === after.at(-1 - kept)) kept++;
  const changed = after.length - kept;
  let first = 0;
  while (first < Math.min(changed, before.length) && before[first] === after[first]) first++;
  while (first < changed && !sung(after[first])) first++;
  if (first < changed && !sung(after[first - 1])) return 0;
  const next = sungLines(after.join("\n")).find(([number]) => number > after.length - kept);
  return next ? next[0] : after.length + 1;
}


const gridTime=value=>Math.round(Number(value)*1000)/1000
function studioSettings(values){
  const settings={...structuredClone(defaults),...values}
  if(typeof settings.insertCaption!=='string')settings.insertCaption=''
  settings.insertInstrumental=values.insertInstrumental===true
  settings.variationHissy=values.variationHissy===true
  delete settings.variationDenoise
  delete settings.variationDenoiseDb
  if(!flashEdits.some(([mode])=>mode===settings.flashEdit))settings.flashEdit='continue'
  if(!manualEdits.some(([mode])=>mode===settings.edit))settings.edit='trim'
  // Keep the action of older workflows which explicitly saved a manual edit.
  if(values.editFamily==null&&values.mode==='edit'&&values.edit)settings.editFamily='manual'
  if(!['manual','mastering'].includes(settings.editFamily))settings.editFamily='flash'
  // A legacy workflow can carry the old global AB3/15 setting on every tab.
  // Only an explicit choice in the new edit controls applies to a new edit.
  delete settings.solver
  delete settings.steps
  if(!renderSolvers.some(([id])=>id===settings.editSolver))settings.editSolver='midpoint'
  if(!validSteps(values.editSteps))settings.editSteps=defaultSteps(settings.editSolver)
  if(settings.tab==='Édition'&&['edit','retake','mastering'].includes(settings.mode))
    settings.mode=settings.editFamily==='mastering'?'mastering':settings.editFamily==='manual'?'edit':'retake'
  if(typeof settings.sep!=='string'||retiredSeparator(settings.sep))settings.sep=defaults.sep
  settings.influence=influencePercent(settings.influence)/10
  const ref=settings.composeInfluence={...influenceDefaults,...settings.composeInfluence}
  ref.influence=influencePercent(ref.influence)/10
  if(ref.mode!=='style')ref.mode='legacy'
  if(settings.coverInfluenceMode!=='style')settings.coverInfluenceMode='legacy'
  if(settings.coverMethod!=='ace')settings.coverMethod='studio'
  if(!sheetModels.some(([id])=>id===settings.sheetModel))settings.sheetModel='sheetsage2'
  const fidelity=settings.coverAbcFidelity
  settings.coverAbcFidelity=Number.isFinite(fidelity)&&fidelity>=1&&fidelity<=3?Math.round(fidelity*10)/10:1
  for(const options of [settings,ref]){
    if(!stylePlacements.some(([id])=>id===options.stylePlacement))options.stylePlacement='slot'
    options.styleAuto=options.styleAuto!==false
    if(!Number.isFinite(options.styleStart)||options.styleStart<0)options.styleStart=0
  }
  if(values.composeScore==null)settings.composeScore=values.autoABC===true?'auto':'none'
  if(settings.mode==='midi')settings.mode='cover'
  delete settings.autoABC
  delete settings.rollBindings
  delete settings.rollChanges
  // Older releases stored a synthesized copy of the ABC in the MIDI slot.
  // Keep old hand edits as independent MIDI, discard only unedited copies.
  if(settings.pianoOrigin==='Partition ABC'&&settings.pianoEdited===false){
    for(const key of ['parts','midiTempoMap','staffMeter','pianoOrigin','pianoEngine'])delete settings[key]
    settings.staffView='abc'
  }
  delete settings.denoise
  delete settings.denoiseVersion
  delete settings.command
  delete settings._once
  delete settings.resultRequest
  delete settings.editAsr
  delete settings.editAsrLanguage
  // Read old workflows without propagating the retired vocal guide controls.
  for(const key of ['guideRequest','vBreaths','vAlign','vStyle','vRange','vLow','vHigh','vExpression','vDensity','vHarmony','vSeed','vStart','vEnd','vLang','vFresh'])delete settings[key]
  delete settings.spinId
  delete settings.editorRequest
  delete settings.composeRequest
  delete settings.retakeMaster
  delete settings.actionSource
  delete settings.partitionMaster
  delete settings.musicMotifs
  delete settings.refresh
  for(const mode of renderModes){
    const solver=mode+'Solver',steps=mode+'Steps',filter=mode+'Hissy',amount=mode+'HissyPercent'
    if(!renderSolvers.some(([id])=>id===settings[solver]))settings[solver]='midpoint'
    if(!validSteps(settings[steps]))settings[steps]=defaultSteps(settings[solver])
    settings[filter]=settings[filter]===true
    if(!validSteps(settings[amount]))settings[amount]=100
  }
  if(!seedModes.some(([id])=>id===settings.seedMode))settings.seedMode='fixed'
  if(settings.flashEdit!=='insert'&&Number.isFinite(settings.cut))settings.cut=gridTime(settings.cut)
  if(typeof settings.abc==='string')settings.abc=scoreLF(settings.abc)
  return settings
}

// The workflow is portable. A per-project browser copy also covers a reload
// before SpaghUI has committed its debounced workflow edit.
const masterKey=project=>'spaghui.ace.mastering.v1.'+project
function recoverMastering(config){
  try{
    const cached=JSON.parse(localStorage.getItem(masterKey(config.project)))
    if(cached?.version===1&&cached.savedAt>(config.masteringState?.savedAt??0))config.masteringState=cached
  }catch{} // Storage may be disabled. Project JSON works independently.
}
function saveMastering(config,values,commitNow){
  const previous=config.masteringState
  const snapshot=config.masteringState={...values,version:1,savedAt:Date.now()}
  // An explicit preset action must reach the workflow before we cache it.
  if(commitNow){
    try{commitNow()}
    catch(error){config.masteringState=previous;throw error}
  }
  try{localStorage.setItem(masterKey(config.project),JSON.stringify(snapshot))}catch{}
}

export function mountStudio(host,api,identity={}){
  let disposed=false,pending,refreshId=0,readingSource=0
  // Only a synchronous rebuild of the same card (including undo/redo)
  // reuses this identity. A fresh page still reads the latest file metadata.
  const remount=identity.mounted===true
  identity.mounted=true
  const lifetime=new AbortController()
  const root=host.attachShadow({mode:'open'})
  const params=api.getParams()
  let initial={}
  try{initial=JSON.parse(params.studio)}catch{}
  let c=studioSettings({...initial,...params})
  delete c.studio
  const freshProject=!/^[a-f0-9]{32}$/.test(c.project)
  let restoredEmpty=freshProject&&Boolean(identity.initial)
  if(freshProject)c.project=identity.initial??=uid()
  // A remount for Undo/Redo must honour the explicit graph snapshot.
  if(identity.masteringProject!==c.project)recoverMastering(c)
  identity.masteringProject=c.project
  // Workflows saved before DEV2g stored the French tab label.
  if(c.tab==='Prises')c.tab='Historique'
  let tab=Math.max(0,tabs.indexOf(c.tab)),state={takes:[],tools:{},models:[]},items=[],timer,stamp='',last='',editWave=null
  let historyScroll=0,historyProject=c.project
  let spin=null,spinToken=0,pendingEditor=null,editorRevision=0
  let composeRequest=null,resultRequest=null,selectionRevision=0,loadRevision=0,wordsRevision=0
  let importRevision=0
  const base=(project=c.project)=>'/ace-flash-v1/'+project
  const file=key=>base()+'/file/'+key
  const $=s=>root.querySelector(s)
  root.innerHTML=`<link rel="stylesheet" href="${new URL('./style.css',import.meta.url)}">
    <style>
      #historyFrame{display:block!important;box-sizing:border-box;flex:0 0 auto!important;
        min-width:0!important;min-height:0!important;max-height:600px!important;
        max-height:min(65vh,600px)!important;overflow:hidden!important}
      #historyFrame[data-long="true"]{height:600px!important;height:min(65vh,600px)!important;
        contain:layout size}
      #historyList{display:block!important;box-sizing:border-box;width:100%!important;
        min-width:0!important;min-height:0!important;max-height:600px!important;
        max-height:min(65vh,600px)!important;overflow-y:auto!important;overflow-x:hidden!important;
        overscroll-behavior:contain;scrollbar-width:auto!important;scrollbar-color:#7793ad #142031;
        scrollbar-gutter:stable;padding-right:6px}
      #historyFrame[data-long="true"] #historyList{height:100%!important;overflow-y:scroll!important}
      #historyList::-webkit-scrollbar{display:block!important;width:13px}
      #historyList::-webkit-scrollbar-track{background:#142031;border-radius:6px}
      #historyList::-webkit-scrollbar-thumb{background:#7793ad;border:2px solid #142031;border-radius:7px}
      #historyList::-webkit-scrollbar-thumb:hover{background:#83e1c7}
    </style><div class="studio">
    <nav aria-label="Modes du studio">${tabBar}</nav>
    <header>
      <label>Morceau<select id="song"></select></label>
      ${act('import','＋ Audio')}${act('lastCover','Dernier cover')}
      <label>Piste active<select id="src"></select></label>
      <span id="stemButtons"></span>
      <label>Nom de la génération<input id="title" placeholder="Facultatif" maxlength="95"></label>
      <button id="loraToggle" data-act="loras" aria-expanded="false" aria-controls="loraBar">LoRA ▾</button>
    </header>
    <div id="loraBar" hidden>
      <div id="loraFields"></div>
      <div class="row"><small id="loraHint"></small>${act('reloadLoRA','↻ Actualiser')}${act('resetLoRA','Retirer les LoRA')}</div>
    </div>
    <main></main>
    <footer><audio id="player" aria-label="Piste active" controls preload="metadata"></audio>
    <button id="stopSpin" data-act="stopSpin" hidden>■ Arrêter Spin</button>
    <div id="status" role="status"></div>
    <button data-act="forgetRun" id="forgetRun" hidden title="Ne modifie pas la file de SpaghUI">Cesser d’attendre</button></footer>
    <input type="file" hidden id="upload"></div>`
  const studio=$('.studio'),player=$('#player'),main=$('main')
  const tabButtons=Array.from($('nav').children)
  // Show Composer before Cover while keeping the original tab IDs for actions and saved workflows.
  tabButtons[0].before(tabButtons[1])
  const notify=(x,bad=false)=>{$('#status').textContent=x;$('#status').classList.toggle('bad',bad)}
  const protect=fn=>async(...args)=>{try{return await fn(...args)}catch(e){notify(e.message||e,true)}}
  const request=async(url,body,signal=lifetime.signal)=>{
    const res=await fetch(url,{signal,...(body?{method:'POST',body}:{cache:'no-store'})})
    if(!res.ok)throw Error((await res.json().catch(()=>({}))).error||res.statusText)
    return res
  }
  const sync=()=>{
    if(!pending||disposed)return
    try{commit()}catch(e){notify(e.message,true)}
  }
  const changed=(delay=0)=>{
    if(disposed)return
    clearTimeout(pending)
    // Commit a song selection and its imported text as one undo step.
    // Explicit graph dispatch and disposal can still flush immediately.
    pending=setTimeout(()=>{
      if(!readingSource||tab!==3||c.editFamily!=='flash')sync()
    },delay)
  }
  function cleanRows(rows){
    return rows.filter(r=>r?.src!=='')
  }
  function checkText(data){
    const tooLong=s=>typeof s==='string'&&s.length>65536&&Array.from(s).length>65536
    if(tooLong(data.prompt)||tooLong(data.lyrics))
      throw Error('Style et paroles sont limités à 65 536 caractères chacun.')
    if((data.abc?.length||0)>262144)throw Error('Partition trop longue pour l’entrée ABC.')
    if(data.parts!=null&&midiSize(data.parts,data.midiTempoMap)>360000)
      throw Error('Fichier MIDI trop grand pour les paramètres du node.')
  }
  let submission=null
  function submit(changes={},nextMode=c.mode){
    if(!state.session)throw Error('Attends le chargement du Studio et réessaie.')
    const mode=changes.mode||nextMode
    if(tab===1&&['compose','score','plan'].includes(mode)&&$('[data-key="timesignature"]')?.value==='custom'){
      const value=String(c.timesignature||'').trim()
      if(!/^0?[1-9]\d?\s*\/\s*(?:1|2|4|8|16)$/.test(value)||Number(value.split('/')[0])>99)
        throw Error('Indique une signature de 1 à 99 temps sur 1, 2, 4, 8 ou 16. Exemple : 11/8.')
    }
    if((mode==='retake'&&!((changes.flashEdit??c.flashEdit)==='insert'&&nativeSong())&&!validSteps(c.editSteps))||(renderModes.includes(mode)&&!validSteps(c[mode+'Steps'])))
      throw Error('Choisis un nombre entier de pas DiT de 1 à 100.')
    api.checkDispatch?.(changes.spinId?spin:null)
    const event={session:state.session,id:uid(),changes}
    // One graph revision per dispatch. The queue consumes the command once.
    // Never call setParams again just to clear it while the graph is running.
    const previous=c.mode
    let committed=false
    try{
      c.mode=nextMode
      commit(JSON.stringify(event))
      committed=true
      if(!api.runWorkflow())throw Error('Rouvre le workflow du studio.')
    }catch(error){
      c.mode=previous
      if(committed)commit()
      throw error
    }
    submission={id:event.id,session:event.session,at:performance.now(),changes,mode}
    $('#forgetRun').hidden=true
    notify('Demande de lancement · en attente du démarrage dans SpaghUI…')
  }
  function forgetRun(){
    const job=submission
    submission=null
    $('#forgetRun').hidden=true
    if(!job)return
    if(pendingEditor&&[job.changes.editorRequest,job.changes.composeRequest].includes(pendingEditor.id))pendingEditor=null
    if(job.changes.composeRequest&&composeRequest?.id===job.changes.composeRequest)composeRequest=null
    if(job.changes.resultRequest&&resultRequest?.id===job.changes.resultRequest)resultRequest=null
    if(spin&&job.changes.spinId===spinToken){
      spin=null
      $('#stopSpin').hidden=true
      const btn=$('[data-act="spin"]')
      if(btn)btn.textContent='↻ Spin'
    }
  }
  const musicRender=mode=>mode==='compose'||mode==='cover'
  const generationDone=detail=>'Génération terminée.'+(detail?' '+detail:'')
  function followRun(job,data){
    if(!job||submission!==job)return
    if(job.session!==data.session||data.launch?.phase==='failed'){
      forgetRun()
      notify(data.launch?.message||'Session du Studio interrompue. Vérifie la file SpaghUI.',true)
    }else if(data.launch?.phase==='completed'){
      submission=null
      $('#forgetRun').hidden=true
      if(musicRender(job.mode))
        notify(generationDone(job.scoreMessage))
      else notify(data.status||'Traitement terminé.')
    }else if(data.launch?.phase==='started'){
      job.started=true
      $('#forgetRun').hidden=true
      notify(data.status||'Traitement en cours…')
    }else if(!job.started&&!job.warned&&performance.now()-job.at>=10000){
      job.warned=true
      $('#forgetRun').hidden=false
      notify('Démarrage non confirmé. Vérifie la file ou le message d’erreur de SpaghUI.',true)
    }
  }
  const commit=(command='')=>{
    clearTimeout(pending);pending=null
    if(disposed)return
    const {prompt,lyrics,abc,seed,...rest}=c
    checkText(c)
    const studio=JSON.stringify({...rest,rows:cleanRows(c.rows),tab:tabs[tab],seedLinked:linked('seed'),seedBase:Number(seed)})
    if(studio.length>524288||command.length>524288)throw Error('Réglages trop volumineux pour SpaghUI. Réduis le MIDI ou le plan.')
    if(!api.setParams({prompt:prompt||'',lyrics:lyrics||'',abc:abc||'',seed:Number(seed),studio,command}))throw Error('Ce node a été retiré du workflow.')
    restoredEmpty=false
  }
  const refSettings=(composer=tab===1)=>composer?c.composeInfluence:c
  // Cover's "mode" is the operation sent to the queue. Never replace it with "style".
  const usesStyle=(composer=tab===1)=>(composer?c.composeInfluence.mode:c.coverInfluenceMode)==='style'
  const fieldState=k=>(k.startsWith('influence')||tab===1&&styleFields.includes(k))?refSettings():c
  const linked=k=>['audio','prompt','lyrics','abc','seed'].includes(k)&&api.isConnected(k)
  const field=(k,label,type='text',extra='')=>`<label>${label}${linked(k)?' · entrée connectée':''}<input data-key="${k}" type="${type}" value="${esc(fieldState(k)[k])}" ${linked(k)?'disabled':''} ${extra}></label>`
  const num=(k,l,min,max,step=1)=>field(k,l,'number',`min="${min}" max="${max}" step="${step}"`)
  const area=(k,l,n=4)=>`<label>${l}${linked(k)?' · entrée connectée':''}<textarea rows="${n}" data-key="${k}" class="${['abc','plan'].includes(k)?'code':''}" ${linked(k)?'disabled':''}>${esc(c[k])}</textarea></label>`
  const box=(k,l)=>`<label class="check"><input type="checkbox" data-key="${k}" ${fieldState(k)[k]?'checked':''}>${l}</label>`
  const select=(k,l,pairs)=>`<label>${l}<select data-key="${k}">${pairs.map(([v,n])=>option(v,n,fieldState(k)[k]||'')).join('')}</select></label>`
  let loraFiles=null,scanning=false
  const slots=[['loraLM','LoRA LM · arrangement et chant'],['loraDiT','LoRA DiT · timbre et son']]
  function loraStatus(){
    const active=slots.filter(([key])=>c[key]&&c[key+'Strength']>0)
    const toggle=$('#loraToggle'),open=!$('#loraBar').hidden
    toggle.textContent='LoRA'+(active.length?' · '+active.map(([key])=>key.slice(4)).join(' + '):'')+(open?' ▴':' ▾')
    toggle.setAttribute('aria-expanded',String(open))
    toggle.title=active.map(([key])=>key.slice(4)+' · '+c[key]+' × '+c[key+'Strength']).join(' / ')||'Choisir un LoRA ACE Music Flash'
    $('#loraHint').textContent=scanning?'Recherche des LoRA…':'ACE Music Flash · .safetensors dans models/loras ou le dossier LoRA configuré. Force 0 = désactivé.'
    $('[data-act="reloadLoRA"]').disabled=scanning
    $('[data-act="resetLoRA"]').disabled=!slots.some(([key])=>c[key])
    for(const [key] of slots){
      const input=$('#loraFields [data-key="'+key+'Strength"]')
      if(input)input.disabled=!c[key]
    }
  }
  function drawLoras(){
    if(!$('#loraBar').hidden){
      $('#loraFields').innerHTML=slots.map(([key,title])=>{
        const choices=[['','Aucun'],...(loraFiles||[]).map(name=>[name,name])]
        if(c[key]&&!loraFiles?.includes(c[key]))choices.push([c[key],c[key]+(loraFiles?' · absent':'')])
        return row(select(key,title,choices),num(key+'Strength','Force',0,2,.05))
      }).join('')
    }
    loraStatus()
  }
  async function scanLoras(){
    if(scanning)return
    scanning=true;loraStatus()
    try{
      const data=await (await request(base()+'/loras')).json()
      loraFiles=data.loras
    }finally{
      scanning=false
      if(!disposed)drawLoras()
    }
  }
  const autoTools={asr:'qwen3-asr-small',midi:'dettato',svc:'soulx-svc',svs:'soulx-svs'}
  const tools=(k,l)=>{
    const local=state.tools[k]||[]
    const available=Object.entries(state.available||{}).filter(([id,data])=>data.kind===k&&!local.includes(id))
    const fmt=n=>n>1e9?(n/1e9).toFixed(2)+' Go':Math.ceil(n/1e6)+' Mo'
    const items=[...local.map(id=>[id,' · présent']),
      ...available.map(([id,data])=>[id,' · ↓ '+fmt(data.size)])]
    if(k!=='sep')return select(k,l,[['','Auto · '+autoTools[k]],...items.map(([id,status])=>[id,id+status])])
    // Keep an explicit empty ID for HDemucs, including before the catalog arrives.
    items.unshift(['',''])
    if(!items.some(([id])=>id===c.sep))items.push([c.sep,state.available?' · absent':''])
    const choices=items.filter(([id])=>!retiredSeparator(id)).map(separatorChoice)
    const tip=choices.find(([id])=>id===c.sep)[2]
    return `<label>${l}<select data-key="sep" title="${esc(tip)}">${choices.map(([id,name,title])=>option(id,name,c.sep,title)).join('')}</select></label>`
  }
  const model=()=>{
    const location=name=>state.shared?.includes(name)?'partagé':'local'
    const auto=state.models.find(n=>n.toLowerCase().includes('int8'))||state.models[0]
    const choices=[['','Auto · '+(auto?auto+' · '+location(auto):'INT8 ConvRot ↓ 6,92 Go')]]
    const known=new Set()
    for(const [id,title] of [['int8','INT8 ConvRot'],['bf16','BF16']]){
      const installed=state.models.find(n=>n.toLowerCase()===state.flash?.[id]?.toLowerCase())
      if(installed)known.add(installed)
      choices.push([id,title+(installed?' · '+location(installed):id==='int8'?' ↓ 6,92 Go':' ↓ 10,65 Go')])
    }
    for(const name of state.models){
      if(!known.has(name)||c.model===name)choices.push([name,name+' · '+location(name)])
    }
    if(c.model&&!choices.some(([v])=>v===c.model))choices.push([c.model,c.model+' · absent'])
    return select('model','Checkpoint Flash',choices)
  }
  const row=(...fields)=>'<div class="row">'+fields.join('')+'</div>'
  const sec=(...fields)=>'<section>'+fields.join('')+'</section>'
  const grid=(...fields)=>'<div class="grid">'+fields.join('')+'</div>'
  const txt=t=>'<p>'+t+'</p>'
  const h=t=>'<h3>'+t+'</h3>'
  const composerIcons={
    song:'M9 18V6l12-3v12M9 10l12-3M9 18a3 2.5 0 1 1-6 0 3 2.5 0 1 1 6 0M21 15a3 2.5 0 1 1-6 0 3 2.5 0 1 1 6 0',
    direction:'M3 5h4m4 0h10M3 12h10m4 0h4M3 19h4m4 0h10M7 5a2 2 0 1 0 4 0 2 2 0 1 0-4 0M13 12a2 2 0 1 0 4 0 2 2 0 1 0-4 0M7 19a2 2 0 1 0 4 0 2 2 0 1 0-4 0',
    guide:'M2 10v4m4-8v12m4-15v18m4-13v8m4-11v14m4-9v4',
    result:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M10 8l6 4-6 4z'
  }
  const composerLabel=(part,title)=>'<span class="composerLabel"><svg aria-hidden="true" viewBox="0 0 24 24"><path d="'+composerIcons[part]+'"/></svg>'+title+'</span>'
  const composerSection=(part,title,...fields)=>'<section class="composerFrame" data-part="'+part+'">'+
    h(composerLabel(part,title))+fields.join('')+'</section>'
  const coverIcons={
    source:studioTabs[0][2],
    arrangement:composerIcons.direction,
    generation:'M13.5 2 4 14h7l-.5 8L20 10h-7z',
    guide:composerIcons.guide,
    result:composerIcons.result
  }
  const coverLabel=(part,title)=>'<span class="coverLabel"><svg aria-hidden="true" viewBox="0 0 24 24"><path d="'+coverIcons[part]+'"/></svg>'+title+'</span>'
  const coverSection=(part,title,...fields)=>'<section class="coverFrame" data-part="'+part+'">'+
    h(coverLabel(part,title))+fields.join('')+'</section>'
  const partitionIcons={
    abc:'M5 2h10l5 5v15H5a1 1 0 0 1-1-1V3a1 1 0 0 1 1-1ZM14 2v6h6M10 12l-3 3 3 3M14 12l3 3-3 3',
    plan:'M9 5h12M9 12h12M9 19h12M3 4h2v2H3zM3 11h2v2H3zM3 18h2v2H3z',
    staff:'M2 5h9M2 10h9M2 15h5M2 20h5M16 17V3c0 4 5 3 5 8M16 17a3.5 2.8 0 1 1-7 0 3.5 2.8 0 1 1 7 0',
    roll:'M4 4h16a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2ZM7 4v9h3V4m4 0v9h3V4M8.5 13v7m7-7v7'
  }
  const partitionSection=(part,title,controls,...fields)=>{
    const heading='<h3 class="partitionLabel"><svg aria-hidden="true" viewBox="0 0 24 24"><path d="'+partitionIcons[part]+'"/></svg>'+title+'</h3>'
    return '<section class="partitionFrame" data-part="'+part+'">'+
      (controls?row(heading,controls):heading)+fields.join('')+'</section>'
  }
  const partitionEditor=(part,title,editor,...actions)=>partitionSection(part,title,'',editor,
    '<div class="partitionActions">'+actions.join('')+'</div>')
  function renderControls(mode){
    const target=mode==='cover'?'du cover':'de la composition'
    const filter=mode+'Hissy',amount=mode+'HissyPercent'
    return row(select(mode+'Solver','Solveur '+target,renderSolvers),num(mode+'Steps','Pas DiT',1,100))+
      row(box(filter,'Hissyfilter · réduire le souffle'),
        '<label class="amount">Intensité<input type="range" min="1" max="100" step="1" data-key="'+amount+'" value="'+c[amount]+'" '+(c[filter]?'':'disabled')+'><output>'+c[amount]+' %</output></label>')+
      txt('Écoute et export '+target+(mode==='compose'?' · débruitage automatique 3 dB':'')+' · cible −16 LUFS · limiteur doux ×4 · WAV 24 bits')
  }
  // Keep the original file keys in saved workflows, even for separate jobs.
  const isStem=k=>k?.includes('/s_')&&k.endsWith('.wav')
  const hasMaster=t=>t?.files.includes('master.wav')
  const master=t=>t.id+'/master.wav'
  const isVariationRaw=(t,name)=>t.flashEdit==='vary'&&name==='raw.wav'
  const kind=t=>t?.originMode||t?.resumeKind||(t?.composeBatch?'compose':t?.coverBatch?'cover':t?.mode)
  const takeOf=k=>state.takes.find(t=>t.id===k?.split('/')[0])
  const latestCover=()=>state.takes.find(t=>kind(t)==='cover'&&!t.pending&&hasMaster(t))
  const owner=new Map(),songs=new Map()
  function indexSongs(){
    owner.clear();songs.clear()
    const files=new Set(items.map(([k])=>k))
    const takes=new Map(state.takes.map(t=>[t.id,t]))
    for(const [key] of items){
      let k=key
      const seen=new Set()
      while(isStem(k)&&!seen.has(k)){
        seen.add(k)
        const t=takes.get(k.split('/')[0])
        if(hasMaster(t)){k=master(t);break}
        if(!files.has(t?.parent))break
        k=t.parent
      }
      owner.set(key,k)
    }
    for(const [key,label] of items)if(owner.get(key)===key){
      const t=takes.get(key.split('/')[0])
      const name=kind(t)==='cover'&&!/^cover( |$)/i.test(t.title)?'Cover · '+t.title:t.title
      songs.set(key,hasMaster(t)&&key===master(t)?name+' · '+t.id.slice(0,5):label)
    }
  }
  const whole=()=>owner.get(c.src)
  const srcList=()=>[['','Sélectionner un audio'],...items]
  const stemsOf=song=>items.filter(([k])=>song&&k!==song&&owner.get(k)===song)
  function drawSource(){
    const song=whole(),stems=stemsOf(song)
    $('#song').innerHTML=option('','Aucun morceau',song)+Array.from(songs,([k,n])=>option(k,n,song)).join('')
    const label=song?.endsWith('/master.wav')?'Morceau entier':song?.endsWith('/preview.wav')?'Aperçu':'Audio'
    const multi=new Set(stems.map(([k])=>k.split('/')[0])).size>1
    $('#src').innerHTML=song?option(song,label,c.src)+stems.map(([k])=>option(k,short(k.split('/')[1])+(multi?' · '+k.slice(0,5):''),c.src)).join(''):option('','—','')
    $('#src').disabled=!stems.length
    $('[data-act="lastCover"]').disabled=!latestCover()
    $('#stemButtons').innerHTML=[
      isStem(c.src)?act('deleteStem','Supprimer la piste','danger'):'',
      stems.length&&(!isStem(c.src)||stems.length>1)?act('deleteStems',stems.length===1?'Supprimer la piste séparée':'Supprimer les '+stems.length+' pistes','danger'):''
    ].join('')
  }
  function selectAudio(k){
    if(!items.some(([key])=>key===k))throw Error('Audio introuvable. Actualise l’historique.')
    choose(k)
  }
  function useReference(k){
    selectAudio(k)
    c.scoreSource='audio';c.mode='cover';tab=0
    notify(api.isConnected('audio')?'Le câble Source est prioritaire. Débranche-le pour utiliser ce fichier.':'Référence du cover · '+songs.get(whole())+' · style et paroles conservés.')
  }
  const source=()=>state.takes.find(t=>t.id===c.src?.split('/')[0])
  const alt=()=>select('alt','Seconde génération',srcList())
  const seedModeForTab=()=>tab===0?'cover':tab===3?'retake':'compose'
  const seedForTab=()=>{
    const mode=seedModeForTab()
    const matches=t=>kind(t)===mode&&Number.isSafeInteger(t.seed)
    const active=matches(state.activeSeed)?state.activeSeed:null
    const last=state.takes.find(t=>matches(t)&&!t.pending)
    return {active,last,value:active?.seed??last?.seed??c.seed}
  }
  function updateLiveSeed(){
    const input=$('#liveSeed')
    if(!input)return
    const {active,last,value}=seedForTab()
    const label=active?'Seed en cours':last?'Dernière seed':'Seed'
    if(input.value!==String(value))input.value=String(value)
    $('#liveSeedLabel').textContent=label
  }
  const paramsUI=(duration=true)=>{
    const size=row(duration?num('duration','Durée en secondes',0,600,.04):'',num('batch','Nombre de générations',1,8))
    const {last}=seedForTab()
    const live='<label><span id="liveSeedLabel">Seed</span><input id="liveSeed" data-key="seed" readonly inputmode="numeric"></label>'
    if(linked('seed'))return size+row(live,txt('Entrée Seed connectée'))
    const random=c.seedMode==='randomize'
    const seed=random?live:num('seed',c.seedMode==='fixed'?'Seed':'Seed de départ',0,Number.MAX_SAFE_INTEGER)
    return size+row(seed,select('seedMode','Mode de seed',seedModes),
      '<button data-act="seed" title="Tirer une seed et passer en mode fixe" aria-label="Tirer une seed fixe">↻</button>')+
      (!random&&last?row('<small>Dernière seed · '+last.seed+'</small>',act('useSeed:'+last.seed,'Reprendre')):'')
  }
  const lyrics=()=>area('lyrics','Paroles structurées',6)+row(box('instrumental','Instrumental'),act('verse','＋ Couplets'),act('chorus','＋ Refrain'))
  function validateABC(text){
    if(!text?.trim())throw Error('Importe une partition ABC ou colle-la dans l’onglet Partition.')
    if(text.length>262144)throw Error('Partition trop longue pour l’entrée ABC (262 144 caractères maximum).')
    if(!flashScore(text))throw Error(abcFormatError)
  }
  function ensureGuide(){
    if(linked('abc'))return
    if(midiView())throw Error('Reviens à « Partition ABC » pour utiliser le guide Flash. Les pistes MIDI restent séparées.')
    validateABC(c.abc)
  }
  function guideControls(){
    const label=$('#guideStatus')
    if(!label)return
    const wired=linked('abc'),midi=midiView(),ok=wired||(!midi&&flashScore(c.abc))
    label.textContent=wired?'Le Studio vérifiera le format Flash de l’entrée ABC au lancement.':
      midi?(hasABC()?'MIDI indépendant. Clique sur « Partition ABC » pour retrouver le guide Flash.':'MIDI indépendant. Génère ou importe une partition Flash pour le rendu.'):
      ok?'ABC Flash · Chaque correction du piano roll met à jour la portée correspondante.':
      flashScore(c.abc,true)?'Mélodie seule · écoute et export. Pour le rendu, transcris les deux voix Vocal et Ins.':
      hasABC()?abcFormatError:'Génère ou importe un ABC Flash avec les voix Vocal et Ins.'
    for(const id of ['useABC','useCompose']){
      const button=$('[data-act="'+id+'"]')
      button.disabled=!ok
      button.title=ok?'':label.textContent
    }
  }
  const checkedABC=(text,melody=false)=>{
    const score=scoreLF(text).replace(/^\uFEFF/,'')
    if(!melody||!flashScore(score,true))validateABC(score)
    return score
  }
  function checkComposeScore(){
    if(c.composeScore==='abc')ensureGuide()
  }
  function useInComposer(){
    ensureGuide()
    c.composeScore='abc';c.mode='compose';tab=1
    notify(linked('abc')?'Composer utilisera l’entrée ABC connectée.':'Composer utilisera la partition de l’éditeur.')
  }
  function composeScoreUI(){
    const wired=linked('abc')
    const choices=composeScores.map(([key,label])=>[key,wired&&key==='abc'?'Entrée ABC connectée':label])
    const score=c.abc||''
    const title=score.match(/^T:[ \t]*(.+)$/m)?.[1]?.trim()
    const info=wired?'Le graphe fournit la partition au lancement.':score.trim()?
      (title?esc(title.slice(0,70))+' · ':'')+score.length+' caractères · durée réglée dans Composer.':
      'Importe un fichier ABC ou colle le texte dans Partition.'
    return row(select('composeScore','Partition',choices),wired?'':act('importCompose','Importer ABC'),
      c.composeScore==='abc'&&!wired?act('viewCompose',score.trim()?'Voir la partition':'Ouvrir l’éditeur'):'')+
      (c.composeScore==='none'?txt('Sans partition, Flash utilise seulement le nombre de temps. Choisis « Automatique » pour distinguer 6/4 et 6/8.'):txt(c.composeScore==='abc'?info:wired?
        'Flash crée la partition. L’entrée ABC connectée reste prioritaire dans l’éditeur.':
        'Le nouvel ABC met à jour la partition et le piano roll en arrière-plan.'))
  }
  const scoreMode=()=>(c.src||linked('audio'))?'partition':'score'
  function openPartition(){
    tab=2
    c.mode=scoreMode()
  }
  const scoreTools=()=>row(act('importABC','Importer ABC'),act('abc','Exporter ABC'),act('xml','MusicXML'))
  const scoreSelect=()=>row(
    select('coverMethod','Méthode de reprise',[['studio','Studio'],['ace','Reprise · ACE Music 0.4.3']]),
    select('scoreSource','Guide du cover',[['audio',c.coverMethod==='ace'?'ABC auto · source A':'Audio → ABC'],['abc',linked('abc')?'Entrée ABC connectée':'Partition ABC éditée']]))
  const sheetSelect=()=>select('sheetModel','Transcription audio → ABC',sheetModels)
  function sheetHint(){
    const cover=tab===0,standard=c.sheetModel==='sheetsage2'
    const detail=c.sheetModel==='refined_beats_melody'?'HeadBeats recale les mesures, HeadMelody relève les notes (expérimental). ':
      c.sheetModel==='refined_beats'?'HeadBeats recale les mesures en gardant les notes de Refined. ':''
    const usage=detail+(standard?'':'Modèles Refined téléchargés à la demande. ')+'Usage non commercial.'
    if(!cover&&scoreMode()==='score')return 'Sélectionne un morceau pour le transcrire. Sans audio, Flash crée la partition.'
    if(cover&&c.scoreSource==='abc'){
      const source=linked('abc')?'Le cover utilise l’entrée ABC connectée.':
        c.abc?'ABC chargé · '+c.abc.length+' caractères.':'Colle ou importe la partition dans l’onglet Partition.'
      return source+' Le moteur choisi sert uniquement à « Transcrire en ABC ». '+usage
    }
    if(standard&&(!cover||c.coverMethod==='ace'))return 'La partition du morceau ou sa transcription est réutilisée si disponible. Sinon, SheetSage2 analyse l’audio. '+usage
    if(cover&&c.coverMethod==='studio')return (standard?'SheetSage2':'Refined')+' analyse A à chaque lancement, une fois par lot. « Transcrire en ABC » ouvre la partition dans l’éditeur. '+usage
    return 'Refined utilise l’audio, même si le morceau contient une partition. '+usage
  }
  const fidelityLabel=value=>Number(value).toFixed(1).replace('.',',')
  const fidelityUI=()=>`<div class="amount abcFidelity">
    <label for="coverAbcFidelity">Fidélité à la partition ABC</label>
    <input id="coverAbcFidelity" type="range" min="1" max="3" step="0.1" data-key="coverAbcFidelity" value="${c.coverAbcFidelity}" aria-describedby="abcFidelityHelp">
    <output for="coverAbcFidelity">${fidelityLabel(c.coverAbcFidelity)}</output>
    <button type="button" data-act="resetAbcFidelity" title="Rétablir la fidélité à 1,0" aria-label="Rétablir la fidélité à 1,0">↺ 1,0</button>
    <small id="abcFidelityHelp">1,0 garde le rendu habituel. Au-delà, le guidage renforcé est expérimental et plus lent.</small>
  </div>`
  const download=(k,f='wav',label='↓')=>`<a class="btn" href="${esc(file(k))}?format=${f}" download="${esc(k.split('/')[0].slice(0,7)+'_'+k.split('/')[1].replace(/\.wav$/,'.'+f))}">${esc(label)}</a>`
  let clip,exporting=null,images=[]
  const previewNotes=midiPlayer(message=>{
    for(const status of root.querySelectorAll('.note-status'))status.textContent=message
  },base,uid(),lifetime.signal)
  async function playMidi(seconds=null){
    if(!roll)throw Error('Piano roll indisponible.')
    roll.cancelSeek()
    stop();player.pause()
    const editor=roll
    await previewNotes.play('',editor.data().parts,time=>{
      editor.playhead(time)
      followScore(time)
    },seconds)
  }
  const noteControls=(key,label)=>act(key,label)+act('silent','Stop')+'<small class="note-status" role="status"></small>'
  let scoreLayout=null,shownScore=null,scoreTimer,layoutRevision=0
  // One clock for internal playback, Web MIDI and the optional Windows output.
  // Never interrupt the audio if an imported score cannot supply timings.
  function followScore(time){
    if(!scoreLayout?.playhead)return
    try{scoreLayout.playhead(time)}
    catch(error){
      console.warn(error)
      scoreLayout.playhead=null
      notify('Suivi de la partition indisponible. La lecture continue.',true)
    }
  }
  function clearLayout(){
    layoutRevision++
    clearTimeout(scoreTimer)
    scoreLayout?.disconnect()
    scoreLayout=null
  }
  // The graph persists one editable MIDI buffer. Only explicit loads can
  // associate it with the current audio and guide. Never infer ownership
  // from the number of tracks, display labels or an old "edited" flag.
  const hasABC=()=>!linked('abc')&&!!c.abc?.trim()
  const guideId=src=>c.guideScope?.src===src?c.guideScope.id:''
  function setGuideScope(id='',src=c.src||''){
    // Loading a take starts a new undo history even for byte-identical ABC.
    abcState=null
    delete c.guideTake
    if(id)c.guideScope={src,id}
    else delete c.guideScope
  }
  const midiParent=t=>hasMaster(t)?master(t):t?.parent
  // A missing recording must never fall back to another song or a cable.
  function followRenderedMaster(key){
    const scope=c.guideScope
    if(!hasABC()||scope?.src!==key||!owner.has(scope?.master)||scope.master===key)return false
    scope.src=scope.master
    const link=c.pianoLink
    if(link?.kind==='take'&&link.src===scope.master&&link.project===c.project)link.guide=guideId(link.src)
    choose(scope.master)
    return true
  }
  function partitionAudio(){
    // A cover keeps its input selected. Its newly opened ABC belongs to the
    // rendered master until the user selects another song or a specific stem.
    const src=c.src||'',id=guideId(src)
    if(id&&hasABC()){
      const take=state.takes.find(t=>t.id===id)
      if(hasMaster(take)&&!take.pending)return master(take)
      if(c.guideScope.master)return c.guideScope.master
    }
    return src
  }
  function partitionLabel(){
    const key=partitionAudio()
    return esc(key?(items.find(([k])=>k===key)?.[1]||'WAV du guide indisponible'):
      linked('audio')?'Entrée Source du graphe':'Sélectionne un morceau')
  }
  function pianoLink(kind,src=c.src||'',take=''){
    return {project:c.project,src,guide:guideId(src),kind,take}
  }
  function currentBuffer(){
    const link=c.pianoLink,src=c.src||''
    if(!link||link.project!==c.project)return false
    if(link.kind==='take'||link.kind==='orphan'){
      const take=state.takes.find(t=>t.id===link.take)
      if(!hasMidi(take))return false
      const parent=midiParent(take)
      if(link.kind==='orphan')return !src&&!link.src&&!owner.has(parent)&&link.guide===guideId('')
      if(!owner.has(parent)||parent!==link.src||parent!==partitionAudio())return false
      return link.guide===guideId(parent)
    }
    if(link.src!==src||link.guide!==guideId(src))return false
    return link.kind==='import'||link.kind==='draft'
  }
  const explicitMidi=()=>currentBuffer()&&c.pianoLink.kind!=='draft'
  const trackCount=()=>explicitMidi()?c.parts?.filter(p=>p.notes.length).length||0:0
  const midiView=()=>explicitMidi()&&(!hasABC()||c.staffView==='midi')
  const storedNotes=()=>c.parts?.some(p=>p.notes?.length)
  const hiddenBuffer=()=>!currentBuffer()&&Boolean(c.pianoLink||storedNotes())
  // An exported copy of this guide already has its own ABC view. Check
  // actual notes too, so another recording with the same labels still opens.
  async function sameAsGuide(data){
    if(!hasABC()||!flashScore(c.abc)||!data.parts?.length||data.parts.length>2)return false
    const text=c.abc
    let original=abcState
    if(original?.score.text!==text){
      try{original=(await import('./abc-roll.js')).abcEditor(text,c.abcInstruments)}catch{return false}
    }
    const parts=original.parts.filter(p=>p.notes.length)
    if(staffMeter(data.meter).name!==staffMeter(original.staffMeter).name)return false
    const map=original.midiTempoMap.filter(([,us],i,m)=>!i||us!==m[i-1][1])
    if(data.tempoMap?.length!==map.length||map.some(([beat,us],i)=>
      us!==data.tempoMap[i][1]||Math.abs(beat-data.tempoMap[i][0])>1/960+1e-6))return false
    const order=(x,y)=>x[2]-y[2]||x[0]-y[0]||x[1]-y[1]||x[3]-y[3]
    return parts.length===data.parts.length&&parts.every((p,i)=>{
      const other=data.parts[i]
      if(p.name!==other.name||p.notes.length!==other.notes.length||
         (p.program??0)!==(other.program??0)||!!p.drums!==!!other.drums)return false
      const a=[...p.notes].sort(order),b=[...other.notes].sort(order)
      return a.every(([start,end,n,v=100],j)=>n===b[j][2]&&Math.max(1,Math.min(127,Math.trunc(v)))===b[j][3]&&Math.abs(start-b[j][0])<.003&&Math.abs(end-b[j][1])<.003)
    })
  }
  // Use the origin of the loaded tracks, never the currently selected engine.
  // DEV20 projects also carried this label, including after a hand edit.
  const dettatoRoll=()=>c.pianoEngine==='dettato'||/^dettato\b/i.test(c.pianoOrigin||'')
  async function showScore(preserve=false){
    const position=preserve?scoreLayout?.position?.():0
    clearLayout()
    const sheet=$('#sheet'),page=$('#page'),source=c.abc,revision=layoutRevision
    if(!sheet)return
    const midi=midiView(),count=trackCount(),available=hasABC()
    guideControls()
    $('#partitionAudio').innerHTML='Audio à transcrire · '+partitionLabel()
    const rescue=$('[data-act="saveStoredMidi"]')
    if(rescue)rescue.hidden=!(storedNotes()&&(hiddenBuffer()||available&&c.pianoLink?.kind==='draft'))
    const direct=available&&!midi
    if(direct&&!flashScore(source,true)){
      roll?.dispose();roll=null;abcState=null
      $('#roll').replaceChildren();page.replaceChildren();sheet.hidden=true
      $('#views').innerHTML=count?act('staff:midi','MIDI · '+count+' piste(s)'):''
      $('#rollTitle').textContent='Piano roll · ABC'
      $('#rollHint').textContent=abcFormatError
      $('#midiOrigin').textContent=''
      for(const id of ['hear','hearMidi','saveMidi'])$('[data-act="'+id+'"]').disabled=true
      return
    }
    if(direct&&abcState?.score.text!==source){
      const {abcEditor}=await import('./abc-roll.js')
      if(disposed||revision!==layoutRevision||source!==c.abc||!sheet.isConnected)return
      try{abcState=abcEditor(source,c.abcInstruments)}
      catch(error){abcState=null;notify('Piano roll ABC · '+error.message,true)}
    }
    bindRoll(direct)
    const button=$('[data-act="hear"]')
    button.disabled=!midi&&!available
    button.title=''
    button.textContent=midi?'Écouter les pistes':'Écouter les notes ABC'
    $('#views').innerHTML=(count?act('staff:midi','MIDI · '+count+' piste'+(count>1?'s':''),midi?'on':''):'')+
      (available?act('staff:abc','Partition ABC',midi?'':'on'):'')+
      (midi?'<small>Lecture simplifiée · '+staffMeter(c.staffMeter).name+' · double croche</small>':'')
    page.classList.toggle('seekable',!!roll)
    page.title=roll?'Clique sur une portée pour écouter le piano roll à cet endroit.':''
    page.replaceChildren()
    sheet.hidden=true
    shownScore=null
    if(!(midi?count:available))return
    const {default:abc}=await import('./abc.js')
    if(disposed||revision!==layoutRevision||!sheet.isConnected||source!==c.abc)return
    sheet.hidden=false
    sheet.classList.toggle('multi',midi)
    if(midi){
      scoreLayout=renderStaves(abc,sheet,page,{...roll.data(),meter:c.staffMeter,position},notify)
      return
    }
    let width=0,timeout,move
    let scroll=sheet.scrollTop/Math.max(1,sheet.scrollHeight-sheet.clientHeight)
    const rememberScroll=()=>{
      if(width===page.clientWidth)scroll=sheet.scrollTop/Math.max(1,sheet.scrollHeight-sheet.clientHeight)
    }
    // Measure the actual card in graph coordinates, independently of canvas zoom.
    function layout(){
      if(disposed||!sheet.isConnected||source!==c.abc)return
      const next=page.clientWidth
      if(!next||next===width)return
      const opts={responsive:'resize',selectTypes:[],staffwidth:next-30}
      let tunes
      try{
        tunes=abc.renderAbc(page,source,{...opts,wrap:{minSpacing:1.55,maxSpacing:2.6}})
      }catch{
        // Non-standard ABC can prevent automatic line breaks.
        tunes=abc.renderAbc(page,source,opts)
      }
      if(!tunes.length){sheet.hidden=true;throw Error('Partition illisible.')}
      move=abcCursor(sheet,page,tunes[0])
      width=next
      sheet.scrollTop=scroll*(sheet.scrollHeight-sheet.clientHeight)
      return tunes[0]
    }
    const tune=layout()
    if(!tune)return
    shownScore=source
    const resize=new ResizeObserver(()=>{
      clearTimeout(timeout)
      if(page.clientWidth!==width)timeout=setTimeout(protect(layout),180)
    })
    sheet.addEventListener('scroll',rememberScroll,{passive:true})
    resize.observe(page)
    scoreLayout={playhead:time=>move?.playhead(time),timeAtClick:e=>move?.timeAtClick(e),disconnect(){
      move?.playhead(null)
      clearTimeout(timeout)
      resize.disconnect()
      sheet.removeEventListener('scroll',rememberScroll)
    }}
    return {abc,tune}
  }
  function updateWords(){
    const el=$('#coverWords')
    if(!el)return
    const text=c.lyrics||''
    const lines=text.replace(/\[[^\]]*\]/g,'').split(/\r?\n/).filter(s=>s.trim()).length
    el.textContent=c.instrumental?'Instrumental activé · paroles ignorées.':linked('lyrics')?'Paroles fournies par le câble.':
      lines?lines+' ligne(s) de chant · '+(c.coverPlan?'plan de Composer':'nouveau plan à partir de la partition'):'Sans paroles · rendu instrumental.'
    el.classList.toggle('bad',!!lines&&!!c.instrumental)
  }
  const influenceKey=(composer=tab===1)=>{
    const ref=refSettings(composer)
    return ref.influenceSrc==='@source'?(composer||api.isConnected('audio')?'':c.src):ref.influenceSrc
  }
  let peaks=null,peaksKey='',paintRef=null
  function setInfluence(key,composer=tab===1){
    const ref=refSettings(composer)
    ref.influenceSrc=key;ref.influenceStart=0
    ref.styleStart=0
    if(!key)ref.influence=0
    else if(!ref.influence)ref.influence=5
    if(tab===(composer?1:0))c.mode=composer?'compose':'cover'
  }
  function influenceUI(){
    const ref=refSettings()
    const style=usesStyle()
    const percent=influencePercent(ref.influence)
    const choices=[['','Aucune référence']]
    if(tab===0||api.isConnected('audio'))choices.push(['@source',tab===1?'Entrée Source du graphe':'Utiliser le morceau source'])
    choices.push(...items)
    if(ref.influenceSrc&&!choices.some(([k])=>k===ref.influenceSrc))choices.push([ref.influenceSrc,'Fichier absent · à remplacer'])
    const label=(tab===1?composerLabel:coverLabel)('guide','Guidage audio')
    return (tab===1?'<section class="influence composerFrame">':'<section class="influence coverFrame">')+
      '<div>'+select(tab===1?'mode':'coverInfluenceMode',label,[['legacy','Influence B · Studio'],['style','Style · ACE Music 0.4.3']])+
      select('influenceSrc','Référence sonore',choices)+
      row(act('importInfluence','＋ Charger une référence'),act('clearInfluence','Retirer'))+'</div>'+
      '<div><canvas id="waveRef" width="1000" height="128" title="Clique pour choisir le début de l’extrait"></canvas>'+
      '<audio id="refPlayer" aria-label="Écouter la référence '+(style?'Style':'B')+'" controls preload="metadata"></audio></div>'+
      (style?'<div>'+select('stylePlacement','Placement du style dans le prompt',stylePlacements)+
      box('styleAuto','Auto · passage le plus fort')+field('styleStart','Début de l’extrait · s','number','min="0" step="0.01"')+'</div>':
      '<div><label class="amount">Influence<input type="range" min="0" max="100" step="1" data-key="influence" value="'+percent+'"><output>'+percent+' %</output></label>'+
      row(num('influenceStart','Début · s',0,599,.1),field('influenceSeconds','Extrait · s','number','min="1" step="0.1"'))+
      row(box('influenceFull','Morceau entier'),box('influenceNoVocals','Exclure le chant de B · HDemucs'))+
      box('influenceLyrics','Priorité aux paroles · expérimental')+'</div>')+
      '<small id="refInfo"></small></section>'
  }
  function infoRef(){
    const ref=refSettings()
    const info=$('#refInfo')
    if(!info)return
    if(usesStyle()){
      const start=$('[data-key="styleStart"]')
      start.disabled=ref.styleAuto
      start.placeholder=ref.styleAuto?'Automatique':''
      if(ref.styleAuto)start.value=''
      else if(root.activeElement!==start)start.value=ref.styleStart
      const preview=$('[data-key="preview"]')
      preview.disabled=!!ref.influenceSrc
      preview.checked=!preview.disabled&&!!c.preview
      $('#waveRef').title='Clique pour choisir manuellement le début de l’extrait Style'
      if(tab===0){
        info.textContent=ref.influenceSrc?
          'A guide l’arrangement. Style utilise 3 à 20 s du mix de B. Clique sur la forme d’onde pour choisir le début. L’aperçu de 10 s est indisponible avec Style.':
          'Choisis une référence sonore pour appliquer Style. Sans référence, le cover suit uniquement A.'
        return
      }
      info.textContent=ref.influenceSrc?
        'Mix complet · extrait de 3 à 20 s. Clique sur la forme d’onde pour choisir le début. Style s’applique au rendu complet avec « Composer ». Les boutons Plan et Partition restent indépendants.':
        'Sans référence, la composition reste libre. Choisis un morceau ou charge un fichier pour utiliser Style.'
      return
    }
    const full=!!ref.influenceFull
    for(const k of ['influenceStart','influenceSeconds']){
      const el=$('[data-key="'+k+'"]')
      if(el.disabled===full)continue
      el.disabled=full
      el.value=full?(k==='influenceStart'?0:''):ref[k]
      if(k==='influenceSeconds')el.placeholder=full?'Toute la durée':''
    }
    $('#waveRef').title=full?'Se déplacer dans la référence entière':'Clique pour choisir le début de l’extrait'
    const sung=!c.instrumental&&(linked('lyrics')||!!(c.lyrics||'').replace(/\[[^\]]*\]/g,'').trim())
    const protect=ref.influenceLyrics&&sung&&ref.influence>0
    info.textContent=!ref.influence?'0 % · Sans influence audio.':
      (tab===1?'B guide le son. Composer garde la main sur le plan, la partition et la durée. ':full?'B est utilisé en entier. La durée du cover reste celle choisie dans Génération. ':
       'A donne la partition, B guide le son. Clique sur la forme d’onde de B pour choisir le début. ')+
      (protect?'Priorité aux paroles active · écarts de B limités · guidage double, plus lent.':
       'Guidage double · plus lent.')+
      (ref.influenceLyrics&&!protect?' La priorité nécessite des paroles et le mode Instrumental désactivé.':'')+
      ' Premier usage · 454 Mo.'+(ref.influenceNoVocals?' Le lecteur joue B avant séparation.':'')
  }
  function stopRef(){
    const audio=$('#refPlayer')
    if(audio){audio.pause();audio.removeAttribute('src');audio.load()}
    paintRef=null
  }
  async function showRef(){
    const ref=refSettings()
    const style=usesStyle()
    const key=influenceKey(),audio=$('#refPlayer'),el=$('#waveRef')
    const g=el.getContext('2d')
    infoRef()
    const label=text=>{g.fillStyle='#b8cfdb';g.font='26px system-ui';g.fillText(text,24,73)}
    if(!key||!owner.has(key)){
      audio.hidden=true
      label(ref.influenceSrc==='@source'&&api.isConnected('audio')?'Source du graphe · disponible au rendu':ref.influenceSrc?'Choisis un audio disponible':'Charge une référence ou choisis un morceau')
      return
    }
    audio.src=file(key)
    const start=()=>style?(ref.styleAuto?0:ref.styleStart):ref.influenceStart
    audio.onloadedmetadata=()=>{if((style?!ref.styleAuto:!ref.influenceFull)&&start()<audio.duration)audio.currentTime=start()}
    let length=0
    const drawPeaks=()=>{
      if(!el.isConnected||key!==peaksKey||!length)return
      const full=!style&&ref.influenceFull
      const x=full?0:start()/length*1000
      // The exact automatic range is computed from the samples, not the downsampled peaks.
      const end=style?(ref.styleAuto?0:start()+20):start()+ref.influenceSeconds
      const y=full?1000:end/length*1000
      g.clearRect(0,0,1000,128)
      g.fillStyle='rgba(131,225,199,.14)';g.fillRect(x,0,y-x,128)
      peaks.forEach((v,i)=>{g.fillStyle=i>=x&&i<y?'#8ce9cd':'#68829f';g.fillRect(i,64-v*60,1,1+v*120)})
      g.fillStyle='#ffdf95';g.fillRect(audio.currentTime/length*1000,0,3,128)
    }
    paintRef=drawPeaks
    audio.ontimeupdate=drawPeaks
    el.onclick=e=>{
      if(!length)return
      const b=el.getBoundingClientRect()
      if(style){
        if(!b.width||length<3)return
        ref.styleAuto=false
        ref.styleStart=Math.max(0,Math.min(Math.floor(length*100+1e-8)-300,Math.round((e.clientX-b.left)/b.width*length*100)))/100
        $('[data-key="styleAuto"]').checked=false
        c.mode=tab===1?'compose':'cover'
        infoRef();audio.currentTime=ref.styleStart;drawPeaks();changed()
        return
      }
      if(ref.influenceFull){
        if(b.width)audio.currentTime=length*Math.min(1,Math.max(0,(e.clientX-b.left)/b.width))
        drawPeaks();return
      }
      ref.influenceStart=Math.max(0,Math.min(Math.floor((length-1)*10)/10,Math.round((e.clientX-b.left)/b.width*length*10)/10))
      $('[data-key="influenceStart"]').value=ref.influenceStart
      c.mode=tab===1?'compose':'cover'
      audio.currentTime=ref.influenceStart;drawPeaks();changed()
    }
    try{
      if(peaksKey!==key||!peaks){
        const result=await (await request(file(key)+'?format=peaks')).json()
        if(!el.isConnected||influenceKey()!==key)return
        peaksKey=key;peaks=result.peaks;peaks.seconds=result.seconds
      }
      length=peaks.seconds;drawPeaks()
    }catch{if(el.isConnected)label('Forme d’onde indisponible')}
  }
  studio.addEventListener('play',e=>{
    if(e.target.tagName!=='AUDIO'||e.target.paused)return
    stop()
    previewNotes.stop()
    for(const el of studio.querySelectorAll('audio'))if(el!==e.target)el.pause()
  },true)
  const isComposition=t=>kind(t)==='compose'
  function recentResults(mode){
    const composing=mode==='compose'
    const batch=mode+'Batch',index=mode+'Index'
    const playable=t=>(composing?isComposition(t):kind(t)==='cover')&&
      (hasMaster(t)||t.files.includes('preview.wav'))
    const latest=state.takes.find(playable)
    if(!latest)return []
    // Older projects have no batch ID. Never guess from a title or a timestamp.
    if(!latest[batch])return [latest]
    return state.takes.filter(t=>t[batch]===latest[batch]&&playable(t))
      .sort((a,b)=>a[index]-b[index])
  }
  const midiCount=t=>Number.isSafeInteger(t.midiTracks)&&t.midiTracks>0?' · '+t.midiTracks+' piste'+(t.midiTracks===1?'':'s'):''
  const hasMidi=t=>t?.files.includes('score.mid')&&(!t.autoMidi||t.autoMidi==='done')
  function partitionShortcut(t,history=false){
    if(t.pending)return ''
    if(!hasMaster(t))return history&&hasMidi(t)?act('pianoTake:'+t.id,'Ouvrir MIDI'+midiCount(t)):''
    const score=history||linked('abc')?'':t.files.includes('score.abc')?act('score:'+t.id,'Ouvrir la partition'):act('run:partition:'+t.id,'Générer la partition')
    const saved=hasMidi(t)?t:state.takes.find(item=>item.parent===master(t)&&item.mode==='midi'&&hasMidi(item))
    return score+(saved?act('pianoTake:'+saved.id,'Ouvrir MIDI'+midiCount(saved)):act('run:midi:'+t.id,'Générer le MIDI multipiste'))
  }
  function outputUI(t){
    const key=t.id+(hasMaster(t)?'/master.wav':'/preview.wav')
    const count=t.composeCount||t.coverCount,index=t.composeIndex||t.coverIndex
    const kind=!hasMaster(t)?'Aperçu':isComposition(t)?
      (count>1?'Composition':'Dernière composition'):(count>1?'Cover':'Dernier cover')
    const title=kind+(count>1?' '+index+'/'+count:'')+(t.influenced&&!isComposition(t)?' A + B':'')
    const amount=t.influence>10?t.influence+' % (ancienne échelle)':influencePercent(t.influence)+' %'
    const placement=stylePlacements.find(([id])=>id===t.stylePlacement)
    const range=placement&&Number.isFinite(t.styleStart)&&Number.isFinite(t.styleEnd)?' · '+t.styleStart+'–'+t.styleEnd+' s':''
    const method=tab===0&&t.coverMethod==='ace'?'Reprise ACE 0.4.3 · ':''
    const info=method+(placement?'Style · '+placement[1]+range+' · ':t.influenced?'B '+amount+' · ':'')+t.id.slice(0,5)
    const seed=Number.isSafeInteger(t.seed)?'<span class="resultSeed">Seed '+t.seed+'</span>':''
    const heading=(tab===1?composerLabel:coverLabel)('result',esc(title))
    return (tab===1?'<div class="guidedResult composerFrame">':'<div class="guidedResult coverFrame">')+
      row(h(heading),seed,'<small>'+esc(info)+'</small>',partitionShortcut(t),t.files.some(f=>f.startsWith('s_'))?act('tracks:'+t.id,'Pistes'):'',download(key,'wav','↓ WAV'))+
      '<canvas class="resultWave" width="1000" height="156" title="Se déplacer dans le résultat"></canvas>'+
      '<audio id="result-'+esc(t.id)+'" controls preload="metadata" aria-label="'+esc(title)+'" data-file="'+esc(key)+'"></audio></div>'
  }
  function resultPlayers(){
    return Array.from(main.querySelectorAll('.guidedResult audio:not(#player)'))
  }
  function releaseResult(audio){
    audio.pause()
    audio.ontimeupdate=null
    audio.removeAttribute('src')
    audio.load()
  }
  // Publishing the next take or its stems redraws the tab. Retain the current
  // position and playback only for the exact same file, never preview -> master.
  function bindResults(previous,playing){
    for(const slot of resultPlayers()){
      const key=slot.dataset.file,url=file(key)
      // Spin and the source selector already use the main player. Dock it
      // under the corresponding waveform instead of playing the file twice.
      if(tab===1&&key===c.src&&player.getAttribute('src')===url){
        dockPlayer(slot.parentNode,slot)
        slot.remove()
        showWave(player.previousElementSibling,player,key)
        continue
      }
      const audio=previous.get(url)||slot
      if(audio===slot)audio.src=url
      else {slot.replaceWith(audio);previous.delete(url)}
      showWave(audio.previousElementSibling,audio,key)
      if(audio===playing&&audio.paused)audio.play().catch(()=>{})
    }
    previous.forEach(releaseResult)
  }
  // Keep the same media element, volume and playhead when the active tab changes.
  function dockPlayer(parent,before){
    if(player.parentNode===parent)return
    if(parent.moveBefore&&parent.isConnected&&player.isConnected)parent.moveBefore(player,before)
    else parent.insertBefore(player,before)
  }
  let wordTrack=null
  function showWords(){
    const box=$('#words'),track=wordTrack
    if(!track)return
    if(track.project!==c.project||track.src!==c.src||track.lyrics!==c.lyrics||
       !state.takes.some(t=>t.id===track.id)||linked('lyrics')){
      wordTrack=null
      return
    }
    if(!box)return
    const entries=track.words.map(w=>{
      const word=document.createElement('button')
      word.textContent=w.word
      word.onclick=()=>{player.currentTime=w.start;player.play().catch(()=>{})}
      box.appendChild(word)
      return word
    })
    player.ontimeupdate=()=>track.words.forEach((w,i)=>
      entries[i].classList.toggle('primary',player.currentTime>=w.start&&player.currentTime<w.end))
    player.ontimeupdate()
  }
  let themeScroll=0
  function comparison(){
    const t=source()
    if(!t?.flashEdit||c.src!==master(t)||!owner.has(t.parent))return ''
    return row('<button id="compareVersion" disabled>Cette version</button>',
      t.flashEdit==='vary'?'':'<button id="loopJoin" disabled>Écouter le raccord en boucle</button>',
      '<button id="stopCompare" hidden>Stop</button>',
      editPoint()&&c.flashEdit==='insert'&&t.flashEdit==='insert'?'<output id="insertAdded" class="accent"></output>':'',
      txt('Clique sur le nom de la version pour alterner avec l’original.'))
  }
  // Text attached to an uploaded WAV is separate from the next version's draft.
  let loadedText='',textRevision=0,saveTimer,unsaved=null
  const saving=new Map()
  const textId=()=>base()+'/song-text/'+c.src
  let restoredText=remount&&c.src&&c.songTextKey===c.src?textId():''
  const nativeSong=(src=c.src)=>takeOf(src)?.files.includes('settings.json')&&
    (src.endsWith('/master.wav')||src.endsWith('/preview.wav'))
  function clearSongText(){
    flushText()
    textRevision++
    readingSource=0
    restoredText=''
    loadedText=''
    delete c.replaySongText
    Object.assign(c,{songTextKey:'',editCaption:'',importLyrics:'',editLyrics:'',editLyricsChanged:false,editNextLine:'',insertCaption:'',insertInstrumental:false,editHissy:false,editStrength:100})
  }
  function updateNextLine(){
    const menu=$('[data-key="editNextLine"]')
    if(!menu)return
    const text=c.editLyrics||'',lines=sungLines(text)
    menu.parentElement.style.display=lines.length?'':'none'
    if(!lines.length){c.editNextLine='';return}
    const selected=c.editNextLine===''?lineAfterEdit(c.importLyrics,text):Number(c.editNextLine)
    menu.replaceChildren(new Option('Désactivé','0'),...lines.map(([i,line])=>new Option(i+' · '+line,i)),
      new Option('Fin des paroles',text.trim().split('\n').length+1))
    menu.value=String(selected)
    if(menu.selectedIndex<0)menu.value='0'
    c.editNextLine=menu.value
  }
  function fillDraft(){
    if(c.editLyricsChanged)return
    c.editLyrics=c.importLyrics
    const box=$('[data-key="editLyrics"]')
    if(box&&box.value!==c.editLyrics)box.value=c.editLyrics
  }
  function flushText(){
    clearTimeout(saveTimer)
    if(!unsaved)return
    const {url,fields}=unsaved
    unsaved=null
    const body=new Blob([JSON.stringify(fields)],{type:'application/json'})
    // Finish a queued save even when the selection or the tab changes.
    const save=Promise.resolve(saving.get(url)).then(()=>request(url,body,null))
      .catch(e=>{
        if(!disposed&&url===textId())notify('Texte source non enregistré · '+e.message,true)
      }).finally(()=>{if(saving.get(url)===save)saving.delete(url)})
    saving.set(url,save)
  }
  function queueText(key){
    c.songTextKey=c.src
    loadedText=textId()
    textRevision++
    if(key==='importLyrics'){
      fillDraft()
      c.editNextLine=''
      updateNextLine()
    }
    clearTimeout(saveTimer)
    // Let the user shorten long lyrics without saving a partial version.
    if(Array.from(c.editCaption+c.importLyrics).length>4000){unsaved=null;return}
    const url=textId()
    // Another card or tab can edit this file too. Merge only the fields
    // edited here. The server reads the others under its file lock.
    const fields=unsaved?.url===url?unsaved.fields:{}
    fields[key==='editCaption'?'caption':'lyrics']=c[key]
    unsaved={url,fields}
    saveTimer=setTimeout(flushText,900)
  }
  async function bindSongText(){
    if(!c.src||!owner.has(c.src)){updateNextLine();return}
    const url=textId(),native=nativeSong()
    const inputs=main.querySelectorAll('[data-key="editCaption"],[data-key="importLyrics"],[data-key="editLyrics"],[data-key="insertCaption"]')
    for(const input of inputs){
      if(['editCaption','importLyrics'].includes(input.dataset.key))input.onblur=flushText
    }
    function ready(){
      updateNextLine()
      editTextState()
      if(!native&&!$('#editWords')?.open&&(!c.editCaption.trim()||!sungLines(c.importLyrics).length))$('#editSource').open=true
      updateEditAction()
    }
    const filter=$('[data-key="editHissy"]')
    const instrumental=$('[data-key="insertInstrumental"]')
    if(loadedText===url){ready();return}
    // A replay or undo restores a graph snapshot, without writing it back
    // to the file. Choosing another song clears the snapshot key.
    if(!native&&(c.replaySongText===true||restoredText===url)&&c.songTextKey===c.src){
      loadedText=url
      fillDraft()
      ready()
      return
    }
    const ticket=++textRevision
    if(!native)readingSource=ticket
    for(const input of inputs)input.disabled=true
    const run=$('[data-act="run:retake"]')
    run.disabled=true
    if(filter)filter.disabled=true
    if(instrumental)instrumental.disabled=true
    try{
      await saving.get(url)
      if(disposed||tab!==3||textId()!==url||ticket!==textRevision)return
      const data=native?JSON.parse(await readText(source().id+'/settings.json')):await (await request(url)).json()
      if(disposed||tab!==3||textId()!==url||ticket!==textRevision)return
      if(c.songTextKey!==c.src){
        c.editLyricsChanged=false
        c.editNextLine=''
        c.insertCaption=''
        c.insertInstrumental=false
        const origin=source()?.originMode||source()?.mode
        c.editHissy=native&&!!(origin==='retake'?data.editFilter:data[origin+'Hissy']&&(data[origin+'HissyPercent']??100))
      }
      if(filter)filter.checked=c.editHissy
      if(instrumental)instrumental.checked=c.insertInstrumental
      const caption=native?'':data.caption||''
      // Match FlashEdit's source text. Preserve an empty instrumental and
      // existing section tags so whitespace alone never releases its score.
      const written=data.lyrics||''
      const lyrics=native&&data.instrumental&&sungLines(written).length?'[Instrumental]':written
      const syncSource=!native&&(c.songTextKey!==c.src||c.editCaption!==caption||c.importLyrics!==lyrics)
      c.songTextKey=c.src
      c.editCaption=caption
      c.importLyrics=lyrics
      loadedText=url
      fillDraft()
      for(const input of inputs)input.value=c[input.dataset.key]||''
      ready()
      // On a fresh load, the graph can launch independently of the Studio.
      // A remount must never record a new edit and discard the redo stack.
      if(syncSource&&!remount&&!pending)changed()
    }catch(e){
      if(ticket===textRevision&&!disposed&&tab===3&&url===textId())notify('Lecture du texte source impossible · '+e.message,true)
    }finally{
      if(ticket===textRevision&&url===textId()&&!disposed){
        for(const input of inputs)input.disabled=loadedText!==url
        if(filter)filter.disabled=loadedText!==url
        if(instrumental)instrumental.disabled=loadedText!==url
        if(loadedText!==url)$('#editMessage').textContent='Texte indisponible. Sélectionne à nouveau le morceau.'
      }
      if(readingSource===ticket){
        readingSource=0
        sync()
      }
    }
  }
  // Only the active tool owns the form and the waveform.
  const manualEdit=()=>c.editFamily==='manual'
  const masteringEdit=()=>c.editFamily==='mastering'
  const editMode=()=>masteringEdit()?'mastering':manualEdit()?'edit':'retake'
  const editPoint=()=>c.editFamily==='flash'&&['continue','insert'].includes(c.flashEdit)
  const editWhole=()=>c.editFamily==='flash'&&c.flashEdit==='vary'
  const editHasScore=()=>nativeSong()&&source()?.files.includes('score.abc')
  function pickEdit(family,key){
    const manual=family==='manual'
    if(family!=='mastering'&&!(manual?manualEdits:flashEdits).some(([v])=>v===key))return
    // Re-clicking the active tool is not a new selection during a render.
    if(family==='flash'&&key==='insert'&&editPoint()&&c.flashEdit==='insert')return
    flushText()
    selectionRevision++
    c.editFamily=family
    c.mode=editMode()
    if(manual)c.edit=key
    else if(!masteringEdit())c.flashEdit=key
    draw()
    $(masteringEdit()?'[data-act="masteringTool"]':manual?'#manualTools':'[data-act="flashTool:'+key+'"]')?.focus({preventScroll:true})
    changed()
  }
  function editToolbar(){
    const icons={
      rewrite:'M15 5l4 4M4 20l5-1L21 7l-4-4L5 15zM13 20h8',
      continue:'M4 5v14m4-7h13m-6-6 6 6-6 6',
      insert:'M4 5v14M20 5v14M8 12h8M12 8v8',
      cut:'M9 7a3 3 0 1 1-6 0 3 3 0 0 1 6 0ZM9 17a3 3 0 1 1-6 0 3 3 0 0 1 6 0ZM8 9l12 10M8 15 20 5',
      mastering:'M4 3v10m0 4v4M12 3v4m0 4v10M20 3v8m0 4v6M1.5 13h5v4h-5zM9.5 7h5v4h-5zM17.5 11h5v4h-5z',
      vary:'M3 7h3c5 0 7 10 12 10h3m-3-3 3 3-3 3M3 17h3c2 0 3-2 4-3m4-4c1-1 2-3 4-3h3m-3-3 3 3-3 3'
    }
    const buttons=flashEdits.map(([key,label])=>
      '<button data-act="flashTool:'+key+'" aria-pressed="'+(c.editFamily==='flash'&&c.flashEdit===key)+'">'+
      '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="'+icons[key]+'"/></svg>'+label+'</button>').join('')
    const tools=manualEdits.map(([key,label])=>option(key,label,manualEdit()?c.edit:'')).join('')
    return '<div class="editTools" role="group" aria-label="Mode d’édition">'+buttons+
      '<button data-act="masteringTool" aria-pressed="'+masteringEdit()+'">'+
      '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="'+icons.mastering+'"/></svg>Mastering</button>'+
      '<select aria-label="Montage sans IA" id="manualTools" class="'+(manualEdit()?'active':'')+'">'+
      '<option disabled value="" '+(manualEdit()?'':'selected')+'>Montage sans IA</option>'+
      '<optgroup label="Montage sans IA">'+tools+'</optgroup></select></div>'
  }
  function editRenderLabel(){
    if(!manualEdit()&&c.flashEdit==='insert'&&nativeSong())return 'Paramètres du morceau source'
    const name=renderSolvers.find(([id])=>id===c.editSolver)?.[1]||'Midpoint · ACE'
    return name+' · '+(validSteps(c.editSteps)?c.editSteps+' pas':'pas à vérifier')
  }
  function editSummary(title,icon,statusId='',status=''){
    const badge=statusId?' id="'+statusId+'"':''
    return '<summary><svg aria-hidden="true" viewBox="0 0 24 24"><path d="'+icon+'"/></svg>'+
      '<span class="editHeading">'+title+'</span><span class="editState"'+badge+'>'+esc(status)+'</span>'+
      '<span class="editToggle" aria-hidden="true"><span>Ouvrir</span><span>Fermer</span>'+
      '<svg viewBox="0 0 24 24"><path d="m6 9 6 6 6-6"/></svg></span></summary>'
  }
  function editOptions(){
    return '<details id="editOptions">'+
      editSummary('Réglages de génération','M3 6h4m4 0h10M3 12h10m4 0h4M3 18h5m4 0h9M7 6a2 2 0 1 0 4 0 2 2 0 1 0-4 0M13 12a2 2 0 1 0 4 0 2 2 0 1 0-4 0M8 18a2 2 0 1 0 4 0 2 2 0 1 0-4 0','editRenderState',editRenderLabel())+
      '<div class="editPreferences">'+
      (!manualEdit()&&c.flashEdit==='insert'&&nativeSong()?txt('Les paramètres enregistrés du morceau source (modèle, LoRA, sampling et solveur) priment. Les contrôles ci-dessous restent disponibles pour les morceaux importés.'):'' )+
      row(select('editSolver','Solveur',renderSolvers),num('editSteps','Pas DiT',1,100))+
      model()+paramsUI(false)+(editWhole()?'':box('editHissy','Hissyfilter · réduire le souffle'))+'</div></details>'
  }
  function variationFilters(){
    return '<details id="variationCleanup">'+editSummary('Nettoyage de la variation','M3 5h6m4 0h8M3 12h12m4 0h2M3 19h2m4 0h12M9 3v4m6 3v4m-10 3v4')+
      '<div class="row">'+box('variationHissy','Hissyfilter')+'</div></details>'
  }
  let mastering=null
  function bindMastering(){
    const slot=$('#masteringSlot')
    const key=slot?file(c.src):null
    if(mastering&&mastering.key!==key){
      mastering.dispose()
      mastering=null
    }
    if(!slot)return
    if(!mastering){
      const take=source(),project=c.project,endpoint=base()+'/mastering/'+take.id
      // Bind the file identity once for all requests, including asynchronous export.
      const track=c.src.split('/')[1]
      const label=items.find(([src])=>src===c.src)[1]
      const summary=editSummary('Mastering','M3 5h6m4 0h8M3 12h12m4 0h2M3 19h2m4 0h12M9 3v4m6 3v4m-10 3v4','masterLabel',label)
      mastering=masteringPanel({
        summary,context:audioContext,player,
        preferences:c.masteringState??{},
        remember(values,immediate=false){
          if(disposed||mastering?.key!==key){
            if(immediate)throw Error('Le morceau sélectionné a changé.')
            return
          }
          saveMastering(c,values,immediate?commit:null)
          if(!immediate)changed(250)
        },
        interrupt(){player.pause();editWave?.stop();stop()},
        fetchTrack:async signal=>(await request(key,null,signal)).arrayBuffer(),
        service:(data,signal)=>request(endpoint,new Blob([JSON.stringify({...data,track,session:state.session})],{type:'application/json'}),signal),
        filename:take.id.slice(0,7)+'_'+track.slice(0,-4)+'_mastering.wav',
        exportSignal:lifetime.signal,
        onBackgroundExport(message,bad){
          if(!disposed&&c.project===project)notify(message,bad)
        },
        onPublished:protect(()=>{if(!disposed&&c.project===project)return refresh()}),
        save:saveBlob
      })
      mastering.key=key
      mastering.panel.open=c.masteringState?.open!==false
    }
    slot.append(mastering.panel)
    $('#wave').after(mastering.track.bar)
    mastering.measure()
  }
  function sourceTextPanel(){
    if(nativeSong())return ''
    return '<details id="editSource" name="editText">'+
      editSummary('Morceau d’origine','M3 10v4m4-8v12m5-15v18m5-14v10m4-7v4','sourceState')+
      '<div class="editSourceBody">'+
      field('editCaption','Description du morceau importé','text','placeholder="Décris le style, les instruments et la voix" required')+
      '<details id="sourceWords">'+editSummary('Paroles d’origine','M4 5h16M4 10h10M4 15h16M4 20h8','sourceWordsState')+
      area('importLyrics','Texte chanté dans le fichier importé',4)+'</details>'+
      '<small>Enregistré avec ce fichier. À la première édition, les modèles MS2 et BF16 sont téléchargés si nécessaire.</small></div></details>'
  }
  function newLyricsPanel(){
    const k=c.flashEdit
    if(!['continue','rewrite','insert'].includes(k))return ''
    return '<details id="editWords" name="editText">'+
      editSummary(k==='insert'?'Description et paroles de l’insertion':'Modifier les paroles','M4 16 16 4q2-2 4 0t0 4L8 20l-5 1zM14 6l4 4M13 20h8','wordsState')+
      '<div class="editSourceBody">'+
      (k==='insert'?area('insertCaption','Description facultative du passage à ajouter',3)+
        '<small>Vide : description d’origine. Sinon, remplace la description du plan de la nouvelle version, comme dans l’API ACE.</small>':'')+
      area('editLyrics','Texte complet de la nouvelle version',6)+
      (k==='continue'?'':select('editNextLine','Première ligne chantée après le passage',[]))+
      '<small>Modifie uniquement les lignes concernées. L’original est conservé.</small></div></details>'
  }
  // FlashEdit compares the stripped lyrics before discarding the source score.
  const lyricText=value=>value.replace(/\r\n?/g,'\n').trim()
  const lyricsDiffer=()=>lyricText(c.editLyrics)!==lyricText(c.importLyrics)
  function editTextState(){
    if(tab!==3||manualEdit()||masteringEdit())return
    // Older drafts may have marked a trailing newline as a change.
    if(c.editLyricsChanged&&!lyricsDiffer())c.editLyricsChanged=false
    if($('#sourceState')){
      const lines=sungLines(c.importLyrics).length,vocal=lines>0
      $('#sourceWordsState').textContent=vocal?lines+(lines===1?' ligne':' lignes'):'Vide'
      $('#sourceState').textContent=!c.editCaption.trim()?'Description requise':vocal?'':'Sans paroles, Flash traitera le morceau comme un instrumental.'
    }
    if($('#wordsState'))$('#wordsState').textContent=c.flashEdit==='insert'&&c.insertCaption.trim()?
      (c.editLyricsChanged?'Description et paroles modifiées':'Nouvelle description'):c.editLyricsChanged?'Texte modifié':''
    const duration=$('[data-key="editDuration"]')
    if(duration){
      const fixed=editHasScore()&&!c.editLyricsChanged
      duration.closest('label').hidden=fixed
      if(fixed){c.editDuration=0;duration.value=''}
    }
  }
  function insertControls(){
    c.insertBars??=4
    const bars=c.insertUnit==='bars'
    return select('insertUnit','Durée en',[['seconds','Secondes'],['bars','Mesures']])+
      '<label id="insertCount" style="display:'+(bars?'grid':'none')+'">Nombre de mesures'+
      '<input data-key="insertBars" type="number" min="1" step="1" value="'+esc(c.insertBars)+'"></label>'+
      field('insertLength','Durée à ajouter (s)','number','min="0.08" max="600" step="0.08"'+(bars?' readonly':''))+
      box('insertInstrumental','Instrumental')+
      '<output id="insertInfo" class="accent" style="flex:1 1 270px;min-width:0;align-self:center;font-variant-numeric:tabular-nums"></output>'
  }
  // Resolve bars here so a queued graph always carries the actual Flash length in seconds.
  function validInsertTiming(data){
    const t=data.insertTiming
    return data.flashEdit==='insert'&&data.insertUnit==='bars'&&data.src&&t?.src===data.src&&
      Number.isFinite(data.cut)&&data.cut>.04&&t.cut===data.cut&&
      Number.isSafeInteger(t.bars)&&t.bars>0&&t.bars===data.insertBars&&
      Number.isFinite(t.barSeconds)&&t.barSeconds>0&&t.barSeconds<=600&&
      data.insertLength>=.08&&data.insertLength<=600&&
      data.insertLength===flashFrames(t.bars*t.barSeconds)/25
  }
  function replayingInsert(){
    return c.insertTiming?.replay===true&&validInsertTiming(c)
  }
  function insertDuration(point,barAt,regrid,failed,pendingMeter){
    const info=$('#insertInfo'),length=$('[data-key="insertLength"]')
    const bars=c.insertUnit==='bars'
    const count=Number($('[data-key="insertBars"]').value)
    const validCount=n=>Number.isSafeInteger(n)&&n>0
    const history=bars&&!regrid&&replayingInsert()
    const old=c.insertTiming
    // Always resolve the committed point independently of a drag or partial
    // number. A grid calculation may finish while another point is previewed.
    const committedBar=history?old.barSeconds:barAt(c.cut)
    if(bars&&!history){
      if(committedBar>0&&validCount(c.insertBars)){
        const seconds=flashFrames(c.insertBars*committedBar)/25
        if(!old||old.replay||old.src!==c.src||old.cut!==c.cut||old.bars!==c.insertBars||old.barSeconds!==committedBar||c.insertLength!==seconds){
          c.insertTiming={src:c.src,cut:c.cut,bars:c.insertBars,barSeconds:committedBar}
          c.insertLength=seconds
          changed()
        }
      }else if((failed||pendingMeter||regrid||!validInsertTiming(c))&&(old||c.insertLength)){
        delete c.insertTiming
        c.insertLength=0
        changed()
      }
    }
    const same=point===c.cut&&count===c.insertBars
    const bar=same?committedBar:barAt(point)
    const valid=bar>0&&validCount(count)
    info.dataset.point=String(point)
    info.dataset.ready=valid?'yes':pendingMeter?'meter':'no'
    if(bars)length.value=valid?flashFrames(count*bar)/25:''
    info.textContent=bar>0?(history&&same?'Durée reprise de l’historique · ':'')+'1 mesure ≈ '+bar.toLocaleString('fr-FR',{maximumFractionDigits:3})+' s'+
      (bars?' · durée arrondie au pas de 80 ms':''):!bars||!(point>0)?'':pendingMeter?'Analyse de la mesure…':'En attente du tempo…'
    updateEditAction()
  }
  function editControls(){
    const manual=manualEdit(),k=manual?c.edit:c.flashEdit
    const time=(key,label,hint,step=.001)=>
      '<label>'+label+'<input type="number" data-key="'+key+'" min="0" max="600" step="'+step+
      '" placeholder="'+hint+'" value="'+esc(c[key]||'')+'"></label>'
    if(editWhole())return '<label class="editAmount">Force de variation<input type="range" min="1" max="100" step="1" data-key="editStrength" value="'+esc(c.editStrength)+'"><output>'+esc(c.editStrength)+' %</output></label>'
    if(editPoint())return num('cut',k==='insert'?'Insérer à (s)':'Reprendre à (s)',0,600,.08)+
      act('cut','Au curseur')+(k==='insert'?insertControls():
        time('editDuration','Durée totale (s)','Inchangée',.04))
    let inputs=num('start','Début (s)',0,600,.001)+time('end','Fin (s)','Fin du morceau')
    if(!manual&&k==='rewrite')inputs+=time('editLength','Nouvelle durée (s)','Inchangée',.08)
    if(manual&&k==='gain')inputs+=num('gain','Gain (dB)',-80,24,.1)
    if(manual&&k==='replace')inputs+='<div class="replacement">'+select('alt','Audio de remplacement',srcList().filter(([key])=>!key||key!==c.src))+'</div>'+num('fade','Fondu de raccord (s)',0,5,.01)
    return inputs
  }
  function editPanel(){
    const manual=manualEdit(),point=editPoint(),whole=editWhole()
    const info=manual?{
      trim:['Sélectionne la partie à garder dans le nouveau fichier.','Garder la sélection'],
      cut:['Sélectionne la partie à retirer. Les deux côtés seront joints sans transition.','Couper sans IA'],
      silence:['Sélectionne le passage à rendre silencieux. Sa durée reste identique.','Rendre silencieux'],
      gain:['Sélectionne le passage et ajuste son volume.','Appliquer le gain'],
      fadein:['Le volume augmente du silence au niveau d’origine sur la sélection.','Appliquer le fondu entrant'],
      fadeout:['Le volume descend jusqu’au silence sur la sélection.','Appliquer le fondu sortant'],
      replace:['Le passage sélectionné sera remplacé par le même intervalle du second fichier.','Remplacer le passage']
    }[c.edit]:{
      rewrite:['Sélectionne le passage à recréer. Garde un peu de musique avant le début de la sélection.','Réécrire le passage'],
      continue:['Clique sur la forme d’onde pour choisir où reprendre. Flash conserve le début et recrée la suite.','Générer la suite'],
      insert:['Clique à l’endroit où ajouter un passage. La suite du morceau sera décalée.','Insérer le passage'],
      cut:['Sélectionne le passage à retirer. Flash recrée la transition entre les deux côtés.','Couper et refaire le raccord'],
      vary:[nativeSong()?'Flash recrée le morceau entier à partir des codes musicaux. Pour changer le texte, choisis Réécrire.':
        'Pour un morceau chanté, saisis les paroles d’origine avant de générer. Pour un instrumental, laisse le champ vide.','Générer la variation']
    }[c.flashEdit]
    const toolbar=editToolbar()
    const ready=owner.has(c.src)
    if(!ready&&!(manual&&linked('audio')))return '<section id="editPanel">'+toolbar+
      '<div class="editEmpty">'+txt(c.src&&!stamp?'Chargement du morceau…':'Choisis un morceau dans la barre du haut ou importe un fichier audio.')+act('import','＋ Importer un audio')+'</div></section>'
    if(masteringEdit()){
      if(source().pending)return '<section id="editPanel">'+toolbar+
        '<div class="editEmpty">Ce morceau est en cours de génération. Choisis un morceau terminé.</div></section>'
      return '<section id="editPanel">'+toolbar+
        '<div class="editTimeline"><canvas id="wave" class="masterWave" width="1000" height="156" aria-label="Cliquer pour naviguer, glisser pour sélectionner une boucle"></canvas></div>'+
        '<div id="masteringSlot"></div></section>'
    }
    const preview=whole?'':point?'<button id="previewPoint" disabled>Écouter autour du point</button>':
      '<button id="previewSelection" disabled>Écouter la sélection</button><button id="selectAllAudio" disabled>Effacer la sélection</button>'
    const cutting=!manual&&c.flashEdit==='cut',inserting=!manual&&c.flashEdit==='insert'
    const hint=point||whole||cutting?'':'<small>Glisse pour sélectionner, déplace un bord pour ajuster. Double-clique pour effacer.</small>'
    const take=(whole||inserting)&&ready?source():null
    const insertDownload=inserting&&take?.flashEdit==='insert'&&!take.pending&&hasMaster(take)&&c.src===master(take)
      ?download(c.src,'wav','↓ Télécharger le résultat (WAV)'):''
    const variationDownload=whole&&take?.flashEdit==='vary'&&!take.pending&&hasMaster(take)&&c.src===master(take)
      ?download(c.src,'wav','↓ Télécharger la variation (WAV)')+
        (take.files.includes('raw.wav')?download(take.id+'/raw.wav','wav','↓ WAV brut (32 bits flottants)'):''):''
    // Variation docks the generation player just below this canvas.
    const wave=ready?'<div class="editTimeline">'+comparison()+
      '<div class="editTransport"><output id="rangeInfo" class="accent"></output>'+hint+preview+variationDownload+insertDownload+'</div>'+
      '<canvas id="wave" class="editWave'+(cutting?' flashCut':inserting?' flashCut flashInsert':'')+'" width="1000" height="156" aria-label="'+
        (inserting?'Placer le point d’insertion':point?'Placer le point de reprise':whole?'Naviguer dans le morceau':'Sélectionner un passage')+'"></canvas></div>':''
    return '<section id="editPanel">'+toolbar+
      '<p class="editHint">'+info[0]+'</p>'+
      '<div class="editFields">'+editControls()+'</div>'+
      (whole?variationFilters():'')+
      (manual?'':sourceTextPanel()+newLyricsPanel()+editOptions())+
      '<div class="editSubmit"><small id="editMessage" role="status"></small>'+act('run:'+editMode(),info[1],'primary')+'</div>'+
      wave+'</section>'
  }
  function editProblem(){
    const manual=manualEdit(),k=manual?c.edit:c.flashEdit
    const seconds=editWave?.seconds||Number(source()?.seconds)||0
    const input=key=>$('#editPanel [data-key="'+key+'"]')
    const numValue=key=>input(key)?.valueAsNumber
    if([...main.querySelectorAll('#editPanel input[type=number]')].some(el=>el.validity.badInput))return 'Vérifie les champs numériques.'
    if(!manual&&!(k==='insert'&&nativeSong())&&!validSteps(c.editSteps))return 'Choisis un nombre entier de pas DiT de 1 à 100 dans Réglages de génération.'
    if(!manual&&loadedText!==textId())return 'Chargement du morceau…'
    if(!manual&&!nativeSong()&&!c.editCaption.trim())return 'Renseigne la description du morceau d’origine.'
    if(!manual&&!nativeSong()&&Array.from(c.editCaption+c.importLyrics).length>4000)return 'Limite la description et les paroles d’origine à 4 000 caractères au total.'
    if(!manual&&k==='insert'&&c.insertCaption.trim()){
      const description=c.insertCaption.trim()
      if(/<\/?think>|<\|[^|]*\|>/.test(description))return 'Retire les marqueurs du modèle de la description.'
      if(Array.from(description+(c.editLyricsChanged?c.editLyrics:c.importLyrics).trim()).length>4000)
        return 'Limite la nouvelle description et les paroles à 4 000 caractères au total.'
    }else if(!manual&&input('editLyrics')&&c.editLyricsChanged&&Array.from(c.editCaption.trim()+c.editLyrics.trim()).length>4000)return 'Réduis les paroles de la nouvelle version. La limite avec la description est de 4 000 caractères.'
    if(editWhole())return ''
    if(editWave?.dragging)return editPoint()?'Relâche le point avant de lancer le traitement.':
      'Relâche la sélection avant de lancer le traitement.'
    if(editPoint()){
      const at=pointSeconds(input('cut'))
      if(!(at>=0)||seconds&&at>seconds)return 'Place le point dans le morceau.'
      if(k==='insert'){
        const preview=$('#insertInfo')?.dataset
        if(!(Number(preview?.point??at)>.04))return 'Place le point après le début du morceau.'
        if(c.insertUnit==='bars'){
          if(!Number.isSafeInteger(numValue('insertBars'))||numValue('insertBars')<1)return 'Indique un nombre entier de mesures.'
          const ready=preview?.ready
          if(ready==='meter')return 'Attends la détection de la mesure ou choisis-la manuellement.'
          if(ready!=='yes')return 'Attends la grille ou règle le tempo manuellement.'
        }
        if(!(numValue('insertLength')>=.08))return 'Ajoute au moins 0,08 s.'
        if(Math.ceil(seconds*25-1e-8)+flashFrames(numValue('insertLength'))>15000)return 'Le résultat dépasserait 600 s.'
      }else{
        // Same as FlashEdit. A point starts a pair, but the end can be odd.
        const duration=Number(c.editDuration||0)
        const frame=2*Math.floor((at*25+1e-8)/2)
        const target=duration?Math.floor(duration*25+1e-8):Math.ceil(seconds*25-1e-8)
        if(!Number.isFinite(duration)||duration<0||duration>600)
          return 'La durée totale doit rester entre 0 et 600 s.'
        if((duration||seconds&&!source()?.pending)&&(target<2||target<=frame))
          return 'Choisis une durée totale d’au moins 80 ms, avec au moins 40 ms après le point de reprise.'
      }
      return ''
    }
    const a=numValue('start'),b=numValue('end')||seconds
    if(!(a>=0)||(b||seconds)&&!(b>a)||seconds&&b>seconds)return 'Choisis un début et une fin dans le morceau.'
    if(k==='cut'&&!a&&b===seconds)return 'Sélectionne la partie à retirer.'
    if(!manual&&k==='rewrite'){
      if(a<=.04)return 'Sélectionne un passage après le début du morceau.'
      if(c.editLength&&c.editLength<.08)return 'Vérifie la durée du nouveau passage.'
    }
    if(!manual&&seconds){
      // Match section.Section.at, including the last odd frame and ties to even.
      const total=Math.ceil(seconds*25-1e-8)
      const frame=t=>{
        if(t>=total/25-.02)return total
        return Math.min(total,flashFrames(t))
      }
      const firstFrame=frame(a),lastFrame=numValue('end')?frame(b):total
      if(firstFrame===lastFrame)return 'Élargis la sélection pour couvrir au moins un pas de 0,08 s.'
      if(k==='cut'&&!firstFrame&&lastFrame===total)return 'Garde une partie du morceau avant ou après la coupe.'
      if(k==='rewrite'&&c.editLength&&total-lastFrame+firstFrame+flashFrames(c.editLength)>15000)
        return 'Le résultat dépasserait 600 s.'
    }
    if(manual&&k==='replace'){
      if(!owner.has(c.alt)||c.alt===c.src)return 'Choisis un autre audio pour le remplacement.'
      const alt=takeOf(c.alt)
      if(alt&&c.alt===master(alt)&&alt.seconds>0&&alt.seconds+.001<b)return 'L’audio de remplacement est trop court pour cette sélection.'
      if(!(numValue('fade')>=0&&c.fade<=5))return 'Choisis un fondu de 0 à 5 s.'
    }
    if(manual&&k==='gain'&&!(numValue('gain')>=-80&&c.gain<=24))return 'Choisis un gain de −80 à +24 dB.'
    return ''
  }
  function updateEditAction(){
    const msg=$('#editMessage')
    if(!msg)return
    const error=editProblem()
    msg.textContent=error||'Le résultat sera enregistré dans Historique. L’original reste intact.'
    msg.classList.toggle('needsInput',!!error)
    $('#editPanel .editSubmit button').disabled=!!error
  }
  function draw(preserveMidi=false,insertResult=false){
    editWave?.dispose();editWave=null
    const advanced=$('#scoreOptions')?.open
    const editKey=c.project+'/'+c.src+'/'+editMode()+'/'+(manualEdit()?c.edit:c.flashEdit)
    const scroll=insertResult?main.scrollTop:0
    const wordsScroll=insertResult?$('[data-key="editLyrics"]')?.scrollTop:0
    const openEditPanels=insertResult||$('#editPanel')?.dataset.view===editKey?
      [...main.querySelectorAll('#editPanel details[open]')].map(el=>el.id):[]
    const oldRoll=$('#roll')
    if(oldRoll&&roll)roll.remember()
    const oldThemes=$('#themes')
    if(oldThemes)themeScroll=oldThemes.scrollTop
    const oldHistory=$('#historyList')
    if(historyProject!==c.project){historyProject=c.project;historyScroll=0}
    else if(oldHistory)historyScroll=oldHistory.scrollTop
    stopRef()
    const previousResults=new Map(resultPlayers().map(a=>[a.getAttribute('src'),a]))
    const playingResult=Array.from(previousResults.values()).find(a=>!a.paused)
    clearLayout()
    if(shownScore!==c.abc)shownScore=null
    clip?.abort()
    const keep=preserveMidi&&tab===2&&oldRoll&&roll&&(roll.owner===c||roll.owner===abcState)&&previewNotes.playingMidi
    const midiStatus=keep?$('.note-status')?.textContent:''
    if(!keep)previewNotes.stop()
    // Keep focus on the same button when the Studio refreshes.
    tabButtons.forEach((button,i)=>{
      button.classList.toggle('on',i===tab)
      button.setAttribute('aria-current',String(i===tab))
    })
    $('#title').value=c.title||''
    drawLoras()
    $('#stopSpin').hidden=!spin||tab===1
    drawSource()
    let html=''
    if(tab===0){
      const ace=c.coverMethod==='ace'
      html='<div class="grid cover">'+[coverSection('source','A · Morceau source',txt(api.isConnected('audio')?'Le câble audio est prioritaire pour ce rendu.':c.scoreSource==='abc'?(linked('abc')?'Le cover suivra l’entrée ABC connectée.':'Le cover suivra la partition ABC de l’éditeur.'):isStem(c.src)?'Le cover utilisera la piste isolée. Choisis « Morceau entier » pour retrouver le mix complet.':'Choisis un morceau en haut ou importe un fichier audio.'),
        c.src?row(download(c.src,'wav',isStem(c.src)?'↓ Piste WAV':kind(source())==='cover'?'↓ Cover WAV':'↓ Audio WAV'),isStem(c.src)&&whole()!==c.src?act('whole','Revenir au morceau entier'):''):'',
        '<canvas id="wave" width="1000" height="156"></canvas>',
        scoreSelect(),sheetSelect(),ace?'':fidelityUI(),row(box('melody','Mélodie seule · sans accords'),box('preview','Aperçu de 10 s')),
        row(num('transpose','Tonalité · demi-tons',-12,12),num('octave','Octave voix',-2,2)),
        row(launch('transcribe')),'<p id="sheetHint">'+esc(sheetHint())+'</p>'),
        coverSection('arrangement','Nouvel arrangement',area('prompt',ace?'Description requise · style, instruments, interprétation':'Style, instruments, interprétation',5),lyrics(),
          row(field('coverLanguage','Langue du chant','text','placeholder="Auto · en, fr…" maxlength="12"'),
              box('coverPlan','Reprendre le plan et les réglages de Composer')),
          '<small id="coverWords" role="status"></small>'),
        coverSection('generation','Génération',paramsUI(),txt('0 s reprend la durée de A. Sans fichier, 30 s. La grille rythmique peut varier.'),
          model(),renderControls('cover'),
          tools('sep','Séparateur'),box('coverStems','Séparer les pistes après la génération du cover'),launch('cover'))
      ].join('')+'</div>'
    }
    if(tab===1)html=grid(composerSection('song','Composer',area('prompt','Description',5),lyrics(),paramsUI(),row(box('natural','Laisser Flash choisir la durée'),box('preview','Aperçu après 10 s de musique')),area('variations','Variations par génération · une direction par ligne',2),txt('Durée 0 = 30 s. Les directions alternent à chaque génération. Les variations s’appliquent aussi aux covers.')),
      composerSection('direction','Direction musicale',row(field('bpm','BPM'),keySelect(c.keyscale),meterSelect(c.timesignature)),row(field('language','Langue · fr, en…'),field('caption','Description du plan')),
      area('plan','Plan YAML facultatif',5),txt('Si le champ est vide, Flash prépare le plan automatiquement. « Générer le plan » le renouvelle. Composer utilise le plan affiché.'),composeScoreUI(),model(),renderControls('compose'),
        tools('sep','Séparateur'),box('stems','Séparer les pistes après la composition'),
        row(launch('plan'),launch('score'),launch('compose')),row(act('spin',spin?'■ Arrêter Spin':'↻ Spin'),txt('Une nouvelle génération à la fin de chaque morceau, tant que le node reste affiché.'))))
    if(tab===0||tab===1){
      html+=influenceUI()
      const results=recentResults(tab===0?'cover':'compose')
      const label=tab===0?'Derniers covers':'Dernières compositions'
      if(results.length)html+='<section class="coverResults" aria-label="'+label+'">'+results.map(outputUI).join('')+'</section>'
    }
    if(tab===2)html=grid(
      partitionEditor('abc','Partition ABC',
        linked('abc')?txt('L’entrée ABC du graphe est prioritaire. Les partitions locales restent dans Historique. Débranche cette entrée pour modifier la partition.'):area('abc','Partition de référence',8),
        linked('abc')?'':scoreTools(),
        sheetSelect(),'<small id="sheetHint">'+esc(sheetHint())+'</small>',
        row(act('useABC',linked('abc')?'Utiliser l’entrée ABC pour le cover':'Utiliser pour le cover'),act('useCompose',linked('abc')?'Utiliser l’entrée ABC dans Composer':'Utiliser dans Composer'),launch(scoreMode())),
        '<small id="guideStatus" role="status"></small>'),
      partitionEditor('plan','Plan de la génération',area('plan','Plan YAML · partagé avec Composer',8),
        row(act('loadPlan','Reprendre le plan'),launch('plan')),
        txt(source()?.files.includes('plan.txt')?'Plan du morceau sélectionné · '+esc(source().title)+' · '+esc(source().id.slice(0,5)):'Aucun plan à reprendre pour la sélection actuelle.'),
        txt('« Générer le plan » crée un nouveau plan avec le style, les paroles et les réglages de Composer, sans générer de partition ni d’audio.')))+
      partitionSection('staff','Partition','<div id="views" class="row"></div>'+noteControls('hear','Écouter les notes'),
        '<div id="sheet" role="region" aria-label="Partition musicale" tabindex="0" hidden><div id="page"></div></div>')+
      partitionSection('roll','<span id="rollTitle">Piano roll</span>','<small id="midiOrigin" role="status"></small>',
        '<small id="partitionAudio">Audio à transcrire · '+partitionLabel()+'</small>',
        row(act('run:midi','Générer le MIDI multipiste'),act('openMidi','Importer MIDI'),act('saveMidi','Exporter MIDI'),noteControls('hearMidi','Écouter le piano roll')),
        '<details id="scoreOptions"><summary>Options avancées de partition</summary>'+
        '<button hidden data-act="saveStoredMidi">Exporter le MIDI conservé</button>'+
        row(tools('midi','Moteur MIDI'),scoreMode()==='partition'?act('run:score','Créer une nouvelle partition Flash sans audio'):'')+
        txt('Le moteur MIDI analyse uniquement le son sur demande. Les pistes obtenues sont indépendantes de la partition ABC.')+'</details>',
        '<p id="rollHint"></p>','<div id="roll"></div>')
    if(tab===3)html=editPanel()
    if(tab===4)html=sec(row(tools('sep','Séparation de la source active'),launch('separate'),act('all','Charger les pistes au mixeur'),act('add','＋ Piste')))+sec(h('Mixeur'),txt('Le lecteur du bas joue la piste active. Vider le mixeur retire uniquement ses pistes. Les fichiers restent dans l’historique.'),...c.rows.map((r,i)=>track(r,i)),row(act('listen','Écouter le mix'),act('stop','Arrêter'),act('reset','Vider le mixeur'),launch('mix')))
    if(tab===5)html=grid(sec(h('Transcription'),txt('Sélectionne le morceau ou la piste vocale en haut. Les modèles audio.cpp se préparent à la première utilisation. Consulte les licences dans Réglages.'),row(tools('asr','Reconnaissance'),field('language','Langue')),launch('asr'),area('lyrics','Paroles'),act('words','Charger les dernières paroles'),'<div id="words"></div>'),
      sec(h('Voix'),alt(),txt('Utilise une référence vocale autorisée.'),row(tools('svc','Conversion'),num('pitch','Demi-tons',-24,24)),launch('svc'),tools('svs','Synthèse du chant'),area('refMeta','Segments de référence · JSON',3),area('targetMeta','Nouveaux phonèmes et notes · JSON',3),launch('svs')))
    if(tab===6)html=(state.cleanup?.length?sec(h('Suppression à vérifier'),txt('Nettoyage ou restauration en attente. Ferme les fichiers ouverts puis actualise. Dossiers concernés · '+state.cleanup.map(esc).join(', '))):'')+(state.skipped?.length?sec(h('Historique incomplet'),txt('Dossiers ignorés, fichiers conservés sur disque · '+state.skipped.map(id=>esc(id)).join(', '))):'')+sec(row(h('Historique'),act('refresh','Actualiser'),act('settings','Exporter le projet JSON'),act('loadSettings','Ouvrir JSON'),act('new','Nouveau projet')),txt('Le JSON conserve les réglages et références locales. Les masters restent dans data/outputs.'),historyList())
    if(tab===7)html=sec(h('Exporter la source active'),txt('WAV stéréo 48 kHz. Les nouveaux covers et compositions sont en 24 bits avec limiteur doux. Les autres formats passent par FFmpeg.'),c.src?row(...['wav','flac','mp3','aac','opus'].map(f=>download(c.src,f,f.toUpperCase()))):txt('Sélectionne une génération en haut.'),h('Fichiers de la génération'),source()?takeLine(source()):'',row(act('abc','ABC de l’éditeur'),act('settings','Réglages JSON')))
    if(tab===7)html+=grid(sec(h('Vidéo musicale et pochette'),txt('Choisis un ou plusieurs thèmes avec Ctrl. Les changements suivent les sections du morceau.'),
        '<select multiple size="6" id="themes">'+THEMES.map(({id,group})=>option(id,group+' · '+id,(c.themes||['fflow']).includes(id)?id:'')).join('')+'</select>',
        row(select('ratio','Format',['16:9','9:16','1:1'].map(v=>[v,v])),select('quality','Taille',[['720','720p'],['1080','1080p']]),select('excerpt','Extrait',[['','Entier'],['15','15 s'],['30','30 s'],['60','60 s']])),
        row(select('palette','Palette',[['','Automatique'],...['harbor','crimson','pine','ice'].map(x=>[x,x])]),select('filter','Filtre',[['','Aucun'],['ascii','ASCII'],['dots','Points'],['tube','Tube']])),
        '<label>Illustrations pour still, gallery et blocks<input type="file" id="images" accept="image/*" multiple></label>'),
        sec(h('Aperçu · WebGL 2'),'<div id="film"></div>',row(act('preview','Aperçu'),act('abort','Stop'),act('art','PNG'),act('mp4','MP4')),txt('Le nom de la génération sert de titre. Export MP4 via WebCodecs dans un navigateur compatible.')))
    if(tab===8)html=grid(sec(h('Préparation automatique'),model(),txt('Auto privilégie les checkpoints INT8. « Actualiser » recherche les modèles dans les dossiers locaux et partagés de SpaghUI. Les fichiers manquants sont téléchargés au premier usage.'),
      txt('SheetSage2 + MERT '+(state.sheet?'· prêts':'· vérification à la demande, Python et PyTorch privés')+'<br>HDemucs '+(state.demucs?'· présent':'· à la demande')+'<br>FFmpeg '+(state.ffmpeg?'· présent':'· à la demande')),
      txt('Transcription audio vers ABC · usage non commercial. Si un accès est requis, vérifie le jeton du Model Manager et les conditions sur <a href="https://huggingface.co/m-a-p/SheetSage2" target="_blank" rel="noopener">SheetSage2</a> et <a href="https://huggingface.co/m-a-p/MERT-v2-FullSong" target="_blank" rel="noopener">MERT</a>.'),
      row(act('refresh','Actualiser'),'<a href="https://github.com/ACE-Music/ACE-Music-V1-Flash" target="_blank" rel="noopener">Documentation ACE Music ↗</a>'),tools('sep','Séparateur par défaut'),
      '<details><summary>Modèles complémentaires · licences</summary>'+Object.entries(state.available||{}).map(([id,v])=>'<p>'+esc(id)+' · '+esc(v.license)+'</p>').join('')+'</details>'),
      sec(row(h('Moteur Flash'),'<a href="https://acemusic.ai" target="_blank" rel="noopener">ACE Music ↗</a>'+(state.version?' · '+esc(state.version.replace(/^.*-dev/i,'DEV')):'')),row(box('musicGraphs','CUDA Graphs · accélérer la partition ABC et la musique'),box('abcMotifs','Accélérer les motifs ABC · nécessite CUDA Graphs')),row(num('editSteps','Pas DiT · Édition Flash',1,100),select('editSolver','Solveur · Édition Flash',renderSolvers),num('depth','Boucles LM',1,4)),...['plan','abc','music'].flatMap(k=>[h(k.toUpperCase()),row(...['Top K','Top P','Temp.','Fenêtre','Pénalité'].map((l,i)=>`<label style="min-width:60px">${l}<input data-sample="${k}Sampling" data-i="${i}" type="number" step="any" value="${esc(c[k+'Sampling'][i])}"></label>`))]),act('defaults','Réinitialiser le sampling')))
    const wasPlaying=!player.paused
    dockPlayer($('footer'),$('#stopSpin'))
    player.ontimeupdate=null
    if([4,5].includes(tab)){
      const selected=items.find(([key])=>key===c.src)
      const target=selected?selected[1]:c.src?'Piste indisponible':linked('audio')?'Entrée Source du graphe':'Sélectionne un morceau'
      const action=['','','','Édition','Séparation','Transcription et voix'][tab]
      html=row('<small>'+action+' · '+esc(target)+'</small>')+html
    }
    main.toggleAttribute('data-cover',tab===0)
    main.toggleAttribute('data-composer',tab===1)
    main.toggleAttribute('data-partition',tab===2)
    main.innerHTML=html
    if(tab===6)$('#historyList').scrollTop=historyScroll
    if(mastering||tab===3&&masteringEdit())bindMastering()
    if(tab===3){
      $('#editPanel').dataset.view=editKey
      for(const id of openEditPanels)if(id&&$('#'+id))$('#'+id).open=true
      updateEditAction()
    }
    if(tab===3&&c.editFamily==='flash')bindSongText()
    else{flushText();textRevision++;loadedText=''}
    if(linked('lyrics')){
      for(const button of main.querySelectorAll('[data-act="words"],[data-act="verse"],[data-act="chorus"]')){
        button.disabled=true
        button.title='Débranche l’entrée Paroles pour modifier le texte dans le Studio.'
      }
    }
    showWords()
    if(tab===2){guideControls();$('[data-act="loadPlan"]').disabled=!source()?.files.includes('plan.txt')}
    if(tab===7&&exporting)$('#film').replaceChildren(exporting.canvas)
    if(tab===7)$('#themes').scrollTop=themeScroll
    if(tab===1)$('[data-key="duration"]').disabled=!!c.natural
    updateLiveSeed()
    if(tab===0||(tab===3&&!masteringEdit()&&editWhole()&&$('#wave'))){
      const wave=$('#wave')
      dockPlayer(wave.parentNode,wave.nextSibling)
    }
    updateWords()
    main.scrollTop=scroll
    if(wordsScroll&&$('[data-key="editLyrics"]'))$('[data-key="editLyrics"]').scrollTop=wordsScroll
    if($('#wave'))showWave($('#wave'),player,c.src)
    bindResults(previousResults,playingResult)
    // A tab change may keep the previous song selected. Never leave its
    // transport playing below a different Composer result.
    player.hidden=!!mastering||(tab===1&&!!main.querySelector('.guidedResult')&&!player.closest('.guidedResult'))
    if(player.hidden)player.pause()
    else if(wasPlaying&&player.paused)player.play().catch(()=>{})
    if($('#waveRef'))showRef()
    if($('#roll')){
      if(advanced)$('#scoreOptions').open=true
      if(keep)for(const status of root.querySelectorAll('.note-status'))status.textContent=midiStatus
      protect(showScore)()
    }else previewNotes.attach(null)
  }
  function historyList(){
    // An explicitly sized outer viewport prevents the flex section and graph
    // card from taking the full intrinsic height of a long history.
    const long=state.takes.length>=5
    return '<div id="historyFrame" data-long="'+long+'"><div id="historyList" role="region" aria-label="Générations" tabindex="0">'+
      state.takes.map(takeLine).join('')+'</div></div>'
  }
  function takeLine(t){
    const files=t.files.filter(name=>!isVariationRaw(t,name)).map(name=>{
      const key=t.id+'/'+name
      if(name.endsWith('.wav'))return act('play:'+key,'▷ '+short(name))+download(key)
      return download(key,'wav',name)
    })
    return '<div class="take">'+row('<b>'+esc(t.title)+' · '+esc(t.id.slice(0,5))+'</b>','<small>'+new Date(t.time*1000).toLocaleString()+' · '+esc(t.mode==='resume'?'Reprise · '+kind(t):t.mode)+' · '+t.seconds.toFixed(2)+' s'+(Number.isSafeInteger(t.seed)?' · Seed '+t.seed:'')+'</small>',
      hasMaster(t)?act('reference:'+t.id,'Source A')+act('asInfluence:'+t.id,'B · Cover')+act('asComposeInfluence:'+t.id,'B · Composer'):'',
      hasMaster(t)&&kind(t)==='cover'?download(master(t),'wav','↓ Cover WAV'):'',
      t.separation==='failed'?txt('Séparation interrompue · master conservé'):t.separation==='recovered'?txt('Pistes récupérées · séparation possiblement incomplète'):'',
      t.resumeIssue?txt(esc(t.resumeIssue)):t.pending?act('resume:'+t.id,'Reprendre · '+t.generated+' s'): '',t.files.includes('settings.json')?act('reuse:'+t.id,'Reprendre les réglages'):'',
      partitionShortcut(t,true),t.files.includes('plan.txt')?act('loadPlan:'+t.id,'→ Plan'):'',
      t.files.includes('score.abc')?act('score:'+t.id,'→ Partition ABC'):'',
      t.files.some(x=>x.startsWith('s_'))?act('tracks:'+t.id,'→ Mixeur'):'',act('deleteTake:'+t.id,['import','influence'].includes(t.mode)?'Supprimer la copie importée':t.mode==='separate'?'Supprimer la séparation':'Supprimer la génération','danger'))+row(...files)+'</div>'
  }
  const mixGain=value=>Math.max(-80,Math.min(12,Number(value)||0))
  function track(r,i){
    return `<div class="track" data-index="${i}">${'<label>Piste '+(i+1)+'<select data-key="src">'+srcList().map(([v,n])=>option(v,n,r.src)).join('')+'</select></label>'}
    ${['db','pan','offset'].map((k,j)=>'<label>'+['Gain dB','Pan ±1','Décalage s'][j]+'<input data-key="'+k+'" type="number" '+(k==='db'?'min="-80" max="12" ':'')+'step="0.01" value="'+esc(k==='db'?mixGain(r.db):r[k]||0)+'"></label>').join('')}
    ${['solo','mute'].map(k=>'<label class="check"><input data-key="'+k+'" type="checkbox" '+(r[k]?'checked':'')+'>'+k+'</label>').join('')}${act('remove:'+i,'×')}</div>`
  }
  let roll,abcState,context,playing=[],midiRevision=0
  function bindRoll(direct){
    const owner=direct?abcState:hiddenBuffer()?null:c,slot=$('#roll')
    $('#rollTitle').textContent=direct?'Piano roll · ABC':'Piano roll · MIDI indépendant'
    $('#rollHint').textContent=!owner?'Génère un MIDI multipiste ou importe un fichier pour ce morceau.':(direct?
      !flashScore(c.abc)?'Mélodie seule · écoute et export. ':'Les notes modifient directement l’ABC de l’éditeur. Pour le rendu, choisis « Utiliser dans Composer » ou « Utiliser pour le cover ». ':
      (dettatoRoll()?'Dettato':'MIDI')+' · Édition et export MIDI uniquement. ')+
      (direct?'L’instrument choisi sert à l’écoute du piano roll sur une sortie MIDI et à l’export MIDI. ':'')+
      'Double-clic pour ajouter ou supprimer une note. Glisse la note ou son bord droit pour la déplacer ou la redimensionner.'
    for(const id of ['saveMidi','hearMidi'])$('[data-act="'+id+'"]').disabled=!owner
    if(!owner||roll?.owner!==owner){
      roll?.dispose();roll=null;slot.replaceChildren()
      if(owner)roll=piano(slot,owner,notify,kind=>{
        if(kind==='abc'){
          previewNotes.stop();editorRevision++;delete c.autoScoreId
          c.abc=owner.score.text;shownScore=null
          const area=$('[data-key="abc"]')
          if(area)area.value=c.abc
          notify('Partition ABC mise à jour.')
        }else{
          if(kind==='instrument'&&previewNotes.playingMidi)previewNotes.stop('Instrument modifié. Relance la lecture MIDI.')
          if(direct&&kind==='instrument'){
            c.abcInstruments=owner.instruments
            changed()
            return
          }
          if(!c.pianoLink)c.pianoLink=pianoLink('draft')
          midiRevision++;c.pianoEdited=true
        }
        updateMidiOrigin();changed()
        clearTimeout(scoreTimer)
        scoreTimer=setTimeout(protect(()=>{if(tab===2&&!disposed)return showScore(true)}),160)
      },protect(playMidi),direct)
    }else if(!slot.children.length)roll.attach(slot)
    updateMidiOrigin()
    previewNotes.attach($('#roll .rollOutput'),roll?.cancelSeek)
  }
  function beginMidi(){
    const id=++midiRevision,editor=c,selection=selectionRevision,view=c.staffView,src=c.src
    return ()=>!disposed&&tab===2&&c===editor&&src===c.src&&view===c.staffView&&id===midiRevision&&selection===selectionRevision
  }
  function updateMidiOrigin(){
    const slot=$('#midiOrigin')
    if(!slot)return
    if(hasABC()&&!midiView()){
      slot.textContent=abcState?abcState.parts.length+' voix · ABC synchronisé':'Vérifie le texte ABC'
      return
    }
    const count=trackCount()
    slot.textContent=count?[c.pianoOrigin,count+' piste'+(count>1?'s':''),c.pianoEdited?'modifié':''].filter(Boolean).join(' · '):''
  }
  function canReplaceMidi(){
    const edited=c.pianoEdited??c.parts?.some(p=>p.notes.length)
    return !edited||confirm(hiddenBuffer()||hasABC()&&c.pianoLink?.kind==='draft'?
      'Remplacer les retouches MIDI conservées ? Pour les garder, annule et choisis « Exporter le MIDI conservé » dans les options avancées de partition.':
      'Remplacer les corrections du piano roll ? Exporte le MIDI au préalable pour les conserver.')
  }
  function replaceMidi(data,label,edited=false){
    if(!data.parts?.some(part=>part.notes.length))throw Error('Aucune note.')
    validateTempoMap(data.tempoMap)
    const fields={parts:data.parts,midiTempoMap:data.tempoMap,staffMeter:staffMeter(data.meter).name,
      pianoLink:pianoLink('import'),pianoOrigin:label,pianoEngine:'import',pianoEdited:edited,staffView:'midi'}
    adoptPiano({fields})
    draw();changed()
    notify($('#midiOrigin').textContent)
  }
  async function readPiano(take){
    const blob=await (await request(file(take.id+'/score.mid'))).blob()
    const src=midiParent(take)
    const label=(take.midiDigest?'Dettato':take.midiEngine||'MIDI')+' · '+take.id.slice(0,5)
    const data=await (await request(base()+'/import?type=midi',blob)).json()
    if(!data.parts?.some(part=>part.notes.length))throw Error('Aucune note.')
    validateTempoMap(data.tempoMap)
    const fields={parts:data.parts,midiTempoMap:data.tempoMap,staffMeter:staffMeter(data.meter).name,
      pianoLink:owner.has(src)?pianoLink('take',src,take.id):pianoLink('orphan','',take.id),
      pianoOrigin:owner.has(src)?label:label+' · MIDI indépendant, WAV absent',pianoEngine:take.midiDigest?'dettato':take.midiEngine||'midi',pianoEdited:false,staffView:'midi'}
    checkText(fields)
    return {fields}
  }
  async function loadPiano(take){
    const current=beginMidi(),score=c.abc
    const piano=await readPiano(take)
    if(!current()||score!==c.abc)return
    adoptPiano(piano)
    draw();changed()
    notify($('#midiOrigin').textContent)
  }
  function adoptPiano(piano,plan){
    checkText(piano.fields)
    const {prompt,abc,lyrics,seed,...rest}=c
    if(JSON.stringify({...rest,...piano.fields,plan:plan??c.plan,tab:tabs[2],seedBase:seed,seedLinked:linked('seed')}).length>524288)
      throw Error('Partition trop volumineuse pour le workflow.')
    previewNotes.stop()
    roll?.dispose();roll=null;midiRevision++
    const src=piano.fields.pianoLink.src
    if(piano.fields.pianoLink.kind==='orphan'){
      choose('',true)
    }else if(piano.fields.pianoLink.kind==='take'&&src&&partitionAudio()!==src&&owner.has(src)){
      choose(src,true)
      // Explicitly opening A's MIDI takes precedence over a previously
      // opened cover C, even if the source selector still shows A.
      if(partitionAudio()!==src){
        c.guideScope={id:uid(),src}
        piano.fields.pianoLink.guide=guideId(src)
      }
    }
    Object.assign(c,piano.fields)
  }
  const cutGrids=identity.cutGrids??=new Map()
  const waveCache=new Map()
  // Follow only the recorded ancestry of this insertion. On a cold reload
  // reconstruct from the original once, stopping at any cached source grid.
  function insertionSources(key,grids){
    const parents=[],seen=new Set()
    while(!seen.has(key)){
      seen.add(key)
      const take=takeOf(key)
      if(take?.flashEdit!=='insert'||key!==master(take)||!Number.isFinite(take.editStart))break
      const at=take.editStart,src=take.parent
      if(!owner.has(src)||seen.has(src))break
      const url=file(src),entry=grids.get(url),settings=c.rhythmGrids?.['insert:'+src]
      const options=JSON.stringify(settings)
      const snapshot=entry?.options===options?entry?.snapshot:null
      parents.push({at,snapshot,settings,load:signal=>buffer(src,signal),cache(value){
        if(grids.get(url)!==entry)return
        if(!entry&&grids.size>=32)grids.delete(grids.keys().next().value)
        grids.set(url,{view:entry?.view,snapshot:value,options})
      }})
      if(snapshot)break
      key=src
    }
    return parents
  }
  let mixVersion=0
  const stop=()=>{mixVersion++;playing.forEach(node=>node.stop());playing=[]}
  const audioContext=()=>context??=new AudioContext({sampleRate:48000})
  async function buffer(key,signal){
    const ctx=audioContext()
    const data=await (await request(file(key),null,signal)).arrayBuffer()
    return ctx.decodeAudioData(data)
  }
  async function listen(){
    stop();player.pause()
    const version=mixVersion
    const tracks=cleanRows(c.rows)
    const rows=tracks.filter(r=>!r.mute&&(!tracks.some(t=>t.solo)||r.solo))
    if(!rows.length)throw Error('Ajoute une piste audible.')
    await audioContext().resume()
    notify('Chargement du mix…')
    const buffers=[]
    for(const r of rows){buffers.push(await buffer(r.src));if(version!==mixVersion)return}
    for(const [i,row] of rows.entries()){
      const shift=Number(row.offset??0),b=buffers[i]
      if(!Number.isFinite(shift)||Math.abs(shift)>600||Math.trunc(shift*b.sampleRate)+b.length>600*b.sampleRate)
        throw Error('Le mix dépasse 600 s. Réduis le décalage ou coupe la piste.')
    }
    const now=context.currentTime+.1
    rows.forEach((r,i)=>{
      const node=context.createBufferSource(),split=context.createChannelSplitter(2),merge=context.createChannelMerger(2)
      node.buffer=buffers[i];node.connect(split);merge.connect(context.destination)
      for(let j=0;j<2;j++){
        const gain=context.createGain()
        gain.gain.value=10**(mixGain(r.db)/20)*Math.min(1,Math.max(0,1+(j?1:-1)*(r.pan||0)))
        split.connect(gain,j);gain.connect(merge,0,j)
      }
      node.start(now+Math.max(0,r.offset||0),Math.max(0,-r.offset||0));playing.push(node)
    })
    notify('Lecture du mix · relance pour entendre tes changements.')
  }
  async function showWave(el,audio,key){
    const g=el.getContext('2d')
    const label=text=>{
      g.fillStyle='#9fb9cd';g.font='23px system-ui';g.fillText(text,26,82)
    }
    if(!key){label('＋ Audio  ·  WAV, FLAC, MP3…');return}
    const url=file(key)
    const active=()=>!disposed&&el.isConnected&&audio.getAttribute('src')===url
    let seconds=0
    const duration=()=>Number.isFinite(audio.duration)&&audio.duration>0?audio.duration:seconds
    const editing=el.classList.contains('editWave')
    let selection=null
    const timeline=el.classList.contains('masterWave')?mastering?.track:null
    if(!editing&&!timeline)el.onclick=e=>{
      const bounds=el.getBoundingClientRect()
      if(!active()||!duration()||!bounds.width)return
      const fraction=Math.max(0,Math.min(1,(e.clientX-bounds.left)/bounds.width))
      audio.currentTime=duration()*fraction
      audio.ontimeupdate?.()
    }
    try{
      // Cache compact envelopes only, enough for the source and eight results.
      let data=waveCache.get(url)
      if(!data){
        data=await (await request(url+'?format=peaks')).json()
        if(!active())return
        if(waveCache.size>=9)waveCache.delete(waveCache.keys().next().value)
        waveCache.set(url,data)
      }
      seconds=data.seconds
      let grid=null
      if(el.classList.contains('flashCut')&&seconds>0){
        const {cutGrid}=await import('./cut-grid.js')
        if(!active())return
        const take=takeOf(key)
        const inserting=el.classList.contains('flashInsert')
        // Recover an EOF rounded to milliseconds by a previous Studio version.
        if(inserting&&c.cut>seconds&&c.cut===gridTime(seconds)){
          $('[data-key="cut"]').value=c.cut=seconds
        }
        const grids=inserting?(identity.insertGrids??=new Map()):cutGrids
        const tool=inserting?'insert':'cut'
        const parentKey=take?.flashEdit===tool&&key===master(take)?take.parent:null
        const parent=parentKey?grids.get(file(parentKey)):null
        // Compare file lengths, independently of the next insertion's controls.
        const added=inserting&&parentKey&&$('#insertAdded')
        if(added){
          const before=waveCache.get(file(parentKey))?.seconds??
            (parentKey.endsWith('/master.wav')?takeOf(parentKey)?.seconds:0)
          if(before>0){
            const format=t=>t.toFixed(3).replace('.',',')+' s'
            added.textContent=seconds>before?'WAV · +'+format(seconds-before)+
              (Number.isFinite(take.editStart)?' à '+format(take.editStart):''):'WAV · aucune durée ajoutée'
            added.classList.toggle('bad',seconds<=before)
          }
        }
        // Only compact manual overrides belong in the workflow. The analysis
        // and viewport stay local. Undo and reload read the saved values anew.
        const id=tool+':'+key,saved=c.rhythmGrids?.[id]
        const inherited=parentKey&&(c.rhythmGrids?.[tool+':'+parentKey]??parent)
        const fallback=inherited?.manualMeter?
          {manualMeter:true,meter:inherited.meter,compound:inherited.compound}:{}
        const previous=grids.get(url)
        const {manual,origin,freeIntro,fixed,bpm,manualMeter,meter,compound,snap,meterDetected}=saved??fallback
        const state={view:previous?.view,manual,origin,freeIntro,fixed,bpm,manualMeter,meter,compound,snap,meterDetected}
        if(inserting){
          state.options=JSON.stringify(saved)
          if(previous?.options===state.options)state.snapshot=previous?.snapshot
        }
        if(!previous&&grids.size>=32)grids.delete(grids.keys().next().value)
        grids.set(url,state)
        grid=cutGrid(el,audio,seconds,data.peaks,state,parent?.view,take?.editStart??0,
          inserting?{point:()=>c.cut,update:insertDuration,sources:()=>insertionSources(key,grids)}:null,settings=>{
            if(!active()||JSON.stringify(c.rhythmGrids?.[id])===JSON.stringify(settings))return
            if(inserting)state.options=JSON.stringify(settings)
            c.rhythmGrids={...c.rhythmGrids,[id]:settings}
            changed()
          })
      }
      const paint=()=>{
        if(!active())return
        if(grid)return grid.draw(g,selection?.position()??audio.currentTime)
        const w=el.width,h=el.height,mid=h/2
        const time=selection?.position()??audio.currentTime
        const cursor=Math.min(w-2,time/((editing?seconds:duration())||1)*w)
        g.clearRect(0,0,w,h)
        data.peaks.forEach((peak,i)=>{
          const height=peak*(mid-4)
          g.fillStyle=i<cursor?'#eee0a1':'#77d5c2'
          g.fillRect(i,mid-height,1,1+height*2)
        })
        selection?.overlay(g,w,h)
        g.fillStyle='#fff';g.fillRect(cursor,5,2,h-10)
      }
      if(editing&&seconds>0&&active()){
        selection=editWave=editSelection(el,audio,seconds,{grid,
          context:audioContext,load:signal=>buffer(key,signal),paint,report:notify,
          original:signal=>buffer(takeOf(key).parent,signal),joinAt:takeOf(key)?.editStart??0,
          inserted:takeOf(key)?.flashEdit==='insert'&&key.endsWith('/master.wav'),
          insertComparison:c.editFamily==='flash'&&c.flashEdit==='insert'&&
            takeOf(key)?.flashEdit==='insert'&&key.endsWith('/master.wav'),
          save(a,b){c.start=a;c.end=b;updateEditAction();changed()},
          setPoint(t){c.cut=grid?grid.snap(t):editTime(t,seconds);changed();return c.cut},
          onRefresh:updateEditAction
        })
        updateEditAction()
      }
      if(timeline)selection=timeline.attach(el,paint)
      else audio.ontimeupdate=paint
      paint()
    }catch{if(active())label('Forme d’onde indisponible')}
  }
  function editTime(t,seconds=Infinity){
    const limit=Math.min(600,seconds)
    const frames=Math.min(Math.round(Math.max(0,t)*12.5),Math.floor(limit*12.5+1e-8))
    return gridTime(frames*.08)
  }
  function choose(key,automatic=false){
    if(!automatic)selectionRevision++
    const sourceChanged=c.src!==key
    if(sourceChanged){
      clearSongText()
      delete c.insertTiming
      if(c.insertUnit==='bars')c.insertLength=0
      Object.assign(c,{start:0,end:0,cut:0,editDuration:0,editLength:0})
    }
    editWave?.dispose();editWave=null
    stop();player.pause();c.src=key
    if(sourceChanged&&tab===2&&['score','partition'].includes(c.mode))c.mode=scoreMode()
    if(key)player.src=file(key)
    else {player.removeAttribute('src');player.load();player.ontimeupdate=null}
    $('#src').value=key||''
  }
  // Follow only the result of this editor's own insertion. The submitted
  // words now belong to the WAV. Later edits remain a separate draft.
  function chooseInsertion(take,submittedLyrics){
    const key=master(take),{cut,editLyrics,editNextLine,editHissy,insertLength,insertCaption,insertInstrumental}=c
    const timing=validInsertTiming(c)?{...c.insertTiming,src:key,replay:true}:null
    const grid=c.rhythmGrids?.['insert:'+c.src]
    const grids=identity.insertGrids,view=grids?.get(file(c.src))?.view
    choose(key,true)
    Object.assign(c,{cut,editLyrics,editNextLine,editHissy,insertLength,insertCaption,insertInstrumental,
      songTextKey:key,importLyrics:submittedLyrics})
    c.editLyricsChanged=lyricsDiffer()
    if(timing)c.insertTiming=timing
    if(grid)c.rhythmGrids={...c.rhythmGrids,['insert:'+key]:{...grid}}
    // Keep the visible seconds and pixel scale when the WAV gets longer.
    // A fully zoomed-out view should still show the complete result.
    if(view?.factor>1&&take.seconds>view.span){
      if(grids.size>=32)grids.delete(grids.keys().next().value)
      grids.set(file(key),{view:{...view,factor:take.seconds/view.span}})
    }
    player.addEventListener('loadedmetadata',()=>{
      if(!disposed&&c.src===key&&c.cut===cut&&player.currentTime===0&&cut>0&&cut<=player.duration)
        player.currentTime=cut
    },{once:true,signal:lifetime.signal})
  }
  function tracks(id){
    const t=state.takes.find(t=>t.id===id)
    const stems=t?.files.filter(f=>f.startsWith('s_')&&f.endsWith('.wav'))
    if(!stems?.length)throw Error('Sépare d’abord les pistes ou choisis une génération déjà séparée.')
    stop()
    c.rows=stems.map(f=>({src:t.id+'/'+f}));tab=4;c.mode='mix';draw()
  }
  function checkInfluence(composer){
    const ref=refSettings(composer)
    const wired=ref.influenceSrc==='@source'&&api.isConnected('audio')
    if(usesStyle(composer)){
      if(!ref.influenceSrc)return
      if(!wired&&!owner.has(influenceKey(composer)))throw Error('Choisis une référence Style disponible ou retire-la.')
      const start=ref.styleAuto?0:ref.styleStart
      if(!Number.isFinite(start)||start<0)throw Error('Vérifie le début de l’extrait Style.')
      if(!wired&&peaksKey===influenceKey(composer)&&Math.floor(start*100)+300>Math.floor(peaks.seconds*100+1e-8))
        throw Error('Il faut au moins trois secondes de référence Style après le début choisi.')
      return
    }
    if(!ref.influence)return
    if(!wired&&!owner.has(influenceKey(composer)))throw Error('Choisis la référence B ou règle son influence sur 0 %.')
    if(!ref.influenceFull&&(!(ref.influenceSeconds>=1)||!(ref.influenceStart>=0&&ref.influenceStart<600)))throw Error('Vérifie le début et la durée de l’extrait B.')
    if(!ref.influenceFull&&!wired&&peaksKey===influenceKey(composer)&&ref.influenceStart+1>peaks.seconds)throw Error('Place le début de B au moins une seconde avant la fin.')
  }
  function nextSpin(){
    if(!spin||disposed||!host.isConnected)return
    spinToken=uid()
    const lines=(c.variations||'').split('\n').filter(x=>x.trim())
    const variations=lines.length?lines[spin.index++%lines.length]:''
    try{
      checkComposeScore()
      checkInfluence(true)
      // Only the queued copy is a one-take batch.
      spin.selection=selectionRevision
      submit({mode:'compose',batch:1,variations,spinId:spinToken,seedMode:'randomize'})
    }catch(error){spin=null;draw();throw error}
  }
  let deleting=false
  async function removeFiles(action,id){
    if(deleting)return
    const song=whole(),project=c.project,all=action==='deleteTake'
    const t=all?state.takes.find(v=>v.id===id):takeOf(song)
    if(!t)throw Error('Actualise l’historique.')
    const keys=all?t.files.map(f=>id+'/'+f):action==='deleteStem'?[c.src]:stemsOf(song).map(([k])=>k)
    const groups={}
    if(all)groups[id]=t.files
    else for(const k of keys){
      if(!isStem(k))throw Error('Sélectionne une piste séparée.')
      const [tid,name]=k.split('/')
      groups[tid]??=[]
      groups[tid].push(name)
    }
    const label=t.title+' · '+t.id.slice(0,5)
    const info=all?[
      'Supprimer définitivement du disque « '+label+' » ?',
      new Date(t.time*1000).toLocaleString()+' · '+t.mode,
      'Tout le dossier de cette génération sera supprimé, y compris les fichiers associés.',
      t.files.join(', '),
      ['import','influence'].includes(t.mode)?'Le fichier d’origine sur ton ordinateur reste intact.':'',
      'Les rendus autonomes qui ont leur propre master sont conservés.'
    ]:[
      'Supprimer définitivement du disque '+(keys.length===1?'cette piste':'ces '+keys.length+' pistes séparées')+' ?',
      label,
      keys.map(k=>short(k.split('/')[1])+' · '+k.slice(0,5)).join(', '),
      'Les transcriptions en cache de ces pistes seront aussi supprimées.',
      hasMaster(t)?'Le morceau entier sera conservé.':''
    ]
    const removed=new Set(all?[id]:[])
    const guide=c.guideTake||c.autoScoreId||c.guideScope?.id
    const warn=ids=>[
      ids.has(guide)&&hasABC()?'La partition associée sera retirée de l’éditeur, modifications comprises.':'',
      ids.has(c.pianoLink?.take)?'Le MIDI associé sera retiré du piano roll, modifications comprises.':''
    ].filter(Boolean)
    deleting=true;refreshId++
    try{
      const payload={action:all?'take':'stems',groups,pending:!!t.pending}
      const send=async body=>(await request(base()+'/delete',new Blob([JSON.stringify(body)],{type:'application/json'}))).json()
      // A distinct action also fails closed with older servers.
      const preview=await send({action:'preview',groups,stems:!all})
      if(disposed||c.project!==project)return
      if(!Array.isArray(preview.linked))throw Error('Actualise le Studio pour vérifier les fichiers rattachés.')
      payload.confirmLinked=preview.linked
      payload.confirmExtras=preview.extras||{}
      for(const [tid,files] of Object.entries(payload.confirmExtras)){
        removed.add(tid)
        info.push('Dernière piste de la séparation '+tid.slice(0,5)+' · fichiers également supprimés · '+files.join(', '))
      }
      const names={partition:'Partition',transcribe:'Transcription ABC',separate:'Pistes séparées',midi:'MIDI',asr:'Paroles'}
      if(preview.linked.length){
        const list=preview.linked.map(t=>'• '+(t.pending?'Reprise en attente':names[t.mode]||t.mode)+' · '+t.title+' · '+t.id.slice(0,5)+' · '+t.files.join(', '))
        info.push('Seront également supprimés avec cet audio\n'+list.join('\n'))
        for(const t of preview.linked){
          removed.add(t.id)
          keys.push(...t.files.map(n=>t.id+'/'+n))
        }
      }
      info.push(...warn(removed))
      const rows=c.rows.filter(r=>keys.includes(r.src)).length
      if(rows)info.push(rows===1?'Une piste sera aussi retirée du mixeur actuel.':rows+' pistes seront aussi retirées du mixeur actuel.')
      if(!confirm(info.filter(Boolean).join('\n\n')))return
      stop();player.pause()
      let reply=await send(payload)
      if(disposed||c.project!==project)return
      if(reply.linked)throw Error('Les fichiers rattachés ont changé. Vérifie la liste et réessaie.')
      if(reply.affected){
        const list=reply.affected.map(d=>'• '+d.title+' · '+d.id.slice(0,5)+' ('+d.role+')')
        if(!confirm(['Cette suppression empêchera les reprises suivantes',...list,
            'Supprimer quand même les fichiers et rendre ces reprises impossibles ?'].join('\n\n')))return
        reply=await send({...payload,confirmResumes:reply.affected})
        if(disposed||c.project!==project)return
        if(reply.linked||reply.affected)throw Error('La liste des reprises a changé. Vérifie les fichiers avant de réessayer.')
      }
      if(reply.unlisted){
        if(confirm('Suppression annulée. Réintégrer ces pistes dans l’historique sans supprimer de fichier ?\n\n'+reply.unlisted.join(', '))){
          await send({...payload,confirmLinked:[],recover:reply.unlisted})
          if(disposed||c.project!==project)return
          await refresh(true)
          notify('Pistes récupérées. Vérifie les fichiers avant de relancer la suppression.')
        }
        return
      }
      if(keys.includes(c.src)){
        // A cover can still own the open ABC after its input A is removed.
        const rendered=hasABC()&&c.guideScope?.src===c.src&&c.guideScope.master
        if(rendered&&owner.has(rendered)&&!keys.includes(rendered)){
          followRenderedMaster(c.src)
        }else choose(song&&!keys.includes(song)?song:'')
      }
      for(const key of keys)waveCache.delete(file(key))
      const gone=new Set(keys)
      pruneAttachments(key=>gone.has(key),id=>removed.has(id))
      await refresh(true)
      if(disposed||c.project!==project)return
      commit()
      if(reply.cleanup&&state.cleanup?.length){
        notify('Suppression enregistrée. Nettoyage en attente dans Historique.',true)
        return
      }
      notify(all?'Dossier supprimé du disque · '+label:(keys.length===1?'Piste supprimée du disque':keys.length+' pistes supprimées du disque')+' · '+label)
    }finally{deleting=false}
  }
  // The graph can hold a second copy of deleted files. Only clear buffers
  // with an explicit owner. Pasted ABC and MIDI imports have no take ID.
  function pruneAttachments(goneAudio,goneTake){
    let dirty=false
    const missing=key=>!!key&&key!=='@source'&&goneAudio(key)
    const removed=id=>!!id&&goneTake(id)
    for(const ref of [c,c.composeInfluence]){
      if(!missing(ref.influenceSrc))continue
      ref.influenceSrc='';ref.influence=0;ref.influenceStart=0;dirty=true
      ref.styleStart=0
    }
    if(missing(c.alt)){c.alt='';dirty=true}
    const rows=c.rows.filter(r=>!missing(r.src))
    if(rows.length!==c.rows.length){c.rows=rows;dirty=true}
    if(missing(wordTrack?.src)||removed(wordTrack?.id)){wordTrack=null;wordsRevision++}
    const link=c.pianoLink
    const clearGuide=removed(c.guideTake||c.autoScoreId)||missing(c.guideScope?.master)
    const clearPiano=removed(link?.take)||(link?.kind==='take'&&missing(link.src))
    if(clearGuide){
      editorRevision++;setGuideScope();delete c.autoScoreId
      if(!linked('abc')){
        c.abc='';c.scoreSource='audio'
        if(c.composeScore==='abc')c.composeScore='auto'
      }
      if(link?.kind==='import')link.guide=''
      dirty=true
    }
    if(link?.kind==='import'&&missing(link.src)){
      c.pianoLink=pianoLink('import','');dirty=true
    }
    if(clearPiano){
      midiRevision++;c.staffView='abc';dirty=true
      for(const field of ['pianoLink','parts','midiTempoMap','staffMeter','pianoEngine','pianoOrigin','pianoEdited'])delete c[field]
    }
    if(clearGuide||clearPiano){
      previewNotes.stop();clearLayout();roll?.dispose();roll=null;shownScore=null
    }
    if(removed(c.resumeId)){delete c.resumeId;if(c.mode==='resume')c.mode='cover';dirty=true}
    return dirty
  }
  function pruneInventory(){
    // A temporarily unreadable manifest is not proof of deletion.
    const unavailable=new Set(state.skipped||[])
    const live=new Set([...state.takes.map(t=>t.id),...unavailable])
    const missing=key=>!owner.has(key)&&!unavailable.has(key.split('/')[0])
    let dirty=false
    if(c.src&&missing(c.src)){
      if(!followRenderedMaster(c.src))choose('')
      dirty=true
    }
    return pruneAttachments(missing,id=>!live.has(id))||dirty
  }
  const takeStamp=data=>JSON.stringify([data.skipped,data.cleanup,data.takes.map(t=>[t.id,t.files,t.pending,t.autoMidi,t.spinId,t.separation,t.resumeIssue,t.originMode])])
  const audioItems=data=>data.takes.flatMap(t=>t.files.filter(n=>n.endsWith('.wav')&&!isVariationRaw(t,n)).map(n=>[t.id+'/'+n,t.title+' · '+short(n)+' · '+t.id.slice(0,5)]))
  function editorState(mode){
    if(mode==='partition'||mode==='midi')return JSON.stringify([c.src,linked('audio'),mode==='midi'?c.midi||'dettato':c.sheetModel])
    const keys=mode==='transcribe'?['transpose','octave','melody','scoreSource','sheetModel']:
      ['prompt','lyrics','instrumental','language','bpm','keyscale','timesignature','caption','duration',
       'natural','composeScore','seed','seedMode','model','loraLM','loraLMStrength','depth','planSampling','abcSampling']
    if(mode==='cover')keys.push('coverMethod')
    return JSON.stringify(keys.map(k=>c[k]))
  }
  // A slow /list must finish before the next timer tick can supersede it.
  // Manual refreshes still take precedence over a stale automatic request.
  let activeRefresh=0
  async function refresh(force=false,auto=false,scan=false){
    if(auto&&(deleting||activeRefresh))return
    const id=activeRefresh=++refreshId
    try{return await refreshInventory(force,auto,scan,id,c.project)}
    finally{if(activeRefresh===id)activeRefresh=0}
  }
  async function refreshInventory(force,auto,scan,id,project){
    const jobAtPoll=submission,query=new URLSearchParams()
    if(scan)query.set('scan','1')
    if(jobAtPoll)query.set('launch',jobAtPoll.id)
    const data=await (await request(base()+'/list'+(query.size?'?'+query:''))).json()
    if(disposed||id!==refreshId||project!==c.project)return
    const signature=takeStamp(data)
    const changed=stamp!==signature
    const assetsChanged=JSON.stringify([data.models,data.shared,data.tools,data.demucs,data.sheet,data.ffmpeg])!==JSON.stringify([state.models,state.shared,state.tools,state.demucs,state.sheet,state.ffmpeg])
    // DEV23 projects may only have guideTake. Capture its parent while
    // it is still known, including when a second card deletes that WAV.
    let cleaned=false
    if(hasABC()&&c.guideTake&&!c.guideScope){
      const take=state.takes.find(t=>t.id===c.guideTake)||data.takes.find(t=>t.id===c.guideTake)
      const recording=take&&take.mode!=='score'&&midiParent(take)
      if(recording){
        c.guideScope={id:'',src:recording,master:recording}
        cleaned=true
      }
    }
    const previous=state.takes.find(t=>t.id===data.takes[0]?.id)
    const isResult=!previous||previous.files.length<data.takes[0].files.length||(previous.pending&&!data.takes[0].pending)
    state=data
    updateLiveSeed()
    if(state.status!==last){last=state.status;if(last&&!submission)notify(last)}
    followRun(jobAtPoll,data)
    for(const button of studio.querySelectorAll('[data-act^="resume:"]')){
      const take=data.takes.find(t=>t.id===button.dataset.act.slice(7))
      if(take?.pending)button.textContent='Reprendre · '+take.generated+' s'
    }
    if(!force&&!changed){if([0,1,3,4,5,8].includes(tab)&&assetsChanged&&!root.activeElement)draw();return}
    const previousItems=items
    items=audioItems(data)
    indexSongs()
    for(const [key] of previousItems)if(!owner.has(key))waveCache.delete(file(key))
    const top=state.takes[0]
    // Match the exact queued action, even when another job finished first.
    const job=pendingEditor
    const rendered=job?.autoScore
    const result=job&&state.takes.find(t=>!t.pending&&t.mode===job.mode&&t.editorRequest===job.id&&
      (!job.target||t.parent===job.target)&&(!rendered||t.files.includes('score.abc')))
    let applied=false
    if(result){
      const current=()=>!disposed&&id===refreshId&&project===c.project&&pendingEditor===job
      const unchanged=()=>job.revision===editorRevision&&job.tab===tab&&job.controls===editorState(job.mode)&&
        job.abc===c.abc&&job.plan===c.plan&&(rendered||job.src===c.src)&&job.selection===selectionRevision&&
        (!job.piano||job.midiRevision===midiRevision)
      const needsScore=!['plan','midi'].includes(result.mode)
      try{
        const plan=['score','plan'].includes(result.mode)?await readText(result.id+'/plan.txt'):null
        const score=needsScore?checkedABC(await readText(result.id+'/score.abc'),!job.openABC):null
        // Opening an ABC is not permission to undo later edits or selection
        // changes. The completed take remains available in History.
        const canApply=()=>!(needsScore&&linked('abc'))&&unchanged()&&
          (!rendered||job.replaceABC||score?.trim()===job.abc?.trim())
        const piano=result.mode==='midi'&&current()&&canApply()?await readPiano(result):null
        if(disposed||id!==refreshId||project!==c.project)return
        if(current()){
          if(!canApply()){
            notify(needsScore&&linked('abc')?'Partition dans Historique. Débranche l’entrée ABC pour la charger.':
              'Résultat enregistré dans Historique.')
          }else{
            if(piano){
              adoptPiano(piano,plan)
              openPartition()
            }
            if(!piano&&job.target&&job.target!==partitionAudio()&&owner.has(job.target))choose(job.target)
            if(rendered&&tab===2&&result.mode!=='cover'&&c.src!==master(result))choose(master(result),true)
            if(score!==null){
              if(job.openABC){
                // Stop the old preview and retire pending imports without
                // deleting the independent MIDI buffer or its saved take.
                previewNotes.stop()
                editorRevision++;midiRevision++
                roll?.dispose();roll=null;shownScore=null
              }
              c.staffView='abc'
              // Audio renders update the local guide without navigating.
              // Follow Composer's master only if the user stayed on the same selection.
              if(rendered&&job.replaceABC&&result.mode==='compose'&&tab===1&&
                 job.selection===selectionRevision&&c.src!==master(result))choose(master(result),true)
              if(!rendered||job.replaceABC){
                c.abc=score
                // The exported ABC already includes these shifts. Consume them
                // once for editor covers, preserving settings edited mid-run.
                if(result.mode==='cover'&&job.abcShifts){
                  for(const k of ['transpose','octave'])if(c[k]===job.abcShifts[k])c[k]=0
                }
                // A cover keeps A selected. Do not display A's previous MIDI
                // as if it were the transcription of the freshly rendered mix.
                const scopedMaster=rendered&&c.src!==master(result)?master(result):
                  !rendered&&result.mode!=='score'&&result.parent&&result.parent!==c.src?result.parent:''
                setGuideScope(scopedMaster||result.mode==='score'?result.id:'')
                c.guideTake=result.id
                const recording=rendered?master(result):result.mode==='score'?'':result.parent
                if(recording)c.guideScope={id:scopedMaster?result.id:'',src:c.src||'',master:recording}
              }
              if(rendered){
                if(job.replaceABC)c.autoScoreId=result.id
                const detail=tab===2?'Partition et piano roll ABC chargés.':
                  job.replaceABC?'Partition ABC mise à jour.':'Partition ABC disponible dans Partition.'
                // The score can arrive before stem separation finishes, or
                // after the server has already acknowledged completion.
                if(musicRender(result.mode)&&submission?.changes.editorRequest===job.id){
                  submission.scoreMessage=detail
                  notify(detail)
                }else notify(musicRender(result.mode)?generationDone(detail):detail)
              }else{
                delete c.autoScoreId
                if(job.openABC)notify('Partition chargée. Tu peux l’utiliser pour le cover ou dans Composer.')
                if(result.mode==='transcribe'){
                  const full=flashScore(score)
                  c.scoreSource=full?'abc':'audio'
                  if(!full&&c.composeScore==='abc')c.composeScore='auto'
                  c.transpose=c.octave=0
                }
                openPartition()
              }
            }
            if(plan!==null&&(!job.openABC||job.plan===c.plan))c.plan=plan
            applied=true
          }
        }
      }catch(error){
        if(disposed||id!==refreshId||project!==c.project)return
        if(current())notify('Éditeur inchangé. '+error.message+' · Résultat disponible dans Historique.',true)
      }
      if(current())pendingEditor=null
    }
    // Match the graph's last output even when several endings arrive
    // between polls. A user selection always takes precedence.
    let insertResult=false
    if(resultRequest?.mode==='retake'&&resultRequest.project===project&&
       resultRequest.selection===selectionRevision&&resultRequest.tab===tab){
      const lastEnding=state.takes.find(t=>t.mode==='retake'&&t.resultRequest===resultRequest.id&&
        t.retakeIndex===t.retakeCount&&!t.pending&&hasMaster(t))
      if(lastEnding){
        insertResult=tab===3&&editPoint()&&c.flashEdit==='insert'&&lastEnding.flashEdit==='insert'&&
          lastEnding.parent===c.src&&typeof resultRequest.insertLyrics==='string'
        if(insertResult)chooseInsertion(lastEnding,resultRequest.insertLyrics)
        else choose(master(lastEnding),true)
        resultRequest=null
        applied=true
      }
    }
    if(auto&&stamp&&changed&&top&&isResult&&(!top.influenced||isComposition(top))&&top.mode!=='influence'){
      // A separation belongs to its original recording. Never pick an
      // arbitrary stem just because it comes first in the directory.
      // Cover results have their own player. Keep A until an explicit selection.
      const sameLaunch=composeRequest&&top.composeRequest===composeRequest.id&&
        composeRequest.project===project&&composeRequest.selection===selectionRevision&&tab===1
      const ownAction=resultRequest&&resultRequest.mode!=='retake'&&top.resultRequest===resultRequest.id&&resultRequest.project===project&&
        resultRequest.selection===selectionRevision&&resultRequest.tab===tab&&
        (top.mode!=='separate'||JSON.stringify(c.rows)===resultRequest.rows)
      if(kind(top)!=='cover'&&(isComposition(top)?sameLaunch:ownAction)){
        if(hasMaster(top)){
          const listening=tab===1&&isComposition(top)&&!player.paused&&player.closest('.guidedResult')
          if(!listening&&c.src!==master(top))choose(master(top),isComposition(top))
        }
        else if(top.mode==='separate'&&owner.has(top.parent))selectAudio(top.parent)
        else if(top.files.includes('preview.wav'))choose(top.id+'/preview.wav',isComposition(top))
      }
      if(top.pending&&top.files.includes('preview.wav'))notify(top.mode==='compose'?'Aperçu disponible dans Composer.':'Aperçu disponible dans l’onglet Historique.')
      if(ownAction&&top.mode==='separate'&&top.files.some(n=>n.startsWith('s_'))&&!c.rows.length)tracks(top.id)
    }
    if(spin){
      const done=state.takes.find(t=>t.mode==='compose'&&t.spinId===spinToken&&!t.pending&&hasMaster(t))
      if(done){
        if(tab===1&&spin.selection===selectionRevision){
          if(c.src!==master(done))choose(master(done),true)
          player.play().catch(()=>{})
        }
        nextSpin()
      }
    }
    const initialList=!stamp
    stamp=signature
    cleaned=pruneInventory()||cleaned
    if(initialList&&c.src==null&&songs.size&&!pendingEditor?.connected)choose([...songs.keys()].find(k=>takeOf(k)?.mode!=='influence'&&kind(takeOf(k))!=='cover'&&(!takeOf(k)?.influenced||isComposition(takeOf(k))))||'')
    draw(auto,insertResult)
    // On remount (including Ctrl+Z/Y), setParams would record an edit
    // and destroy the redo stack. Persist on the next action instead.
    if(applied||(!initialList&&(cleaned||(auto&&changed&&!spin&&top&&!top.pending&&!submission))))commit()
  }
  const readText=async key=>{
    const text=await (await request(file(key))).text()
    return key.endsWith('.abc')?scoreLF(text):text
  }
  function pick(type,callback){
    const input=$('#upload')
    input.value='';input.accept=type
    input.onchange=protect(async()=>{if(input.files[0]&&await callback(input.files[0])!==false)changed()})
    input.click()
  }
  function preparedSettings(data,project){
    const fail=()=>{throw Error('Réglages de projet non valides.')}
    if(!data||typeof data!=='object'||Array.isArray(data)||typeof project!=='string'||!/^[a-f0-9]{32}$/.test(project))fail()
    for(const k of ['abc','prompt','lyrics','title','plan','variations','src','alt','keyscale','language','coverLanguage','loraLM','loraDiT'])
      if(data[k]!=null&&typeof data[k]!=='string')fail()
    checkText(data)
    if(data.composeInfluence!=null&&(typeof data.composeInfluence!=='object'||Array.isArray(data.composeInfluence)))fail()
    const next=studioSettings({...data,project})
    if(next.mode==='resume'){
      // A settings replay starts an ordinary job. Only the Resume button
      // queues saved codes, with a specific take ID.
      next.mode=next.resumeKind||(next.composerResume?'compose':next.coverFormat?'cover':'retake')
      if(!['cover','compose','retake'].includes(next.mode))fail()
    }
    for(const k of ['studio','resumeId','resumeKind','composerResume','coverFormat','cutSamples','targetSeconds','lmComplete','seedLinked','seedBase'])delete next[k]
    if(!Object.hasOwn(modes,next.mode)||!Number.isSafeInteger(next.seed)||next.seed<0)fail()
    if(!Array.isArray(next.rows)||next.rows.length>24)fail()
    next.rows=cleanRows(next.rows)
    if(next.rows.some(r=>!r||typeof r.src!=='string'||!/^[0-9a-f]{32}\/[a-z0-9_-]+\.wav$/.test(r.src)))fail()
    if(next.themes!=null&&(!Array.isArray(next.themes)||next.themes.some(v=>typeof v!=='string')))fail()
    validateTempoMap(next.midiTempoMap)
    if(next.parts!=null&&(!Array.isArray(next.parts)||
       next.parts.some(p=>!p||!Array.isArray(p.notes)||p.notes.length>8000||p.notes.some(n=>!Array.isArray(n)||n.length<3||
         !n.every(Number.isFinite)||!Number.isInteger(n[2])||n[0]<0||n[1]<=n[0]||n[1]>601||n[2]<0||n[2]>127))))fail()
    if(next.parts?.reduce((n,p)=>n+p.notes.length,0)>32000)fail()
    for(const k of ['abcSampling','musicSampling','planSampling'])
      if(!Array.isArray(next[k])||next[k].length!==5||!next[k].every(Number.isFinite))fail()
    for(const ref of [next,next.composeInfluence])if(typeof ref.influenceSrc!=='string')fail()
    const {prompt,lyrics,abc,seed,...rest}=next
    if(JSON.stringify({...rest,tab:tabs[tab],seedBase:seed,seedLinked:false}).length>524288)fail()
    return next
  }
  function applySettings(next,keepRoll=false){
    if(!keepRoll||next.abc!==c.abc)abcState=null
    loadRevision++;editorRevision++;clearSongText()
    forgetRun()
    pendingEditor=null;composeRequest=null;resultRequest=null;spin=null
    if(!keepRoll){roll?.dispose();roll=null}
    if(!owner.has(next.src))next.src=''
    if(!owner.has(next.alt))next.alt=''
    next.rows=next.rows.filter(r=>owner.has(r.src))
    // SpaghUI ignores writes to connected parameters. Keep their local
    // fallback in sync with what will actually return after disconnection.
    for(const k of ['lyrics','abc','prompt','seed'])if(linked(k))next[k]=c[k]
    wordTrack=null
    if(keepRoll){
      // Keep the editor object and its per-track undo stacks alive.
      for(const key of Object.keys(c))if(!Object.hasOwn(next,key))delete c[key]
      Object.assign(c,next)
    }else c=next
    pruneInventory()
    choose(c.src);draw()
  }
  async function openProject(data){
    const next=preparedSettings(data,data?.project)
    const ticket=++loadRevision
    const inventory=await (await request(base(next.project)+'/list')).json()
    if(disposed||ticket!==loadRevision)return
    if(!Array.isArray(inventory?.takes)||!inventory.tools||!Array.isArray(inventory.models))
      throw Error('Historique du projet indisponible.')
    const list=audioItems(inventory),signature=takeStamp(inventory)
    // Commit the project and its inventory together only after both succeeded.
    refreshId++
    if(next.project!==c.project){
      exporting?.controller.abort()
      images=[];waveCache.clear();peaks=null;peaksKey=''
    }
    // Explicitly opening a project restores its saved presets even if a
    // different chain for this same project was edited in this browser.
    mastering?.dispose()
    mastering=null
    if(next.masteringState?.version===1)saveMastering(next,next.masteringState)
    else recoverMastering(next)
    identity.masteringProject=next.project
    state=inventory;items=list;stamp=signature;last=inventory.status||''
    indexSongs()
    applySettings(next)
    commit()
    notify('Projet chargé.')
  }
  studio.onpaste=e=>{
    const t=e.target
    if(t.dataset.key!=='abc'||!e.clipboardData)return
    const value=t.value.slice(0,t.selectionStart)+scoreLF(e.clipboardData.getData('text/plain'))+t.value.slice(t.selectionEnd)
    try{validateABC(value)}catch(error){e.preventDefault();notify(error.message,true);return}
    if(value!==c.abc&&t.selectionStart===0&&t.selectionEnd===t.value.length)setGuideScope(uid())
  }
  const insertInput=t=>editPoint()&&c.flashEdit==='insert'&&(t.dataset.key==='cut'||t.dataset.key==='insertBars')
  function commitInsertInput(t){
    const key=t.dataset.key,value=Number(t.value)
    if(value===c[key])return
    if(key==='cut'){
      c.cut=editWave?.snapPoint?.(value)??editTime(value,editWave?.seconds)
      if(t.value!=='')t.value=c.cut
    }else c.insertBars=value
    editWave?.update()
    updateEditAction()
    changed()
  }
  // Firefox can omit change after two identical steps snapped back to the
  // same value. Reconcile the raw number before the next control gets focus.
  studio.addEventListener('blur',({target:t})=>{
    if(insertInput(t)&&main.contains(t))commitInsertInput(t)
  },true)
  studio.oninput=({target:t,isComposing})=>{
    if(insertInput(t)){
      // Typing intermediate digits only previews the new duration. Commit
      // both numeric fields on change so retyping the same count is a no-op.
      editWave?.update()
      updateEditAction()
      return
    }
    if(tab===1&&t.closest('#customMeter')){
      c.timesignature=t.value.trim()
      if(!isComposing)changed(350)
      return
    }
    if(t.dataset.key==='timesignature'){
      const label=$('#customMeter'),custom=t.value==='custom'
      label.style.display=custom?'':'none'
      if(custom){
        const input=label.querySelector('input')
        c.timesignature=input.value.trim()
        changed(350)
        return
      }
    }
    if(t.dataset.key==='abc'&&t.value.length>262144){
      t.value=c.abc||''
      notify('Partition trop longue pour l’entrée ABC (262 144 caractères maximum).',true)
      return
    }
    if(['abc','plan'].includes(t.dataset.key))editorRevision++
    if(t.dataset.key==='lyrics'){
      wordsRevision++
      if(wordTrack){
        wordTrack=null
        if($('#words')){player.ontimeupdate=null;$('#words').replaceChildren()}
      }
    }
    if(!isComposing&&(t.id==='title'||t.dataset.sample||t.dataset.key))changed(350)
    if(t.id==='title')c.title=t.value
    if(t.dataset.sample)c[t.dataset.sample][+t.dataset.i]=Number(t.value)
    const key=t.dataset.key
    if(!key)return
    if(key==='seedMode'&&c.seedMode==='randomize'&&t.value!=='randomize'){
      const shown=Number($('#liveSeed')?.value)
      if(Number.isSafeInteger(shown))c.seed=shown
    }
    if(key==='seed'||key==='seedMode')c.seedSeries=uid()
    if(key==='abc'){
      previewNotes.stop();abcState=null
      roll?.dispose();roll=null
      $('#roll')?.replaceChildren()
    }
    if(t.type==='range')t.nextElementSibling.textContent=key==='coverAbcFidelity'?fidelityLabel(t.value):t.value+' %'
    if(key==='abc'){
      delete c.autoScoreId;c.staffView='abc';clearLayout();shownScore=null
      $('#sheet').hidden=true
      $('#page').replaceChildren()
      scoreTimer=setTimeout(protect(async()=>{if(tab===2&&!disposed)await showScore()}),500)
    }
    const ix=t.closest('.track')?.dataset.index
    const target=ix==null?fieldState(key):c.rows[+ix]
    if(['coverSolver','composeSolver','editSolver'].includes(key)&&c[key]!==t.value){
      const steps=key.replace('Solver','Steps')
      c[steps]=defaultSteps(t.value)
      $('[data-key="'+steps+'"]').value=c[steps]
    }
    if(ix!=null&&key==='db')target.db=mixGain(t.value)
    else if(key==='editNextLine'&&t.value==='')target[key]=''
    else if(key==='influence')target.influence=Number(t.value)/10
    else target[key]=t.type==='checkbox'?t.checked:['number','range'].includes(t.type)?Number(t.value):t.value
    if(['editCaption','importLyrics','editLyrics','editNextLine','insertCaption','insertInstrumental'].includes(key))importRevision++
    if(key==='editCaption'||key==='importLyrics')queueText(key)
    if(key==='editLyrics'){
      c.editLyricsChanged=lyricsDiffer()
      c.editNextLine=''
      updateNextLine()
    }
    if(key==='insertUnit'){
      const bars=c.insertUnit==='bars'
      delete c.insertTiming
      if(!bars){
        if(!c.insertLength)c.insertLength=defaults.insertLength
        $('[data-key="insertLength"]').value=c.insertLength
      }
      $('#insertCount').style.display=bars?'grid':'none'
      $('[data-key="insertLength"]').readOnly=bars
    }
    if(['start','end','cut','insertUnit','insertBars','insertLength'].includes(key))editWave?.update()
    if(tab===3){
      if(key==='editSolver'||key==='editSteps')$('#editRenderState').textContent=editRenderLabel()
      if(['editCaption','editLyrics','importLyrics','insertCaption'].includes(key))editTextState()
      updateEditAction()
    }
    if(key==='sep')t.title=t.selectedOptions[0]?.title||''
    if(key==='abc')guideControls()
    if(key==='coverMethod'||key==='coverAbcFidelity')c.mode='cover'
    if(key==='sheetModel'){
      c.mode=tab===0?'cover':scoreMode()
      $('#sheetHint').textContent=sheetHint()
    }
    if(key.startsWith('lora'))loraStatus()
    if((tab===1&&styleFields.includes(key))||(tab===0&&(key==='coverInfluenceMode'||styleFields.includes(key)))){
      c.mode=tab===1?'compose':'cover'
      if(key!=='mode'&&key!=='coverInfluenceMode'){
        infoRef();paintRef?.()
        const audio=$('#refPlayer')
        if(key!=='stylePlacement'&&audio?.duration&&!target.styleAuto&&target.styleStart>=0&&target.styleStart<audio.duration)
          audio.currentTime=target.styleStart
      }
    }
    if(key.startsWith('influence')){
      c.mode=tab===1?'compose':'cover'
      infoRef();paintRef?.()
      if(key==='influenceFull'&&$('#refPlayer')?.duration)$('#refPlayer').currentTime=target.influenceFull?0:target.influenceStart
      if(key==='influenceStart'&&$('#refPlayer')?.duration)$('#refPlayer').currentTime=target.influenceStart
    }
    if(['instrumental','lyrics','coverPlan'].includes(key)){updateWords();infoRef()}
  }
  studio.oncompositionend=()=>changed(350)
  studio.onchange=({target:t})=>{
    if(t.dataset.key==='db'&&t.closest('.track')){
      t.value=mixGain(t.value)
      changed()
      return
    }
    if(t.dataset.key==='timesignature'&&t.value==='custom')$('#customMeter input').focus()
    if(t.id==='manualTools'){pickEdit('manual',t.value);return}
    if(insertInput(t)){commitInsertInput(t);return}
    if(t.dataset.key==='cut'&&t.value!==''){
      c.cut=editWave?.snapPoint?.(Number(t.value))??editTime(Number(t.value),editWave?.seconds)
      t.value=c.cut
      editWave?.update();changed()
    }
    if(t.id==='song'||t.id==='src'||t.id==='themes'||(t.dataset.key&&t.matches('select,input[type=checkbox]')))changed()
    if(t.id==='images')images=[...t.files]
    if(t.id==='themes')c.themes=[...t.selectedOptions].map(o=>o.value)
    if(t.id==='song'||t.id==='src'){
      choose(t.value);if(tab===2)c.mode=scoreMode();draw()
      if(!c.src)notify('Sélection vidée. Les fichiers restent dans l’historique.')
      else if(c.scoreSource==='abc'&&tab===0)notify(linked('abc')?'Le cover utilisera l’entrée ABC connectée.':'Le guide du cover reste la partition ABC éditée.')
      else notify('')
    }
    if(t.dataset.key==='composeScore'){c.mode='compose';draw()}
    if((tab===1&&t.dataset.key==='mode')||(tab===0&&t.dataset.key==='coverInfluenceMode'))draw()
    if(t.dataset.key==='influenceSrc'){setInfluence(t.value);draw()}
    if(t.dataset.key==='influence'||t.dataset.key==='coverAbcFidelity')changed()
    if(t.dataset.key==='coverHissy'||t.dataset.key==='composeHissy')
      $('[data-key="'+t.dataset.key+'Percent"]').disabled=!t.checked
    if(t.dataset.key==='natural'&&tab===1)$('[data-key="duration"]').disabled=c.natural
    if(['coverMethod','scoreSource','seedMode'].includes(t.dataset.key))draw()
  }
  studio.onclick=protect(async e=>{
    if(e.button===0&&e.target.closest('#page.seekable svg')){
      const time=scoreLayout?.timeAtClick?.(e)
      if(Number.isFinite(time))roll?.startAt(time)
      return
    }
    const action=e.target.closest('button')?.dataset.act
    if(!action)return
    const [key,id,target]=action.split(':')
    if(key==='resetAbcFidelity'){
      const slider=$('#coverAbcFidelity')
      slider.value='1'
      slider.dispatchEvent(new Event('input',{bubbles:true}))
      changed();return
    }
    if(linked('lyrics')&&['verse','chorus','words'].includes(key))
      throw Error('Débranche l’entrée Paroles pour modifier le texte dans le Studio.')
    if(linked('abc')&&['score','importABC'].includes(key))
      throw Error('Débranche l’entrée ABC pour utiliser la partition locale.')
    if(key==='masteringTool'){pickEdit('mastering');return}
    if(key==='flashTool'){pickEdit('flash',id);return}
    if(key==='tab'){
      if(+id!==tab){
        // Opening the destination tab while waiting is not an edit.
        const job=pendingEditor
        if(+id===2&&job?.piano&&job.tab===tab&&job.revision===editorRevision&&job.selection===selectionRevision){
          job.tab=2;job.revision=editorRevision+1;job.selection=selectionRevision+1
        }
        editorRevision++;selectionRevision++
      }
      if(tab===4)stop()
      tab=+id
      const mode=['cover','compose',scoreMode(),editMode(),'separate','asr'][tab]
      if(mode)c.mode=mode
      draw();changed();return
    }
    if(spin&&(key==='resume'||key==='run')){
      spin=null
      $('#stopSpin').hidden=true
      const btn=$('[data-act="spin"]')
      if(btn)btn.textContent='↻ Spin'
    }
    if(key==='forgetRun'){
      forgetRun();commit()
      notify('Suivi arrêté. Un travail déjà en file peut encore terminer dans Historique.')
      return
    }
    if(key==='resume'){
      const take=state.takes.find(t=>t.id===id)
      if(!take?.pending||take.resumeIssue)throw Error(take?.resumeIssue||'Reprise indisponible.')
      submit({mode:'resume',resumeId:id})
      return
    }
    if(key==='run'){
      spin=null
      const piano=['score','partition','transcribe','midi'].includes(id)
      if(id==='midi'&&!canReplaceMidi())return
      const overrides={}
      if((id==='partition'||id==='midi')&&target){
        const t=state.takes.find(item=>item.id===target)
        if(!hasMaster(t)||t.pending)throw Error('Ce rendu est indisponible.')
        overrides.partitionMaster=master(t)
      }
      else if(id==='partition'||id==='midi'){
        const audio=partitionAudio()
        if(audio&&!owner.has(audio))throw Error('WAV du guide indisponible. Sélectionne un autre morceau.')
        if(audio)overrides.partitionMaster=audio
      }
      if(tab===3&&(id==='retake'||id==='edit')){
        const problem=editProblem()
        if(problem)throw Error(problem)
        if(id==='retake'&&c.flashEdit==='insert'){
          const at=pointSeconds($('[data-key="cut"]'))
          if(at!==c.cut||Number($('[data-key="insertLength"]').value)!==c.insertLength||
             (c.insertUnit==='bars'&&(!validInsertTiming(c)||Number($('[data-key="insertBars"]').value)!==c.insertBars)))
            throw Error('Valide le point et la durée avant de lancer l’insertion.')
        }
        editWave?.stop()
      }
      if(['edit','separate','asr','svc','svs'].includes(id)&&c.src){
        if(!owner.has(c.src))throw Error('Piste indisponible. Actualise l’historique.')
        overrides.actionSource=c.src
      }
      if(id==='retake'){
        flushText()
        if(c.src&&owner.has(c.src)&&loadedText!==textId())throw Error('Le texte du morceau n’est pas chargé.')
        if(c.src&&owner.has(c.src)&&!nativeSong()&&!c.editCaption.trim())throw Error('Renseigne la description du morceau importé.')
        if(!c.src||!owner.has(c.src))throw Error('Sélectionne un morceau ou une piste dans la barre du haut.')
        if(linked('audio')){
          if(!confirm('Utiliser la piste sélectionnée à la place du câble Source pour cette version ?'))return
          overrides.retakeMaster=c.src
        }
      }
      if(id==='compose')overrides.composeRequest=uid()
      if(['separate','edit','mix','svc','svs','retake'].includes(id))overrides.resultRequest=uid()
      if(id==='midi')overrides.mode='midi'
      if(id==='cover'&&c.coverMethod==='ace'&&!linked('prompt')&&!c.prompt?.trim()&&!c.variations?.trim())
        throw Error('Décris le style souhaité dans « Nouvel arrangement » pour la reprise ACE Music.')
      if(id==='cover'||id==='compose')checkInfluence(id==='compose')
      if(id==='cover'&&c.scoreSource==='abc')ensureGuide()
      if(id==='compose'||id==='plan')checkComposeScore()
      if(c.rows.length>24)throw Error('Maximum 24 pistes.')
      // Capture the requested destination at dispatch, even if a MIDI is visible.
      const renderWithScore=(id==='compose'&&c.composeScore!=='none')||id==='cover'
      const usingEditor=id==='cover'?c.scoreSource==='abc':id==='compose'&&c.composeScore==='abc'
      // SheetSage2 guides the render only. Keep the saved score in History
      // without requesting a load into the editor, even when it is empty.
      const autoScore=renderWithScore&&!linked('abc')&&(id!=='cover'||usingEditor)
      const openRender=autoScore&&(id==='cover'||(id==='compose'&&c.composeScore==='auto'))
      const job=autoScore||['plan','transcribe','score','partition','midi'].includes(id)?{
        autoScore,openABC:openRender||id==='score'||id==='partition',
        abcShifts:id==='cover'&&usingEditor?{transpose:c.transpose,octave:c.octave}:null,
        replaceABC:openRender||!c.abc?.trim()||(!usingEditor&&!!c.autoScoreId),
        piano:piano||autoScore,midiRevision,selection:selectionRevision,target:overrides.partitionMaster||null,
        id:overrides.composeRequest||uid(),mode:id,project:c.project,tab,src:c.src,abc:c.abc,plan:c.plan,
        connected:linked('audio'),revision:editorRevision,controls:editorState(id)
      }:null
      if(job)overrides.editorRequest=job.id
      submit(overrides,id==='midi'?c.mode:id)
      if(job||renderWithScore||id==='compose')pendingEditor=job
      if(overrides.resultRequest){
        resultRequest={id:overrides.resultRequest,mode:id,project:c.project,selection:selectionRevision,tab,rows:JSON.stringify(c.rows)}
        if(tab===3&&id==='retake'&&c.flashEdit==='insert')resultRequest.insertLyrics=c.editLyrics.trim()
      }
      if(overrides.composeRequest)
        composeRequest={id:overrides.composeRequest,project:c.project,selection:selectionRevision}
      return
    }
    switch(key){
      case 'loras':{
        const bar=$('#loraBar')
        bar.hidden=!bar.hidden
        drawLoras()
        if(!bar.hidden&&!loraFiles)await scanLoras()
        return
      }
      case 'reloadLoRA':await scanLoras();return
      case 'resetLoRA':
        for(const [key] of slots){c[key]='';c[key+'Strength']=1}
        drawLoras();changed();return
      case 'stopSpin':case 'spin':{
        if(key==='stopSpin'&&!spin)return
        if(spin){spin=null;draw();notify('Spin arrêté. La génération en cours continue.');return}
        spin={index:0}
        nextSpin();draw();return
      }
      case 'preview':case 'mp4':case 'art':{
        if(exporting)throw Error('Export MP4 en cours. Utilise Stop pour l’interrompre.')
        clip?.abort()
        const canvas=document.createElement('canvas'),controller=new AbortController()
        const signal=controller.signal,config=structuredClone(c),art=[...images]
        const cover=!art.length&&source()?.files.includes('cover.png')?file(source().id+'/cover.png'):null
        if(key==='mp4')exporting={controller,canvas}
        else clip=controller
        canvas.style.cssText='max-width:100%;max-height:360px;display:block;margin:auto'
        $('#film').replaceChildren(canvas)
        try{
          const {video}=await import('./video.js')
          signal.throwIfAborted()
          if(cover)art.push(await (await request(cover)).blob())
          signal.throwIfAborted()
          await video({canvas,player,c:config,buffer,files:art,saveBlob,notify,action:key,signal})
        }finally{
          if(exporting?.controller===controller)exporting=null
        }
        return
      }
      case 'abort':exporting?.controller.abort();clip?.abort();player.pause();return
      case 'silent':roll?.cancelSeek();previewNotes.stop('Lecture arrêtée.');return
      case 'hearMidi':await playMidi();return
      case 'staff':
        if(id==='midi'&&!trackCount())return
        previewNotes.stop();c.staffView=id;changed();await showScore();return
      case 'hear':{
        if(midiView()){await playMidi();return}
        if(!hasABC())return
        roll?.cancelSeek();stop();player.pause()
        const score=c.abc?.trim()
        if(!score){
          previewNotes.stop()
          throw Error('Partition ABC vide. Importe une partition ou utilise « Écouter le MIDI ».')
        }
        await previewNotes.play(score,[],followScore)
        return
      }
      case 'clearInfluence':setInfluence('');notify('Influence retirée. Le fichier reste dans l’historique.');break
      case 'asInfluence':tab=0;setInfluence(id+'/master.wav');break
      case 'asComposeInfluence':tab=1;setInfluence(id+'/master.wav');break
      case 'importInfluence':case 'import':pick('audio/*,.wav,.flac,.mp3,.ogg,.m4a,.aiff',async f=>{
        if(f.size>160*1024*1024)throw Error('Limite d’import de 160 Mio. Utilise du FLAC.')
        notify('Import en cours…')
        const project=c.project,second=key==='importInfluence',composer=tab===1
        const ticket=second?null:++importRevision,selection=selectionRevision,src=c.src
        const t=await (await request(base()+'/import?'+(second?'role=influence&':'')+'title='+encodeURIComponent(f.name),f)).json()
        if(disposed||project!==c.project)return false
        // A later selection, another upload or a lyric edit owns the editor.
        // The imported audio is still available in the project.
        if(!second&&(ticket!==importRevision||selection!==selectionRevision||src!==c.src)){
          await refresh()
          if(!disposed&&project===c.project)notify('Audio importé · Sélection et modifications conservées.')
          return false
        }
        if(second)setInfluence(master(t),composer)
        else choose(master(t))
        await refresh(true);commit()
        const label=usesStyle(composer)?'Référence Style chargée':'Influence B chargée'
        notify((second?label:'Importé')+' · '+t.seconds.toFixed(2)+' s')
      });return
      case 'seed':case 'useSeed':
        if(linked('seed'))return
        c.seed=key==='seed'?randomSeed():Number(id)
        c.seedMode='fixed';c.seedSeries=uid()
        break
      case 'verse':case 'chorus':c.lyrics=(c.lyrics||'')+'\n['+(key==='verse'?'Verse':'Chorus')+']\n';break
      case 'cut':{
        const t=editWave?.position()??player.currentTime
        c.cut=editWave?.snapPoint?.(t)??editTime(t,editWave?.seconds)
        $('[data-key="cut"]').value=c.cut
        editWave?.update();updateEditAction();changed();return
      }
      case 'add':if(!c.src)throw Error('Choisis la piste à ajouter en haut.');if(c.rows.length<24)c.rows.push({src:c.src});break
      case 'reset':stop();c.rows=[];notify('Mixeur vidé. Les fichiers sont conservés.');break
      case 'lastCover':{
        const t=latestCover()
        if(t)useReference(master(t))
        break
      }
      case 'reference':useReference(id+'/master.wav');break
      case 'whole':selectAudio(whole());break
      case 'deleteStem':case 'deleteStems':case 'deleteTake':
        await removeFiles(key,id);return
      case 'stop':stop();player.pause();return
      case 'listen':await listen();return
      case 'remove':c.rows.splice(+id,1);break
      case 'tracks':case 'all':{
        const available=stemsOf(whole())
        const target=id||(isStem(c.src)?source()?.id:available[0]?.[0].split('/')[0])
        tracks(target)
        changed();return
      }
      case 'play':selectAudio(id);draw();changed();await player.play();return
      case 'reuse':{
        const project=c.project,ticket=++loadRevision,selection=selectionRevision
        const before=JSON.stringify(c)
        const saved=JSON.parse(await readText(id+'/settings.json'))
        if(disposed||project!==c.project||ticket!==loadRevision)return
        if(selection!==selectionRevision||before!==JSON.stringify(c)){
          notify('Réglages non repris. Tes modifications sont conservées.')
          return
        }
        // Reusing a render restores generation parameters, never an old piano snapshot.
        // A take can predate the project's grid edits, including edits on other tracks.
        const params={...saved,seedMode:'fixed',batch:1,masteringState:c.masteringState,rhythmGrids:c.rhythmGrids}
        delete params.replaySongText
        if(saved.mode==='retake'&&owner.has(saved.src)&&!nativeSong(saved.src)){
          if(saved.songTextKey===saved.src&&typeof saved.editCaption==='string'&&typeof saved.importLyrics==='string'){
            params.replaySongText=true
          }else if(saved.flashEdit&&saved.songTextKey!==saved.src&&
                   typeof saved.prompt==='string'&&saved.prompt.trim()&&typeof saved.lyrics==='string'){
            // Older direct graph runs saved only the effective input text.
            Object.assign(params,{songTextKey:saved.src,replaySongText:true,editCaption:saved.prompt,
              importLyrics:saved.lyrics,editLyrics:saved.lyrics,editLyricsChanged:false,editNextLine:'',
              editHissy:!!saved.editFilter})
          }
        }
        if(saved.mode==='retake'&&owner.has(saved.src)&&validInsertTiming(saved))
          params.insertTiming={...saved.insertTiming,replay:true}
        else delete params.insertTiming
        delete params.autoScoreId
        delete params.guideScope
        delete params.guideTake
        // Automatic composition stores the generated ABC separately. An
        // empty input in settings is never a request to erase the editor.
        if(!params.abc?.trim()||linked('abc'))params.abc=c.abc
        if(params.abc===c.abc){
          if(c.guideTake)params.guideTake=c.guideTake
          if(c.guideScope)params.guideScope=c.guideScope
          if(c.autoScoreId)params.autoScoreId=c.autoScoreId
        }else if(hasABC()&&!confirm('Remplacer la partition ABC ouverte et son historique d’annulation par la partition de ces réglages ?'))return
        for(const k of ['abcInstruments','parts','midiTempoMap','staffMeter','staffView','pianoOrigin','pianoEngine','pianoEdited','pianoLink' ]){
          if(Object.hasOwn(c,k))params[k]=c[k]
          else delete params[k]
        }
        if(trackCount()){
          if(!c.midiTempoMap)params.midiTempoMap=[[0,Math.round(60e6/Math.max(25,Math.min(300,Number(c.bpm)||120)))]]
          params.staffView=c.staffView||'abc'
        }
        const next=preparedSettings(params,project)
        // Auto duration used the audio source at generation time. Its ABC
        // is still usable even if that file has been removed.
        if(next.mode==='cover'&&!next.duration&&!owner.has(next.src)&&
           Number.isFinite(saved.targetSeconds)&&saved.targetSeconds>=.04&&saved.targetSeconds<=600){
          next.duration=saved.targetSeconds
        }
        applySettings(next,true)
        notify(trackCount()?'Réglages repris · piano roll conservé.':'Réglages repris.')
        changed();return
      }
      case 'score':{
        const t=state.takes.find(item=>item.id===id)
        if(!t?.files.includes('score.abc'))throw Error('Aucune partition enregistrée. Clique sur « Générer la partition ».')
        const before=c.abc,project=c.project,revision=editorRevision,version=++midiRevision,selection=selectionRevision
        const score=checkedABC(await readText(t.id+'/score.abc'),true)
        if(disposed||project!==c.project||before!==c.abc||revision!==editorRevision||selection!==selectionRevision||version!==midiRevision)return
        c.staffView='abc'
        const src=hasMaster(t)?master(t):t.mode==='score'?'':t.parent
        setGuideScope(!owner.has(src)?t.id:'')
        if(src)c.guideScope={id:owner.has(src)?'':t.id,src:owner.has(src)?src:c.src||'',master:src}
        c.guideTake=t.id
        editorRevision++;c.abc=score;c.transpose=c.octave=0;c.scoreSource=flashScore(score)?'abc':'audio'
        delete c.autoScoreId
        if(!flashScore(score)&&c.composeScore==='abc')c.composeScore='auto'
        if(owner.has(src))choose(src)
        openPartition()
        break
      }
      case 'loadPlan':{
        const before=c.plan,project=c.project,revision=editorRevision,selection=selectionRevision
        const take=id?state.takes.find(t=>t.id===id):source()
        if(!take?.files.includes('plan.txt'))throw Error('Aucun plan enregistré pour ce morceau.')
        const plan=await readText(take.id+'/plan.txt')
        if(disposed||project!==c.project||before!==c.plan||revision!==editorRevision||(!id&&selection!==selectionRevision))return
        editorRevision++;c.plan=plan
        if(id)openPartition()
        break
      }
      case 'words':{
        const t=state.takes.find(t=>t.files.includes('lyrics.txt'))
        if(!t)throw Error('Aucune transcription.')
        const ticket=++wordsRevision,project=c.project,selection=selectionRevision
        const src=c.src,before=c.lyrics
        const [lyrics,alignment]=await Promise.all([readText(t.id+'/lyrics.txt'),readText(t.id+'/words.json')])
        if(disposed||ticket!==wordsRevision||tab!==5||project!==c.project||
           selection!==selectionRevision||src!==c.src||before!==c.lyrics||
           !state.takes.some(item=>item.id===t.id))return
        const timed=JSON.parse(alignment)
        if(!Array.isArray(timed?.words)||timed.words.some(w=>typeof w?.word!=='string'))
          throw Error('Transcription horodatée invalide.')
        checkText({lyrics})
        c.lyrics=lyrics
        if(t.parent&&owner.has(t.parent))choose(t.parent)
        wordTrack=t.parent&&c.src!==t.parent?null:
          {project,src:c.src,id:t.id,lyrics,words:timed.words}
        draw()
        changed()
        return
      }
      case 'new':if(confirm('Créer un nouveau projet vide ? Les générations précédentes restent sur disque.')){await openProject({project:uid(),seed:42})}return
      case 'refresh':await refresh(true,false,tab===8);return
      case 'viewCompose':
        c.staffView='abc';openPartition();draw();changed()
        if(c.abc?.trim()&&shownScore!==c.abc)await showScore()
        return
      case 'useCompose':useInComposer();break
      case 'importABC':case 'importCompose':pick('.abc,.txt',async f=>{
        if(f.size>4*262144)throw Error('Fichier ABC trop volumineux.')
        const before=c.abc,project=c.project,revision=editorRevision
        const score=checkedABC(await f.text())
        if(disposed||project!==c.project||before!==c.abc||revision!==editorRevision)return
        editorRevision++
        setGuideScope(uid())
        delete c.autoScoreId;c.staffView='abc';c.abc=score
        if(key==='importCompose')useInComposer()
        else c.scoreSource='abc'
        draw()
      });return
      case 'useABC':ensureGuide();c.scoreSource='abc';c.mode='cover';tab=0;break
      case 'settings':{
        const project={...c,rows:cleanRows(c.rows)}
        preparedSettings(project,c.project)
        saveBlob(new Blob([JSON.stringify(project)]),'Studio-'+c.project+'.json')
        return
      }
      case 'loadSettings':pick('.json',async f=>{
        if(f.size>4*1024*1024)throw Error('Fichier de projet trop volumineux.')
        await openProject(JSON.parse(await f.text()))
      });return
      case 'xml':if(!c.abc)throw Error('Partition vide.');saveBlob(await (await request(base()+'/import?type=musicxml',new Blob([c.abc]))).blob(),'partition.musicxml');return
      case 'abc':if(!c.abc)throw Error('Partition vide.');saveBlob(new Blob([scoreLF(c.abc)]),'partition.abc');return
      case 'openMidi':pick('.mid,.midi',async f=>{
        const current=beginMidi(),before=c.abc
        const data=await (await request(base()+'/import?type=midi',f)).json()
        const original=await sameAsGuide(data)
        if(!current()||before!==c.abc)return
        if(original){
          c.staffView='abc';draw()
          notify('Ce MIDI correspond à la partition ABC déjà ouverte.')
        }else if(canReplaceMidi())replaceMidi(data,'MIDI importé',true)
      });return
      case 'pianoTake':{
        const t=state.takes.find(item=>item.id===id)
        if(!t?.files.includes('score.mid')||!canReplaceMidi())return
        openPartition();draw();changed();await loadPiano(t);return
      }
      case 'saveStoredMidi':{
        if(!storedNotes())return
        const data={parts:c.parts,tempo:c.bpm||120,tempoMap:c.midiTempoMap,meter:staffMeter(c.staffMeter).name}
        saveBlob(await (await request(base()+'/midi',JSON.stringify(data))).blob(),'studio-conserve.mid')
        return
      }
      case 'saveMidi':if(!roll)return;saveBlob(await (await request(base()+'/midi',JSON.stringify(roll.data()))).blob(),'studio.mid');return
      case 'defaults':for(const name of Object.keys(defaults).filter(k=>k.endsWith('Sampling')))c[name]=[...defaults[name]];break
    }
    draw();changed()
  })
  // Keep native form shortcuts, text selection and MIDI gestures inside the card.
  for(const name of ['keydown','keyup','pointerdown','dblclick','click','contextmenu','copy','cut','paste','dragover','drop']){
    studio.addEventListener(name,e=>e.stopPropagation())
  }
  studio.addEventListener('wheel',e=>{
    if(e.target.closest('textarea,select,input,audio,#piano,.rollBar,.rollTracks,#sheet,#status,#historyList'))e.stopPropagation()
  },{passive:true})
  // The graph sees the shadow host instead of the native select and starts
  // a marquee on Ctrl+click. Let the browser handle selection in this list.
  document.addEventListener('pointerdown',e=>{
    if(e.ctrlKey&&e.button===0&&tab===7&&e.composedPath().includes($('#themes')))e.stopPropagation()
  },{capture:true,signal:lifetime.signal})
  const outside=e=>{
    if(e.composedPath().includes(host)||e.target.closest?.('.node'))return
    // Do not immediately record another Undo step on an empty snapshot.
    if(restoredEmpty&&(e.type==='click'||e.key==='Enter'||e.key===' '))changed()
    sync()
  }
  for(const name of ['click','keydown'])document.addEventListener(name,outside,{capture:true,signal:lifetime.signal})
  draw()
  // Persist the ID used by /list before a first graph launch, even if
  // all inputs are wired and the user never edits a Studio control.
  if(!restoredEmpty&&(freshProject||Boolean(initial.seedLinked)!==linked('seed')))changed()
  if(c.src&&/^[a-f0-9]{32}\/[a-z0-9_-]+\.wav$/.test(c.src))choose(c.src)
  const poll=protect(()=>{previewNotes.refresh();return refresh(false,true)})
  protect(()=>refresh(true))()
  timer=setInterval(poll,2600)
  return flush=>{
    mastering?.dispose()
    flushText()
    if(flush)sync()
    editWave?.dispose();editWave=null
    clearLayout();shownScore=null
    roll?.dispose()
    disposed=true;spin=null;clearTimeout(pending);clearInterval(timer)
    resultPlayers().forEach(releaseResult);stopRef();lifetime.abort();exporting?.controller.abort();clip?.abort();previewNotes.stop();stop()
    player.pause();player.removeAttribute('src');player.load();context?.close()
  }
}
