// Direct, reversible edits of the ABC source. The independent transcription
// in the MIDI editor is never consulted or serialized into the score.
import abcjs from './abc.js'
import {midiClock} from './piano.js'

const fail=message=>{throw Error(message)}
const ticks=96 // per whole note, divisible by 32 and by common triplets
const firstKey=/^K:[^\n]*/m
function parse(text){
  const tunes=abcjs.parseOnly(text)
  if(tunes.length!==1)fail('Choisis une seule partition ABC.')
  return tunes[0]
}
function indexScore(text){
  const key=firstKey.exec(text)
  if(!key)fail('Charge une partition ABC avec sa tonalité K:.')
  const tune=parse(text),voices=[],byId=new Map(),changes=[]
  const declare=(id,attr)=>{
    if(!byId.has(id)){
      const voice={id,label:id,events:[],bars:[],end:0}
      voices.push(voice);byId.set(id,voice)
    }
    const label=attr.match(/(?:^|\s)(?:name|nm)\s*=\s*(?:"([^"]+)"|([^\s]+))/i)
    if(label)byId.get(id).label=label[1]||label[2]
  }
  // Source offsets, rather than staff indexes, also work with inline [V:…]
  // switches, unnamed parts, grouped staves and interleaved music lines.
  for(const m of text.matchAll(/^[ \t]*V:[ \t]*([^\s%]+)([^\n]*)|\[V:[ \t]*([^\s\]]+)([^\]\n]*)\]|"[^"\n]*"|%[^\n]*|^[wW]:[^\n]*/gm)){
    const id=m[1]||m[3]
    if(!id)continue
    declare(id,m[2]||m[4]||'')
    if(m.index>key.index)changes.push({at:m.index,id})
  }
  const implicit=!voices.length
  if(implicit)declare('1','name="Original"')
  const events=[]
  for(const [system,line] of tune.lines.entries()){
    let offset=0
    for(const staff of line.staff||[]){
      for(const [slot,lane] of staff.voices.entries())for(const e of lane){
        if(e.startChar>=0&&['note','bar','tempo'].includes(e.el_type))events.push({e,system,slot:offset+slot})
      }
      offset+=staff.voices.length
    }
  }
  let voice=voices[0],change=0
  for(const item of events.sort((a,b)=>a.e.startChar-b.e.startChar)){
    while(change<changes.length&&changes[change].at<=item.e.startChar)voice=byId.get(changes[change++].id)
    // abcjs audio uses staff order, which %%score can reorder or group.
    if(item.e.el_type==='note'&&voice.slot==null)voice.slot=item.slot
    voice.events.push(item)
  }
  const tempos=new Map()
  function tempo(at,q){
    if(q?.bpm>0)tempos.set(at,q.bpm*(q.duration||[.25]).reduce((a,b)=>a+b,0)*4)
  }
  tempo(0,tune.metaText.tempo)
  const seconds=tune.millisecondsPerMeasure()/1000/tune.getBarLength()
  if(!Number.isFinite(seconds)||seconds<=0)fail('Tempo ABC illisible.')
  if(!tempos.has(0))tempos.set(0,240/seconds)
  const playback=tune.setUpAudio({chordsOff:true})
  const repeated=events.some(({e})=>e.el_type==='bar'&&(e.type?.endsWith('_repeat')||e.startEnding))
  // Repeated symbols have one source location but several attacks. Use
  // the same unfolded events as the ABC player, including empty voices.
  const unfolded=repeated?playback.tracks:null
  const {num,den}=tune.getMeterFraction(),length=ticks*num/den
  if(!Number.isInteger(length)||length<1||length>ticks*8)fail('Mesure ABC non prise en charge.')
  const units=text.match(/^L:\s*(\d+)\s*\/\s*(\d+)/m)
  const unit=units?ticks*Number(units[1])/Number(units[2]):length<72?6:12
  if(!Number.isInteger(unit)||unit<=0)fail('Durée L: non prise en charge.')
  for(const v of voices){
    let bar,tuplet=1
    for(const {e,system} of v.events){
      if(e.el_type==='tempo'){tempo(v.end,e);continue}
      if(e.el_type==='bar'){bar=null;continue}
      if(e.startTriplet)tuplet=e.tripletMultiplier||2/3
      if(!bar){
        bar={start:v.end,system,from:e.startChar,marks:new Map(),events:[]}
        v.bars.push(bar)
      }
      const raw=text.slice(e.startChar,e.endChar)
      const labels=raw.match(/"[^"\n]*"/g)
      if(labels)bar.marks.set(Math.round(v.end),labels.join(''))
      bar.events.push(e)
      v.end+=e.duration*ticks*tuplet
      if(e.endTriplet)tuplet=1
      bar.end=v.end;bar.to=e.endChar
      if(!Number.isFinite(v.end)||v.end>ticks*10000)fail('Durée ABC incohérente.')
    }
    v.end=Math.round(v.end)
    for(const b of v.bars){b.start=Math.round(b.start);b.end=Math.round(b.end)}
  }
  const template=voices.reduce((a,b)=>a.end>=b.end?a:b)
  if(!template.end)fail('Aucune mesure lisible dans cette partition.')
  const signature={}
  const keyInfo=tune.lines.find(l=>l.staff)?.staff[0]?.key
  for(const a of keyInfo?.accidentals||[])signature[a.note.toUpperCase()]=a.acc==='sharp'?1:a.acc==='flat'?-1:0
  return {text,voices,unfolded,length,unit,signature,tempos,seconds,meter:num+'/'+den,warnings:tune.warnings?.length||0,keyEnd:key.index+key[0].length}
}

function gcd(a,b){return b?gcd(b,a%b):a}
function duration(n,unit){
  const div=gcd(n,unit),a=n/div,b=unit/div
  return (a===1?'':String(a))+(b===1?'':b===2?'/':'/'+b)
}
function pitch(n,key,acc){
  const semitone=n%12,letter='CCDDEFFGGAAB'[semitone],oct=Math.floor(n/12)-5
  const name=oct<1?letter+','.repeat(-oct):letter.toLowerCase()+"'".repeat(oct-1)
  const sharp=[1,3,6,8,10].includes(semitone)?1:0
  const old=acc.get(name)??key[letter]??0
  acc.set(name,sharp)
  return (old===sharp?'':sharp?'^':'=')+name
}

// Split held notes at each onset, release, chord annotation and bar line.
// Per-pitch ties retain different durations inside a polyphonic chord.
function engrave(track,bars,score){
  const {notes}=track,rows=[]
  let index=0,active=[]
  for(const b of bars){
    const cuts=new Set([b.start,b.end,...b.marks.keys()])
    active=active.filter(n=>n.end>b.start)
    while(index<notes.length&&notes[index].start<b.end){const n=notes[index++];if(n.end>b.start)active.push(n)}
    for(const n of active){
      if(n.start>b.start)cuts.add(n.start)
      if(n.end<b.end)cuts.add(n.end)
    }
    // abcjs cannot engrave arbitrary durations such as eleven sixteenths.
    const boundaries=[...cuts].sort((a,b)=>a-b),acc=new Map()
    const points=[b.start]
    for(const end of boundaries.slice(1)){
      while(points.at(-1)<end){
        const left=end-points.at(-1)
        const step=[96,72,48,36,24,18,12,9,6,3].find(n=>n<=left)||left
        points.push(points.at(-1)+step)
      }
    }
    let row=''
    for(let i=0;i<points.length-1;i++){
      const a=points[i],z=points[i+1],sounding=new Map()
      for(const n of active)if(n.start<=a&&n.end>a)sounding.set(n.pitch,Math.max(n.end,sounding.get(n.pitch)||0))
      const names=[...sounding].sort(([x],[y])=>x-y).map(([p,end])=>
        pitch(p,score.signature,acc)+(end>z&&(z<b.end||b.link)?'-':''))
      const len=duration(z-a,score.unit)
      let value=names.length>1?'['+names.join('')+']'+len:names.length?names[0].replace(/-?$/,tie=>len+tie):'z'+len
      row+=(b.marks.get(a)||'')+value
    }
    rows.push(row)
  }
  return rows
}
function music(part,clock,delta=[]){
  const at=t=>Math.max(0,Math.round(clock.beats(t)*24))
  function span([a,b,pitch]){
    if(!Number.isFinite(a)||!Number.isFinite(b)||!Number.isInteger(pitch)||pitch<0||pitch>127)fail('Note MIDI incorrecte.')
    const start=at(a),end=Math.max(start+1,at(b))
    if(end>ticks*10000)fail('Durée MIDI trop longue pour la partition.')
    return {start,end,pitch}
  }
  const notes=part.notes.map(span).sort((a,b)=>a.start-b.start)
  return {notes,edits:delta.map(span),end:notes.reduce((n,e)=>Math.max(n,e.end),0)}
}
function patchVoice(score,voice,track,edits){
  const bars=voice.bars
  const spans=track.edits
  if(!bars.length||spans.some(n=>n.start>=voice.end||n.end>voice.end))
    fail('La note dépasse la fin de la portée. Ajoute une mesure dans le texte ABC.')
  const selected=new Set()
  for(const [i,b] of bars.entries()){
    if(spans.some(n=>n.end>b.start&&n.start<b.end))selected.add(i)
  }
  // Never leave a dangling tie across a rewritten boundary.
  const tied=new Set()
  for(const [i,b] of bars.entries()){
    if(b.events.at(-1)?.pitches?.some(p=>p.startTie))tied.add(i)
  }
  for(const i of selected){
    if(i>0&&tied.has(i-1))selected.add(i-1)
    if(i+1<bars.length&&tied.has(i))selected.add(i+1)
  }
  const target=bars.filter((b,i)=>selected.has(i))
  // Expand a compressed multi-bar rest (Z4 etc.) into normal measures
  // before inserting notes. Keep the original delimiter and next voice.
  const chunks=[]
  for(const b of target){
    b.first=chunks.length
    const multi=b.events.length===1&&b.events[0].rest?.type==='multimeasure'
    const step=multi?score.length:b.end-b.start
    if(step<1)fail('Mesure ABC vide ou illisible.')
    for(let start=b.start;start<b.end;start+=step){
      chunks.push({start,end:Math.min(start+step,b.end),marks:start===b.start?b.marks:new Map()})
    }
    b.last=chunks.length
  }
  for(const [i,b] of chunks.entries())b.link=b.end===chunks[i+1]?.start
  const lines=engrave(track,chunks,score)
  for(const b of target){
    const raw=score.text.slice(b.from,b.to)
    if(b.events.some(e=>e.gracenotes||e.decoration||e.startTriplet||e.endTriplet||e.startSlur||e.endSlur)||b.end<=b.start||/[\r\n%]|\[[A-Za-z]:|\||:|&/.test(raw.replace(/"[^"\n]*"/g,'')))
      fail('Mesure complexe dans « '+voice.label+' ». Modifie le texte ABC pour conserver ses indications.')
    const value=raw.match(/^\s*/)[0]+lines.slice(b.first,b.last).join('|')+raw.match(/\s*$/)[0]
    edits.push({from:b.from,to:b.to,value})
  }
}

function read(text){
  const score=indexScore(text)
  const map=[...score.tempos].sort(([a],[b])=>a-b).map(([at,bpm])=>[at/24,Math.round(60e6/bpm)])
  const parts=score.voices.map(v=>{
    if(score.unfolded){
      if(v.slot==null)return {name:v.label,notes:[]}
      const lane=score.unfolded[v.slot]
      if(!lane)fail('La reprise ne correspond pas aux portées ABC.')
      const notes=lane.filter(n=>n.cmd==='note'&&n.duration>0).map(n=>[
        n.start*score.seconds,(n.start+n.duration)*score.seconds,n.pitch,n.volume??90])
      return {name:v.label,notes}
    }
    const notes=[],tied=new Map()
    for(const {e} of v.events){
      // abcjs joins complete ties, but can leave two MIDI attacks for a
      // partial tie when a chord resolves to a single held note.
      const pitches=e.pitches||[],events=e.midiPitches||[]
      for(const [i,note] of events.entries()){
        const a=note.start*score.seconds,b=(note.start+note.duration)*score.seconds
        if(!(b>a))continue
        const held=tied.get(note.pitch)
        const join=held&&Math.abs(held[1]-a)<1e-5
        const span=join?held:[a,b,note.pitch,note.volume??90]
        if(join)span[1]=b
        else notes.push(span)
        tied.delete(note.pitch)
        if(pitches.length===events.length&&pitches[i].startTie&&note.duration<=e.duration+1e-6)tied.set(note.pitch,span)
      }
    }
    return {name:v.label,notes}
  })
  return {score,parts,midiTempoMap:map,staffMeter:score.meter}
}

// Verify pitches, attacks and releases after parsing the new source. In
// particular, introducing an accidental must not retune a later note.
function same(expected,next){
  if(expected.length!==next.parts.length)return false
  const clock=midiClock(next.midiTempoMap)
  const order=(x,y)=>x.start-y.start||x.pitch-y.pitch||x.end-y.end
  return expected.every((p,i)=>{
    const actual=music(next.parts[i],clock).notes.sort(order)
    const target=music(p,clock).notes.sort(order)
    return actual.length===target.length&&actual.every((n,j)=>
      n.pitch===target[j].pitch&&n.start===target[j].start&&n.end===target[j].end)
  })
}
function direct(score,voice,before,after){
  if(!before||after&&(before[0]!==after[0]||before[1]!==after[1]))return
  const e=voice.events.find(({e})=>e.midiPitches?.some(n=>n.pitch===before[2]&&
    Math.abs(n.start*score.seconds-before[0])<.0001))?.e
  if(!e||e.pitches?.length!==1||e.pitches[0].startTie||e.pitches[0].endTie||e.gracenotes)return
  const raw=score.text.slice(e.startChar,e.endChar)
  const token=/^((?:\s|"(?:[^"\n]*)"|\(\d+(?::\d*){0,2}|\(|\.)*)(?:[=^_]*[A-Ga-g][,']*)([\d/]*[\s)]*)$/
  if(!token.test(raw))return
  const name=after?pitch(after[2],score.signature,new Map()):'z'
  return score.text.slice(0,e.startChar)+raw.replace(token,(_,pre,len)=>pre+name+len)+score.text.slice(e.endChar)
}
function safeScore(state,text,checkNotes=true){
  if(!text||text.length>262144)return
  let next
  try{next=read(text)}catch{return}
  const score=state.score
  if(next.score.warnings>score.warnings||next.score.voices.length!==score.voices.length||
     score.voices.some((v,i)=>v.id!==next.score.voices[i].id||v.end!==next.score.voices[i].end))return
  if(checkNotes&&!same(state.parts,next))return
  return next
}
export function abcEditor(text,preferences={}){
  const state=read(text)
  state.history=[]
  // Store GM choices by ABC voice, independent of staff order and score text.
  const instruments=state.instruments={}
  for(const id of ['Vocal','Ins','1']){
    const value=preferences?.[id]
    if(value==='drums'||(Number.isInteger(value)&&value>=0&&value<=127))instruments[id]=value
  }
  function applyInstruments(){
    state.score.voices.forEach(({id},i)=>{
      const value=instruments[id]??0
      state.parts[i].drums=value==='drums'
      state.parts[i].program=value==='drums'?0:value
    })
  }
  function remember(entry){
    state.history.push(entry)
    if(state.history.length>30)state.history.shift()
  }
  applyInstruments()
  state.change=(kind,index,before,after)=>{
    const {score}=state
    if(kind==='instrument'){
      const id=score.voices[index].id
      remember({id,value:instruments[id]})
      instruments[id]=after.drums?'drums':after.program
      applyInstruments()
      return 'instrument'
    }
    if(kind==='undo'){
      const prior=state.history.at(-1)
      if(!prior)return
      if(typeof prior==='string')Object.assign(state,read(prior))
      else if(prior.value===undefined)delete instruments[prior.id]
      else instruments[prior.id]=prior.value
      state.history.pop()
      applyInstruments()
      return typeof prior==='string'?'abc':'instrument'
    }
    let next
    if(kind==='tempo'){
      if(score.tempos.size>1)fail('Plusieurs tempos. Modifie les champs Q: dans l’ABC.')
      // At tick zero an inline Q: takes precedence over the header.
      // Keep quoted text and comments intact, including literal "[Q:...]".
      const line='Q:1/4='+after
      const update=token=>token.replace(/^(\[?Q:\s*(?:"[^"\n]*"\s*)?)[^"\]%\n]+/,(_,prefix)=>prefix+'1/4='+after)
      let updated=score.text.split('\n').map(raw=>{
        if(raw.startsWith('Q:'))return update(raw)
        if(/^[A-Za-z]:(?![|:])/.test(raw))return raw // lyrics, titles, etc.
        return raw.replace(/"[^"\n]*"|%.*|\[Q:[^\]\n]*\]/g,token=>token.startsWith('[Q:')?update(token):token)
      }).join('\n')
      if(!/^Q:/m.test(updated))updated=updated.replace(/^K:/m,line+'\nK:')
      next=safeScore(state,updated,false)
      if(!next||next.midiTempoMap.length!==1||next.midiTempoMap[0][1]!==Math.round(60e6/after))
        fail('Tempo inchangé. Vérifie les indications Q: de la partition.')
    }else{
      const voice=score.voices[index]
      if(score.unfolded)
        fail('Reprises écrites. Modifie les notes dans le texte ABC.')
      next=safeScore(state,direct(score,voice,before,after))
      if(!next){
        if(/(^[MLK]:|\[[MLK]:)/m.test(score.text.slice(score.keyEnd)))
          fail('Changement de métrique ou de tonalité. Modifie cette mesure dans le texte ABC.')
        const track=music(state.parts[index],midiClock(state.midiTempoMap),[before,after].filter(Boolean))
        const edits=[]
        patchVoice(score,voice,track,edits)
        let updated=score.text
        for(const e of edits.reverse())updated=updated.slice(0,e.from)+e.value+updated.slice(e.to)
        next=safeScore(state,updated)
      }
    }
    if(!next)fail('Édition incompatible avec cette notation. ABC inchangé. Modifie la mesure dans le texte.')
    if(next.score.text===score.text)return
    remember(score.text)
    Object.assign(state,next)
    applyInstruments()
  }
  return state
}
