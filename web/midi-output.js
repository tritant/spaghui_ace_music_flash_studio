// Only the piano roll routes notes to a MIDI device. ABC previews stay local.
import {notePlayer} from './notes.js'

const preference='ace-flash.midi-output.v1'
const local=['127.0.0.1','localhost','[::1]'].includes(location.hostname)
const stamp=t=>Math.floor(t/60)+':'+String(Math.floor(t%60)).padStart(2,'0')
const byte=(n,fallback)=>Number.isInteger(n)&&n>=0&&n<=127?n:fallback
const webPorts=new Map()

// Use one channel per program on this output, reserving channel 10 for drums.
// The MIDI file export still has its own independent multi-port mapping.
function sequence(parts,from){
  const channels=new Map(),initial=[],events=[]
  let first=Infinity,end=0
  for(const part of parts){
    const program=byte(part.program,0)
    for(const [a,b,n,v=90] of part.notes){
      if(!(a>=0&&b>a&&b<=601&&byte(n,-1)>=0&&v>0))continue
      first=Math.min(first,a)
      end=Math.max(end,b)
      if(b<=from)continue
      let ch=9
      if(!part.drums){
        if(!channels.has(program)){
          const i=channels.size
          if(i>=15)throw Error('Plus de 15 programmes mélodiques sur un seul port.')
          const id=i<9?i:i+1
          channels.set(program,id)
          initial.push([0,192+id,program,0])
        }
        ch=channels.get(program)
      }
      events.push([Math.max(a,from),144+ch,n,byte(v,90)],[b,128+ch,n,0])
    }
  }
  if(!end)throw Error('Aucune note dans le piano roll.')
  const start=from??first
  if(start>=end)throw Error('Le curseur est après la dernière note.')
  events.sort((a,b)=>a[0]-b[0]||a[1]-b[1])
  // Avoid cutting off the longer of overlapping notes on a shared channel.
  const held=new Map()
  for(const [time,status,n,v] of events){
    const key=(status&15)*128+n,count=held.get(key)||0
    held.set(key,count+(v?1:-1))
    if(v&&count>0)initial.push([time-start,status-16,n,0])
    if(v||count===1)initial.push([time-start,status,n,v])
  }
  return {events:initial,start,end}
}

async function native(url,data){
  const stop=data?.action==='stop'
  const response=await fetch(url,{
    method:data?'POST':'GET',headers:{'X-ACE-MIDI':'1'},cache:'no-store',
    body:data?JSON.stringify(data):undefined,keepalive:stop,
    signal:stop?undefined:AbortSignal.timeout(5000)
  })
  const value=await response.json()
  if(!response.ok)throw Error(value.error||'Pilote Windows indisponible.')
  return value
}

export function midiPlayer(report,base,owner,signal){
  let active=null,seq=0,access=null,devices=[],windows=[],scanBusy=false
  let panel=null,enabled=local,choice='auto',requesting=false
  let lastScan=-Infinity,problem='',webProblem='',lastList=''
  try{choice=localStorage.getItem(preference)||'auto'}catch{}
  const internal=notePlayer(report)
  const info=text=>{if(panel)panel.querySelector('small').textContent=text}
  function stop(message=''){
    internal.stop(message)
    const s=active
    if(!s)return
    active=null
    clearInterval(s.timer);clearTimeout(s.openTimer);cancelAnimationFrame(s.frame)
    s.playhead(null)
    if(s.port&&webPorts.get(s.port.id)===s){
      webPorts.delete(s.port.id)
      try{
        s.port.clear()
        for(const key of s.notes)s.port.send([128+(key>>7),key&127,0])
      }catch{}
      s.port.close().catch(()=>{})
    }
    if(s.command)s.command('stop').catch(()=>{})
    report(message)
  }
  function selected(){
    if(choice==='auto')return devices.find(d=>/^Microsoft GS Wavetable Synth/i.test(d.name))
    return devices.find(d=>d.id===choice)
  }
  function update(){
    if(signal.aborted)return
    const outputs=Array.from(access?.outputs.values()||[]).filter(p=>p.state==='connected')
    devices=[...windows.map(d=>({...d,id:'win:'+d.id,nativeId:d.id,label:'Windows · '+d.label})),
      ...outputs.map(p=>({id:'web:'+p.id,name:p.name||p.id,label:'Web MIDI · '+(p.name||p.id),port:p}))]
    if(active&&!devices.some(d=>d.id===active.device.id)){
      stop('Sortie MIDI déconnectée. Relance la lecture pour utiliser le synthé interne.')
    }
    if(!panel)return
    const select=panel.querySelector('select')
    const auto=devices.find(d=>/^Microsoft GS Wavetable Synth/i.test(d.name))
    const missing=!['auto','internal'].includes(choice)&&!selected()
    const rows=[['auto','Auto · '+(auto?.name||'Synthé interne')],['internal','Synthé interne'],
      ...devices.map(d=>[d.id,d.label])]
    if(missing)rows.push([choice,'Sortie absente · Synthé interne'])
    const signature=JSON.stringify(rows)
    if(signature!==lastList){
      lastList=signature
      select.replaceChildren(...rows.map(([id,label])=>new Option(label,id)))
    }
    select.value=choice
    select.title=select.selectedOptions[0].text
    const refreshButton=panel.querySelector('.rollScan')
    refreshButton.hidden=!enabled&&!access
    refreshButton.disabled=scanBusy
    const webButton=panel.querySelector('.rollWeb')
    webButton.hidden=!!access||!window.isSecureContext||!navigator.requestMIDIAccess
    webButton.disabled=requesting
    webButton.textContent=requesting?'Accès en cours…':'Activer Web MIDI'
    const winStatus=windows.length===1?'1 sortie Windows détectée.':
      windows.length?windows.length+' sorties Windows détectées.':''
    let status=winStatus
    if(webProblem)status=[winStatus,webProblem].filter(Boolean).join(' ')
    else if(!access){
      if(winStatus)status+=webButton.hidden?'':' Web MIDI est facultatif.'
      else if(!window.isSecureContext)status='Web MIDI nécessite HTTPS ou localhost.'
      else if(!navigator.requestMIDIAccess)status='Synthé interne disponible. Web MIDI indisponible dans ce navigateur.'
      else status='Pour les sorties du navigateur, clique sur « Activer Web MIDI ».'
    }else if(!devices.length)status='Aucune sortie MIDI détectée. Synthé interne disponible.'
    else if(outputs.length)status=[winStatus,outputs.length+' sortie'+(outputs.length>1?'s':'')+' Web MIDI.'].filter(Boolean).join(' ')
    info(problem||(missing?'Sortie déconnectée. Synthé interne disponible.':status))
  }
  async function scan(){
    if(!enabled||scanBusy||signal.aborted)return
    scanBusy=true;lastScan=performance.now()
    if(panel)panel.querySelector('.rollScan').disabled=true
    try{
      const data=await native(base()+'/midi-outputs')
      enabled=!!data.supported
      windows=data.outputs||[]
    }catch{ /* The browser and internal routes remain usable without WinMM. */ }
    finally{scanBusy=false;update()}
  }
  async function detect(manual){
    if(manual){problem='';webProblem=''}
    if(access||requesting||!window.isSecureContext||!navigator.requestMIDIAccess){update();return}
    requesting=true;update()
    try{
      if(!manual){
        const permission=await navigator.permissions?.query({name:'midi'})
        if(permission?.state!=='granted'||signal.aborted)return
      }
      const result=await navigator.requestMIDIAccess({sysex:false})
      if(signal.aborted)return
      webProblem='';access=result
      access.addEventListener('statechange',update,{signal})
    }catch(error){
      if(manual)webProblem=['SecurityError','NotAllowedError'].includes(error?.name)?
        'Accès Web MIDI non autorisé.':'Web MIDI indisponible.'
    }finally{requesting=false;update()}
  }
  function attach(slot,cancelSeek){
    if(!slot){panel=null;return}
    if(slot!==panel){
      panel=slot;lastList=''
      panel.querySelector('select').onchange=e=>{
        cancelSeek();stop('Sortie modifiée. Relance la lecture.')
        choice=e.target.value;problem=''
        try{localStorage.setItem(preference,choice)}catch{}
        update()
      }
      panel.querySelector('.rollScan').onclick=()=>{
        problem='';webProblem=''
        update();scan()
      }
      panel.querySelector('.rollWeb').onclick=()=>detect(true)
      update()
      if(!access)detect(false)
      if(performance.now()-lastScan>1500)scan()
    }
  }
  function refresh(){
    if(panel?.isConnected&&performance.now()-lastScan>4800)scan()
  }
  async function play(source,parts,playhead=null,from=null){
    stop()
    const device=!source&&playhead&&selected()
    if(!device)return internal.play(source,parts,playhead,from)
    problem='';update()
    const s=active={device,playhead,notes:new Set()}
    report('Ouverture MIDI…')
    function fail(error){
      if(active!==s)return
      stop()
      problem=(error.message||'Sortie MIDI indisponible.')+' Lecture sur le synthé interne.'
      update()
      internal.play('',parts,playhead,from)
    }
    try{
      const {start,end,events}=sequence(parts,from)
      let origin,index=0,second=-1,checking=false
      if(device.port){
        const port=s.port=device.port
        if(webPorts.has(port.id))throw Error('Sortie déjà utilisée par un autre Studio.')
        webPorts.set(port.id,s)
        await Promise.race([port.open(),new Promise((_,reject)=>{
          s.openTimer=setTimeout(()=>reject(Error('Ouverture du port MIDI trop longue.')),5000)
        })])
        clearTimeout(s.openTimer)
        if(active!==s)return
        origin=performance.now()+60
        const send=()=>{
          if(active!==s)return
          try{
            if(performance.now()-origin>(end-start)*1000+150){stop('Lecture terminée.');return}
            const until=performance.now()+1200
            while(index<events.length&&origin+events[index][0]*1000<=until){
              const [at,status,a,b]=events[index++]
              if(status<192)s.notes.add((status&15)*128+a)
              port.send(status>=192?[status,a]:[status,a,b],origin+at*1000)
            }
          }catch(error){stop(error.message||'Sortie MIDI indisponible.')}
        }
        s.timer=setInterval(send,100)
        send()
      }else{
        const id=++seq,url=base()+'/midi-output'
        s.command=action=>native(url,{owner,seq:id,action,device:device.nativeId,
          events:action==='start'?events:undefined})
        const result=await s.command('start')
        if(active!==s)return
        if(result.ended){stop();return}
        origin=performance.now()-result.elapsed*1000
        s.timer=setInterval(async()=>{
          if(active!==s||checking)return
          checking=true
          try{
            const status=await s.command('status')
            if(active!==s)return
            if(status.ended)stop(status.error||'Lecture terminée.')
            else origin=performance.now()-status.elapsed*1000
          }catch{if(active===s)stop('Lecture MIDI Windows interrompue.')}
          finally{checking=false}
        },2000)
      }
      function follow(){
        if(active!==s)return
        const t=start+Math.max(0,performance.now()-origin)/1000
        if(t>=end+.15){stop('Lecture terminée.');return}
        playhead(Math.min(t,end))
        if(Math.floor(t)!==second){
          second=Math.floor(t)
          report('MIDI · '+stamp(t)+' / '+stamp(end)+' · '+device.name)
        }
        s.frame=requestAnimationFrame(follow)
      }
      follow()
    }catch(e){fail(e)}
  }
  window.addEventListener('pagehide',()=>stop(),{signal})
  signal.addEventListener('abort',()=>{stop();panel=null},{once:true})
  return {play,stop,attach,refresh,get playingMidi(){return !!active||internal.playingMidi}}
}
