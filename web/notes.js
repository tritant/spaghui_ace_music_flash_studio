// abcjs uses whole notes, including tempo changes folded into the timeline.
// Omit the accompaniment abcjs would improvise from chord symbols.
async function scoreNotes(source){
  const {default:abc}=await import('./abc.js')
  const tune=abc.parseOnly(source)[0]
  if(!tune)throw Error('Partition illisible.')
  const seconds=tune.millisecondsPerMeasure()/1000/tune.getBarLength()
  const {tracks}=tune.setUpAudio({chordsOff:true})
  const notes=[]
  for(const track of tracks)for(const e of track){
    if(e.cmd!=='note')continue
    notes.push([e.start*seconds,(e.start+e.duration)*seconds,e.pitch+(e.cents||0)/100,e.volume??90])
  }
  return notes
}

function sound(ctx,bus,start,end,pitch,velocity){
  const osc=ctx.createOscillator(),gain=ctx.createGain()
  osc.type='triangle'
  osc.frequency.value=440*2**((pitch-69)/12)
  const peak=Math.min(127,velocity)/600
  const attack=start+Math.min(.008,(end-start)/2)
  gain.gain.setValueAtTime(0,start)
  gain.gain.linearRampToValueAtTime(peak,attack)
  gain.gain.exponentialRampToValueAtTime(peak*.52,end)
  gain.gain.linearRampToValueAtTime(0,end+.04)
  osc.connect(gain);gain.connect(bus)
  osc.start(start);osc.stop(end+.05)
}

const clock=s=>Math.floor(s/60)+':'+String(Math.floor(s%60)).padStart(2,'0')

export function notePlayer(report){
  let active=null
  function stop(message=''){
    if(!active)return
    const {ctx,timer,timeout,frame,playhead}=active
    active=null
    clearTimeout(timeout);clearInterval(timer)
    if(frame!=null)cancelAnimationFrame(frame)
    playhead?.(null)
    ctx.close().catch(()=>{})
    report(message)
  }
  async function play(source,parts,playhead=null,startAt=null){
    stop()
    const label=source?'Partition':'MIDI'
    report('Préparation…')
    let session
    try{
      // Unlock audio synchronously in the click handler, before importing abcjs.
      const ctx=new AudioContext()
      session=active={ctx,playhead,midi:!source&&!!playhead}
      session.timeout=setTimeout(()=>{
        if(session===active)stop('Audio indisponible. Vérifie les autorisations du navigateur.')
      },5000)
      const [,events]=await Promise.all([ctx.resume(),source?scoreNotes(source):parts.flatMap(p=>p.notes)])
      if(session!==active)return
      clearTimeout(session.timeout)
      const notes=events.filter(([a,b,n,v=90])=>Number.isFinite(a)&&Number.isFinite(b)&&a>=0&&b>a&&n>=0&&n<=127&&v>0)
      if(!notes.length)throw Error(source?'Aucune note jouable dans la partition.':'Aucune note dans le piano roll.')
      notes.sort((a,b)=>a[0]-b[0])
      const offset=startAt??notes[0][0]
      const duration=notes.reduce((end,n)=>Math.max(end,n[1]),0)-offset
      if(duration<=0){stop('Le curseur est après la dernière note. Clique plus à gauche.');return}
      const clockBase=playhead?offset:0
      const bus=ctx.createDynamicsCompressor()
      bus.connect(ctx.destination)
      const origin=ctx.currentTime+.06
      let index=0,second=-1
      // Only schedule the next two seconds, even for long, dense arrangements.
      function tick(){
        if(session!==active)return
        try{
          const now=ctx.currentTime,elapsed=now-origin
          if(elapsed>=duration+.12){stop('Lecture terminée.');return}
          while(index<notes.length&&notes[index][0]-offset<elapsed+2){
            const [a,b,n,v=90]=notes[index++]
            const end=origin+b-offset
            // Retrigger sustained notes for the remainder of their duration.
            const start=Math.max(now,origin,origin+a-offset)
            if(end>start)sound(ctx,bus,start,end,n,v)
          }
          const current=Math.floor(clockBase+Math.max(0,Math.min(duration,elapsed)))
          if(current!==second){
            second=current
            report(label+' · '+clock(current)+' / '+clock(clockBase+duration))
          }
        }catch(e){stop(e.message||'Lecture impossible.')}
      }
      // A seek and the MIDI ruler both use absolute time in the file.
      if(playhead){
        const follow=()=>{
          if(session!==active)return
          playhead(offset+Math.min(duration,Math.max(0,ctx.currentTime-origin)))
          session.frame=requestAnimationFrame(follow)
        }
        follow()
      }
      session.timer=setInterval(tick,120)
      tick()
    }catch(e){
      if(!session)report('Audio indisponible dans ce navigateur.')
      else if(session===active)stop(e.message||'Lecture impossible.')
    }
  }
  return {play,stop,get playingMidi(){return !!active?.midi}}
}
