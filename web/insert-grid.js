// Insérer owns this timeline. Each marker carries a musical slot as well as a
// time: the tail must resume on the same beat, even after a fraction of a bar.
import {firstBeat,estimateMeter,meters} from './cut-adaptive.js'

export function sourceGrid(rhythm,seconds,settings={}){
  const grid=rhythm?.grid
  const fixed=settings.fixed&&Number.isFinite(settings.bpm)&&settings.bpm>=25&&settings.bpm<=300
  const bpm=fixed?settings.bpm:grid?.bpm||rhythm?.bpm
  if(!Number.isFinite(bpm)||bpm<1||bpm>1000)return null
  const manual=settings.manual&&Number.isFinite(settings.origin)
  const estimate=grid||(rhythm&&estimateMeter(rhythm,bpm,manual?settings.origin:rhythm.phase))
  const useMeter=meters.includes(settings.meter)&&(settings.manualMeter||(!estimate&&fixed))
  const meter=useMeter?settings.meter:estimate?.meter||4
  const compound=meter===6&&!!(useMeter?settings.compound:estimate?.compound)
  const saved=Number.isFinite(settings.origin)?Math.min(seconds,Math.max(0,settings.origin)):0
  const origin=manual?saved:grid?grid.origin??grid.times[grid.first]:rhythm?
    Math.min(seconds,firstBeat(rhythm,meter)):saved
  const free=grid?.free??settings.freeIntro??false
  const stitched=grid?.slots&&grid.meter===meter&&grid.compound===compound&&bpm===grid.bpm
  if(stitched&&origin===grid.origin)return grid
  const times=[],slots=[]
  if(grid&&(!fixed||stitched)){
    let k=grid.first
    if(manual)for(let i=0;i<grid.times.length;i++)
      if(Math.abs(grid.times[i]-origin)<=Math.abs(grid.times[k]-origin))k=i
    const delta=origin-grid.times[k],halve=!compound&&grid.compound
    const double=compound&&!grid.compound
    let extra=0
    for(let i=halve?k%2:0;i<grid.times.length;i+=halve?2:1){
      if(compound&&!manual&&grid.restarts?.includes(i))extra+=3
      // Changing only the downbeat must keep every previous seam and pickup.
      const slot=stitched?grid.slots[i]-grid.slots[k]:(i-k)*(halve ? .5 : double ? 2 : 1)+extra
      const t=grid.times[i]+delta
      if(t>=0&&t<=seconds){times.push(t);slots.push(slot)}
      if(double&&i+1<grid.times.length){
        const half=t+(grid.times[i+1]-grid.times[i])/2
        if(half>=0&&half<=seconds){times.push(half);slots.push(slot+1)}
      }
    }
  }else{
    const dt=(compound?30:60)/bpm
    for(let i=free?0:-Math.floor(origin/dt+1e-8);origin+i*dt<=seconds;i++){
      times.push(Math.max(0,origin+i*dt));slots.push(i)
    }
  }
  return times.length?{times,slots,bpm,meter,compound,origin,free,seconds,fixed:!!fixed,confidence:estimate?.confidence||0}:null
}

// Prefer a nearby attack in the new passage. No detected attack or a short
// quiet passage keeps the pulse of the backing track. No changes to the WAV.
function attack(rhythm,t,dt){
  if(!rhythm?.flux)return t
  const {flux,bass,hz}=rhythm
  const radius=Math.min(.065,dt*.18)
  let best=0,time=t
  for(let i=Math.max(0,Math.ceil((t-radius)*hz));i<flux.length&&i<=(t+radius)*hz;i++){
    const score=(flux[i]+bass[i])*(1-.65*Math.abs(i/hz-t)/radius)
    if(score>best){best=score;time=i/hz}
  }
  return time
}

export function insertGrid(source,at,seconds,rhythm){
  const {times,slots,bpm,meter,compound,free}=source
  const added=seconds-source.seconds
  if(!(added>0&&at>=0&&at<=source.seconds&&times.length))return null
  const next=times.findIndex(t=>t>=at)
  const split=next<0?times.length:next
  const before=times.slice(0,split),after=times.slice(split).map(t=>t+added)
  const interval=(compound?30:60)/bpm,local=[]
  for(let i=Math.max(1,split-4);i<Math.min(times.length,split+4);i++){
    const gap=times[i]-times[i-1]
    if(slots[i]-slots[i-1]===1&&gap>interval*.65&&gap<interval*1.5)local.push(gap)
  }
  local.sort((a,b)=>a-b)
  const dt=local.length?local[local.length>>1]:interval
  const middle=[],indices=[]
  // Do not fill a previously free intro with imaginary beats. A join rounded
  // to a Flash frame can fall up to 40 ms ahead of the actual first attack.
  if(!free||at>=times[0]-.040001){
    const prev=before.at(-1),end=at+added
    const start=times[split]??prev+dt
    const offset=Math.max(0,Math.ceil((at-start)/dt-1e-8))
    const slot=(slots[split]??slots.at(-1)+1)+offset
    for(let i=0;;i++){
      const target=start+(offset+i)*dt
      if(target>=end-1e-8)break
      const t=source.fixed?target:at+attack(rhythm,target-at,dt)
      if(t>=end||t-(middle.at(-1)??prev)<dt*.5||after[0]-t<dt*.5)continue
      middle.push(t);indices.push(slot+i)
    }
  }
  // Close incomplete bars at the second seam instead of rephasing the tail.
  const shift=middle.length&&after.length?
    Math.max(0,Math.ceil((indices.at(-1)+1-slots[split])/meter)*meter):0
  const out=before.concat(middle,after)
  const labels=slots.slice(0,split).concat(indices,slots.slice(split).map(n=>n+shift))
  const origin=source.origin>=at?source.origin+added:source.origin
  const first=labels.indexOf(0)
  return {...source,times:out,slots:labels,origin:first<0?origin:out[first],first:Math.max(0,first),seconds}
}
