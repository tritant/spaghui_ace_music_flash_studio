const rate=48000
// Read-only stereo tap on the two monitor gains. Bar = smoothed RMS,
// marker and readout = held sample peak. This path never feeds the master.
function stereoMeter(ctx,gains,meter){
  const splitter=ctx.createChannelSplitter(2)
  for(const gain of gains)gain.connect(splitter)
  const channels=[...meter.querySelectorAll('.vuRow')].map((row,i)=>{
    const analyser=ctx.createAnalyser()
    analyser.fftSize=2048
    splitter.connect(analyser,i)
    return {analyser,row,number:row.querySelector('output'),samples:new Float32Array(2048),
      energy:0,peak:-Infinity,until:0}
  })
  let last=-1
  const pct=db=>Math.max(0,Math.min(100,(db+60)*100/60))+'%'
  return {
    tick(){
      const now=ctx.currentTime,dt=now-last
      if(dt<.025)return
      last=now
      for(const ch of channels){
        ch.analyser.getFloatTimeDomainData(ch.samples)
        let sum=0,peak=0
        for(let i=0;i<ch.samples.length;i++){
          const x=ch.samples[i]
          sum+=x*x
          peak=Math.max(peak,Math.abs(x))
        }
        const db=20*Math.log10(peak)
        const power=sum/ch.samples.length
        ch.energy+=(power-ch.energy)*(1-Math.exp(-dt/(power>ch.energy ? .09 : .3)))
        if(db>=ch.peak){ch.peak=db;ch.until=now+.65}
        else if(now>ch.until)ch.peak=Math.max(db,ch.peak-24*dt)
        if(peak===0&&ch.energy<1e-6)ch.peak=-Infinity
        ch.row.style.setProperty('--rms',pct(10*Math.log10(ch.energy)))
        ch.row.style.setProperty('--pk',pct(ch.peak))
        ch.row.classList.toggle('over',ch.peak>=0)
        ch.number.textContent=ch.peak< -60?'−∞':(ch.peak>0?'+':'')+ch.peak.toFixed(1).replace('.',',')
      }
    },
    close(){
      splitter.disconnect()
      for(const ch of channels){
        ch.row.removeAttribute('style')
        ch.row.classList.remove('over')
        ch.number.textContent='−∞'
      }
    }
  }
}

// A single clock for the raw file, short DSP windows and the exported WAV.
// Loop bounds are exclusive at the end and are rounded once to whole frames.
export function transport({context,service,eq,graphs,showTime,onStop,onError,meter}){
  let active=null
  const elapsed=(job,at=job.ctx.currentTime)=>job.when==null?0:Math.max(0,Math.round((at-job.when)*rate))
  function position(job,frames=elapsed(job)){
    const pos=job.offset+frames
    return job.loop?job.lo+(pos-job.lo)%(job.hi-job.lo):Math.min(job.hi,pos)
  }
  function looping(node,lo,hi){
    node.loopStart=lo/rate
    node.loopEnd=hi/rate
    node.loop=true
  }
  function stop(){
    const job=active
    if(!job)return
    const frames=elapsed(job)
    const covered=job.off||job.waiting||job.next==null?frames:Math.min(frames,job.next)
    active=null
    clearTimeout(job.timer)
    cancelAnimationFrame(job.raf)
    eq.stop()
    job.meter.close()
    job.controller.abort()
    job.a.onended=null
    try{job.a.stop()}catch{}
    job.a.disconnect()
    for(const node of job.gains)node.disconnect()
    for(const v of job.voices){
      v.node.onended=null
      try{v.node.stop()}catch{}
      v.node.disconnect()
      v.gain.disconnect()
    }
    job.b.disconnect()
    onStop(position(job,covered)/rate)
  }
  // Never leave the silent reference clock running beyond the last processed
  // frame. The audio thread may reach that point before JS wakes up.
  function underrun(job,at=job.ctx.currentTime){
    if(active!==job||job.off||job.waiting||job.next==null||at<job.end)return false
    stop()
    onError(Error('Lecture en pause · Calcul du master trop lent. Clique sur Lecture pour reprendre au même endroit.'))
    return true
  }
  function update(values,at=0){
    const job=active
    if(!job)return
    job.values=values
    const levels=job.waiting?[values[0]+values[1],0]:values
    job.gains.forEach(({gain},i)=>{
      if(job.levels?.[i]===levels[i])return
      if(job.when==null)gain.value=levels[i]
      else{
        const now=Math.max(at,job.ctx.currentTime)
        gain.cancelScheduledValues(job.ctx.currentTime)
        gain.setValueAtTime(gain.value,now)
        gain.linearRampToValueAtTime(levels[i],now+.008)
      }
    })
    job.levels=levels
  }
  function tick(job){
    if(active!==job||underrun(job))return
    const t=position(job)/rate
    while(job.changes.length&&job.changes[0].at<=job.ctx.currentTime){
      const {meta}=job.changes.shift()
      if(meta)graphs.block(meta)
      else graphs.stop()
    }
    showTime(t)
    job.meter.tick()
    eq.tick(t)
    job.raf=requestAnimationFrame(()=>tick(job))
  }
  function clock(job){
    if(job.when!=null)return
    job.when=Math.ceil(job.ctx.currentTime*rate+2048)/rate
    job.a.start(job.when,job.offset/rate)
    tick(job)
  }
  async function block(job,start,frames,params){
    const response=await service({action:'preview',start,frames,...params},job.controller.signal)
    const tail=Number(response.headers.get('X-Trace-Bytes'))
    const bytes=await response.arrayBuffer()
    if(!Number.isSafeInteger(tail)||tail<1||bytes.byteLength!==frames*8+tail)
      throw Error('Bloc audio incomplet.')
    const meta=JSON.parse(new TextDecoder().decode(new Uint8Array(bytes,frames*8)))
    if(meta.start!==start)throw Error('Position d’écoute incorrecte.')
    return {pcm:new Float32Array(bytes,0,frames*2),meta}
  }
  async function windowAt(job,origin,params,sizeLimit){
    // A short selection repeats natively. Longer loops stitch the tail to
    // the head on the same sample grid before the next window is scheduled.
    const short=job.loop&&job.hi-job.lo<=2*rate
    const start=short?job.lo:position(job,origin)
    const size=short?job.hi-job.lo:Math.min(sizeLimit,job.loop?Infinity:job.hi-start)
    if(!size)return
    const n=Math.min(job.hi-start,size)
    const parts=[await block(job,start,n,params)]
    if(active!==job||job.off||job.exported)return
    if(n<size)parts.push(await block(job,job.lo,size-n,params))
    if(active!==job||job.off||job.exported)return
    const buffer=job.ctx.createBuffer(2,size,rate)
    for(let ch=0;ch<2;ch++){
      const target=buffer.getChannelData(ch)
      let dest=0
      for(const {pcm} of parts)for(let i=ch;i<pcm.length;i+=2)target[dest++]=pcm[i]
    }
    return {buffer,short,parts,n,origin,params,final:short||(!job.loop&&start+size===job.hi)}
  }
  function schedule(job,chunk){
    const {ctx}=job
    clock(job)
    const {buffer,short,parts,n,origin,final,full}=chunk
    // Prefetched windows start exactly at the previous buffer's end, even
    // when the response arrives early. Edits still take effect immediately.
    const append=job.next!=null&&origin===job.next&&!job.waiting&&job.current?.params===chunk.params
    const earliest=full||short?job.when:job.when+origin/rate
    const at=append?job.end:Math.max(earliest,Math.ceil(ctx.currentTime*rate+768)/rate,(job.last??0)+.012)
    if(underrun(job,append?ctx.currentTime+128/rate:at))return
    const frame=elapsed(job,at)
    const from=full?position(job,frame):short?position(job,frame)-job.lo:frame-origin
    if(from>=buffer.length){
      if(!final)throw Error('Calcul du passage trop lent pour la lecture en direct.')
      // The dry source owns onended. Leave it the last samples instead of
      // asking for the same late tail again before its callback runs.
      job.end=Infinity
      return
    }
    // Keep the settings that produced this audio, even if a newer request
    // is waiting. The next transition needs the correct fade decision.
    const node=ctx.createBufferSource(),gain=ctx.createGain()
    const v={node,gain,params:chunk.params,at,until:short||full&&job.loop?Infinity:at+(buffer.length-from)/rate}
    node.buffer=buffer
    if(short)looping(node,0,buffer.length)
    if(full&&job.loop)looping(node,job.lo,job.hi)
    node.connect(gain);gain.connect(job.b)
    if(!append){
      // An edit can supersede an already scheduled future window. Cancel it
      // before it plays and crossfade only the voice sounding at the edit.
      for(const old of job.voices){
        if(old.until<=at)continue
        if(old.at>=at){
          old.node.stop(at)
          old.until=at
          continue
        }
        const end=Math.min(old.until,at+384/rate)
        old.gain.gain.setValueAtTime(1,at)
        old.gain.gain.linearRampToValueAtTime(0,end)
        gain.gain.setValueAtTime(0,at)
        gain.gain.linearRampToValueAtTime(1,end)
        old.node.stop(end)
        old.until=end
      }
      job.last=at
    }
    job.voices.add(v)
    node.onended=()=>{
      job.voices.delete(v)
      node.disconnect()
      gain.disconnect()
      if(job.current===v)underrun(job)
    }
    node.start(at,from/rate)
    job.current=v
    job.next=final?null:origin+buffer.length
    job.end=final?Infinity:job.when+job.next/rate
    job.changes=job.changes.filter(x=>x.at<at)
    if(!parts)job.changes.push({at,meta:null})
    else{
      const split=job.when+(origin+n)/rate
      if(parts.length===1||at<split)job.changes.push({at,meta:parts[0].meta})
      if(parts.length>1)job.changes.push({at:Math.max(at,split),meta:parts[1].meta})
    }
    if(job.waiting){
      job.waiting=false
      update(job.values,at)
    }
  }
  function pump(job){
    if(active!==job||job.off||underrun(job)||job.inflight&&!job.exported)return
    clearTimeout(job.timer)
    let origin=elapsed(job)
    // Web Audio can reach EOF before its queued onended event is dispatched.
    // Never start a chain of empty promises that would starve that event.
    if(!job.loop&&job.offset+origin>=job.hi){
      if(job.when==null)stop() // An initial seek rounded to EOF has no clock yet.
      return
    }
    const prefetch=job.sent===job.version
    if(prefetch){
      if(job.end===Infinity)return
      const wait=job.end-job.ctx.currentTime-1.35
      if(wait>0){job.timer=setTimeout(()=>pump(job),Math.max(5,wait*1000));return}
      origin=job.next
    }
    const version=job.sent=job.version
    if(job.exported){
      schedule(job,{buffer:job.exported.buffer,final:true,full:true,params:job.params})
      return
    }
    // At a settings change the previous audio keeps playing during the
    // request. Leave room both for that elapsed time and the next fetch.
    const switching=!prefetch&&job.when!=null
    const size=switching?2*rate:72000
    const requested=job.ctx.currentTime
    if(switching){
      const advance=Math.max(0,Math.min(1,2*(job.latency||0)+.1-2))
      const available=job.waiting?Infinity:Math.max(0,job.end-requested-.025)
      const tail=job.loop?Infinity:Math.max(0,job.hi-job.offset-origin-size)
      origin+=Math.min(tail,Math.floor(Math.min(advance,available)*rate))
    }
    job.inflight=true
    windowAt(job,origin,job.params,size).then(chunk=>{
      if(active!==job||job.off||!chunk||job.exported)return
      const delay=job.latency=job.ctx.currentTime-requested
      // Leaving bypass on a cold engine can cost more than half a window.
      // Keep playing the source and use the measured lead once in that case.
      if(job.waiting&&job.version===version&&!chunk.final&&job.primed!==version&&
          origin+size-elapsed(job)<(delay+.05)*rate){
        job.primed=version
        job.sent=-1
        return
      }
      // An already requested continuation uses the settings being heard.
      // Queue it as a bridge even if the user moved a control in the meantime.
      if(job.version===version||(!job.waiting&&job.current&&
          (prefetch||job.end-job.ctx.currentTime<Math.max(.5,delay+.05))))
        schedule(job,chunk)
    }).catch(e=>{
      if(active!==job||job.off||job.version!==version)return
      stop()
      onError(e)
    }).finally(()=>{
      job.inflight=false
      if(active===job)pump(job)
    })
  }
  function start(raw,offset,values,params,loop,off,exported){
    stop()
    const ctx=context(),a=ctx.createBufferSource(),b=ctx.createGain()
    const job=active={ctx,a,b,offset:Math.round(offset*rate),loop,params,off,exported,
      lo:loop?Math.round(loop[0]*rate):0,hi:loop?Math.round(loop[1]*rate):raw.length,
      voices:new Set(),changes:[],version:0,sent:-1,controller:new AbortController(),
      when:null,gains:[ctx.createGain(),ctx.createGain()]}
    a.buffer=raw
    if(loop)looping(a,job.lo,job.hi)
    a.connect(job.gains[0])
    b.connect(job.gains[1])
    job.gains.forEach(g=>g.connect(ctx.destination))
    job.meter=stereoMeter(ctx,job.gains,meter)
    eq.connect(ctx,a,b)
    update(values)
    a.onended=()=>{if(active===job&&!underrun(job))stop()}
    if(off)clock(job)
    else pump(job)
  }
  function change(params,off,exported){
    const job=active
    if(!job||off===job.off&&exported===job.exported&&JSON.stringify(params)===JSON.stringify(job.params))return
    job.waiting=!off&&(job.off||job.waiting)
    job.params=params
    job.off=off
    job.exported=exported
    job.version++
    if(off){
      clearTimeout(job.timer)
      job.changes.length=0
      graphs.stop()
      clock(job)
    }
    else pump(job)
  }
  return {start,stop,update,change}
}
