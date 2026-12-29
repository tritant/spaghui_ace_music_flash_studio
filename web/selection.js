// Section.at uses pairs of 25 Hz frames and Python round (ties to even).
export function flashFrames(seconds){
  const pairs=seconds*25/2,i=Math.floor(pairs)
  return 2*(pairs-i===.5?i+i%2:Math.round(pairs))
}

// Firefox can round valueAsNumber before comparison with the exact WAV end.
export const pointSeconds=input=>input?.value?Number(input.value):NaN

// The active editor owns either a range, a single point, or the whole file.
// Range times match audio.edit, where a zero end means the last frame.
export function editSelection(canvas,player,seconds,{grid,context,load,save,setPoint,paint,report,original,joinAt,inserted,insertComparison=false,onRefresh}){
  const root=canvas.getRootNode()
  const find=s=>root.querySelector(s)
  const start=find('[data-key="start"]'),end=find('[data-key="end"]')
  const preview=find('#previewSelection'),all=find('#selectAllAudio'),info=find('#rangeInfo')
  const point=find('[data-key="cut"]'),around=find('#previewPoint')
  const hasRange=!!(start&&end)
  const previewLabel=preview?.textContent,aroundLabel=around?.textContent
  const compare=find('#compareVersion'),loop=find('#loopJoin'),stopCompare=find('#stopCompare')
  let previous=null
  const lifecycle=new AbortController()
  const {signal}=lifecycle
  let drag=null,playing=null,decoded=null,lastWasDrag=false
  const endTime=()=>end.value===''&&!end.validity.badInput?0:end.valueAsNumber
  const get=()=>[start.valueAsNumber,endTime()===0?seconds:endTime()]
  const valid=([a,b])=>a>=0&&b>a&&b<=seconds
  const format=s=>s.toFixed(3).replace('.',',')
  const pointValid=()=>pointSeconds(point)>=0&&pointSeconds(point)<=seconds
  function refresh(){
    if(hasRange){
      const range=get(),[a,b]=range
      const ok=valid(range)
      preview.disabled=!ok||(grid&&grid.range()[0]>=grid.range()[1])
      all.disabled=a===0&&b===seconds&&endTime()===0
      info.classList.toggle('bad',!ok)
      info.textContent=ok?format(a)+' – '+format(b)+' s  ·  Durée '+format(b-a)+' s':'Sélection hors du morceau'
    }else if(point){
      const ok=pointValid()
      around.disabled=!ok
      info.classList.toggle('bad',!ok)
      info.textContent=ok?format(pointSeconds(point))+' / '+format(seconds)+' s':'Point hors du morceau'
    }else{
      info.textContent='Morceau entier · '+format(seconds)+' s'
    }
    grid?.refresh()
    onRefresh?.()
    paint()
  }
  function display(a,b){
    start.value=a
    end.value=b||''
    refresh()
  }
  function commit(a,b){
    display(a,b)
    save(a,b)
  }
  function overlay(g,w,h){
    if(point&&pointValid()){
      const x=pointSeconds(point)/seconds*w
      g.fillStyle='#ffae44';g.fillRect(x-2,0,4,h);g.fillRect(x-6,0,12,8)
    }
    if(!hasRange)return
    const range=get()
    if(!valid(range))return
    const [x,y]=range.map(t=>t/seconds*w)
    if(x===0&&y===w)return
    g.fillStyle='rgba(6,15,28,.58)'
    g.fillRect(0,0,x,h);g.fillRect(y,0,w-y,h)
    g.fillStyle='rgba(109,233,200,.18)'
    g.fillRect(x,0,y-x,h)
    g.fillStyle='#98ffe0'
    g.fillRect(x,0,2,h);g.fillRect(y-2,0,2,h)
    g.fillRect(x,0,8,16);g.fillRect(y-8,h-16,8,16)
  }
  const timeAt=e=>{
    const r=canvas.getBoundingClientRect()
    const x=Math.min(1,Math.max(0,(e.clientX-r.left)/(r.width||1)))
    return grid?grid.at(x):seconds*x
  }
  function edge(t){
    const [a,b]=get()
    if(!valid([a,b])||a===0&&b===seconds)return
    const left=Math.abs(t-a),right=Math.abs(t-b)
    if(Math.min(left,right)*canvas.getBoundingClientRect().width<=7*(grid?.span??seconds))
      return left<right?b:a
  }
  function move(e){
    const t=timeAt(e)
    if(!drag){
      canvas.style.cursor=hasRange?(edge(t)==null?'crosshair':'ew-resize'):point?'crosshair':'pointer'
      return
    }
    if(e.pointerId!==drag.id)return
    if(!hasRange){
      if(point){
        point.value=grid?grid.snap(t):Math.min(seconds,+t.toFixed(3))
        refresh()
      }
      return
    }
    if(!drag.moved&&Math.abs(e.clientX-drag.x)<3)return
    drag.moved=true
    const time=grid?grid.snap(t):t===seconds?seconds:Math.min(seconds,+t.toFixed(3))
    if(drag.shift){
      const {begin,size,origin}=drag.shift
      const left=Math.max(0,Math.min(seconds-size,+(begin+t-origin).toFixed(3)))
      if(grid)display(...grid.shift(left,begin,size))
      else display(left,left+size>=seconds-1e-8?0:+(left+size).toFixed(6))
      return
    }
    const a=Math.min(drag.anchor,time),b=Math.max(drag.anchor,time)
    if(b>a)display(a,b===seconds?0:b)
    else display(...drag.previous)
  }
  canvas.onpointerdown=e=>{
    if(drag||!e.isPrimary||e.button!==0)return
    e.preventDefault()
    stop()
    canvas.setPointerCapture(e.pointerId)
    if(!hasRange){
      drag={id:e.pointerId,previous:point?.value}
      move(e)
      return
    }
    const t=timeAt(e)
    drag={id:e.pointerId,x:e.clientX,anchor:edge(t)??(grid?grid.snap(t):Math.min(seconds,+t.toFixed(3))),
      previous:[start.value,end.value],moved:false}
    const [begin,finish]=get()
    if(valid([begin,finish])&&(begin||finish!==seconds)&&t>begin&&t<finish&&edge(t)==null)
      drag.shift={begin,size:finish-begin,origin:t}
    onRefresh?.()
  }
  canvas.onpointermove=move
  canvas.onpointerup=e=>{
    if(drag?.id!==e.pointerId)return
    if(!hasRange){
      drag=null
      const at=timeAt(e)
      if(point){
        point.value=setPoint(at)??at
        if(pointValid())player.currentTime=pointSeconds(point)
        refresh()
      }else{
        player.currentTime=at
        paint()
      }
      return
    }
    move(e)
    const {moved}=drag
    lastWasDrag=moved
    drag=null
    if(moved)commit(start.valueAsNumber,endTime())
    else onRefresh?.()
    player.currentTime=moved?start.valueAsNumber:timeAt(e)
    paint()
  }
  canvas.onpointercancel=canvas.onlostpointercapture=e=>{
    if(drag?.id!==e.pointerId)return
    const {previous}=drag
    drag=null
    if(hasRange)display(...previous)
    else if(point){point.value=previous;refresh()}
  }
  function clearSelection(){
    stop()
    canvas.style.cursor='crosshair'
    if(!all.disabled)commit(0,0)
  }
  if(hasRange){
    all.onclick=clearSelection
    canvas.ondblclick=e=>{
      if(e.button!==0||drag||lastWasDrag)return
      e.preventDefault()
      clearSelection()
    }
  }
  // The cursor and Stop always use the edited timeline. The end of a
  // comparison loop is not the end of the original WAV.
  function versionTime(t){
    if(insertComparison&&playing.old&&playing.compareOffset!=null)
      return Math.max(0,Math.min(seconds,t+playing.compareOffset))
    if(!inserted||!playing.old||t<joinAt)return t
    return Math.min(seconds,t+Math.max(0,seconds-playing.node.buffer.duration))
  }
  function position(localLoop=false){
    if(!playing)return player.currentTime
    const {node,from,to,when}=playing
    if(!node)return from
    const t=from+Math.max(0,node.context.currentTime-when)
    if(playing.splice)return playing.splice.position((t-from)%node.buffer.duration)
    if(!node.loop)return versionTime(Math.min(to,t))
    const local=node.loopStart+(t-node.loopStart)%(node.loopEnd-node.loopStart)
    // Switching versions keeps the same offset around the first seam.
    return localLoop?local:versionTime(local)
  }
  function stop(seek=false,finished=false){
    if(!playing)return
    const t=finished?versionTime(playing.to):position()
    const {node,gain,frame,controller,timeout,started}=playing
    playing=null
    clearTimeout(timeout)
    controller.abort()
    cancelAnimationFrame(frame)
    if(node){
      node.onended=null
      if(started)node.stop()
      node.disconnect();gain.disconnect()
    }
    grid?.loopState(false)
    if(preview)preview.textContent=previewLabel
    if(around)around.textContent=aroundLabel
    if(compare){
      compare.textContent='Cette version'
      stopCompare.hidden=true
      if(loop)loop.classList.remove('primary')
    }
    if(seek)player.currentTime=Math.min(t,seconds)
    paint()
  }
  function volume(){
    if(playing?.gain)playing.gain.gain.value=player.muted?0:player.volume
  }
  player.addEventListener('volumechange',volume,{signal})
  player.addEventListener('seeking',()=>stop(),{signal})
  player.addEventListener('play',()=>stop(),{signal})
  let loading
  const getCutAudio=()=>loading??=load(signal).then(b=>decoded=b).catch(error=>{loading=null;throw error})
  if(preview)preview.onclick=()=>play(preview,grid?grid.range():get())
  if(around)around.onclick=()=>play(around,[Math.max(0,pointSeconds(point)-4),Math.min(seconds,pointSeconds(point)+4)])
  if(compare){
    compare.disabled=false
    compare.onclick=()=>{
      const old=!playing?.old,repeat=!!playing?.repeat,t=position(repeat)
      stop()
      play(compare,[t,seconds],old,repeat)
    }
    if(loop){
      loop.disabled=false
      loop.onclick=()=>{
        if(playing?.repeat){stop(true);return}
        const old=!!playing?.old
        stop()
        play(compare,[Math.max(0,joinAt-4),seconds],old,true)
      }
    }
    stopCompare.onclick=()=>stop(true)
  }
  async function play(button,range,old=false,repeat=false,splice=false){
    if(playing){stop(true);return}
    if(button!==compare&&!valid(range))return
    player.pause()
    let [from,to]=range
    const job=playing={from,to,old,repeat,controller:new AbortController()}
    if(button===compare)stopCompare.hidden=false
    if(splice)grid.loopState(true)
    else button.textContent='Chargement…'
    paint()
    try{
      const ctx=context()
      job.timeout=setTimeout(()=>{
        if(playing!==job)return
        stop()
        report('Sortie audio indisponible. Vérifie le périphérique de lecture du navigateur.',true)
      },5000)
      await ctx.resume()
      clearTimeout(job.timeout)
      if(playing!==job)return
      const samples=old?(previous||await original(job.controller.signal)):(decoded||await (grid?getCutAudio():load(job.controller.signal)))
      if(playing!==job)return
      if(old)previous=samples
      else decoded=samples
      if(button===compare){
        to=repeat?Math.min(samples.duration,joinAt+4):samples.duration
        const begin=repeat?Math.max(0,Math.min(joinAt,samples.duration)-4):0
        if(insertComparison&&old&&!repeat){
          // There is no matching original audio inside an insertion. Listen
          // from its seam, but preserve the exact edited listening position
          // and elapsed time when switching back. After the insertion align
          // the common suffix instead. Before the seam keep the same clock.
          const target=from,added=Math.max(0,seconds-to)
          if(from>=joinAt&&from<seconds)
            from=joinAt<to?Math.max(joinAt,from-added):Math.max(0,to-4)
          if(from<begin||from>=to)from=begin
          job.compareOffset=target<seconds?target-from:0
        }else if(inserted&&old&&!repeat&&from>=joinAt&&from<seconds){
          // Existing comparison behaviour in all other editors.
          const added=Math.max(0,seconds-to)
          from=joinAt<to?Math.max(joinAt,from-added):Math.max(0,to-4)
        }
        if(from<begin||from>=to)from=begin
        job.from=from;job.to=to
      }
      const gain=job.gain=ctx.createGain(),node=job.node=ctx.createBufferSource()
      if(splice&&!point)job.splice=grid.splicePreview(ctx,samples,from,to)
      node.buffer=job.splice?.clip||samples
      node.connect(gain);gain.connect(ctx.destination);volume()
      node.onended=()=>{if(playing===job)stop(true,true)}
      // Bound the sound in the audio thread, independently of display refresh.
      job.when=ctx.currentTime
      if(splice){
        node.loop=true
        if(point){
          node.loopStart=from;node.loopEnd=to
          node.start(job.when,from)
        }else node.start(job.when)
      }else if(repeat){
        node.loop=true;node.loopStart=Math.max(0,Math.min(joinAt,samples.duration)-4);node.loopEnd=to
        node.start(job.when,from)
        loop.classList.add('primary')
      }else node.start(job.when,from,to-from)
      job.started=true
      if(!splice)button.textContent=button===compare?(old?'Original':'Cette version'):'Arrêter l’écoute'
      const tick=()=>{
        if(playing!==job)return
        paint()
        job.frame=requestAnimationFrame(tick)
      }
      tick()
    }catch(error){
      if(playing===job){stop();report(error.message||String(error),true)}
    }
  }
  grid?.bind({get,commit,stop,paint,signal,load:getCutAudio,listen(button,range){
    stop()
    play(button,range,false,false,true)
  }})
  refresh()
  return {seconds,overlay,position,stop,snapPoint:point&&grid?grid.snap:null,
    get dragging(){return drag!==null},
    update(){stop();refresh()},dispose(){lifecycle.abort();stop();decoded=previous=null}}
}
