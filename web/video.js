import {Film,planCuts} from './visuals-gl.js'
import {highlight} from './highlight.js'
import {exportFilm,canExport} from './visuals-export.js'

export async function video({canvas,player,c,buffer,files,saveBlob,notify,action,signal}){
  if(!c.src)throw Error('Sélectionne la génération à illustrer.')
  if(action==='mp4'&&!canExport())throw Error('Export MP4 indisponible dans ce navigateur. Essaie Chrome ou Edge avec WebCodecs.')
  const picks=(c.themes?.length?c.themes:['fflow'])
  if(picks.some(n=>['still','gallery','blocks'].includes(n))&&!files.length)throw Error('Ajoute une illustration pour ce thème.')
  notify('Analyse du rythme et des sections…')
  signal.throwIfAborted()
  const b=await buffer(c.src)
  signal.throwIfAborted()
  const film=new Film(canvas)
  let worker,live=false,closed=false,frame=null,unlisten
  const cleanup=()=>{
    if(closed)return
    closed=true
    signal.removeEventListener('abort',cleanup)
    if(frame!==null)cancelAnimationFrame(frame)
    unlisten?.()
    worker?.terminate()
    film.close()
  }
  signal.addEventListener('abort',cleanup,{once:true})
  try{
    worker=new Worker(new URL('./visuals-worker.js',import.meta.url),{type:'module'})
    const channels=[b.getChannelData(0),b.getChannelData(1)]
    const song=await new Promise((ok,fail)=>{
      signal.addEventListener('abort',()=>fail(Error('Interrompu')),{once:true})
      worker.onmessage=({data})=>data.error?fail(Error(data.error)):ok(data.song)
      worker.onerror=e=>fail(Error(e.message))
      worker.postMessage({channels,rate:b.sampleRate,options:{width:film.widest,bpm:Number(c.bpm)||0}})
    })
    worker.terminate()
    signal.throwIfAborted()
    const images=[]
    for(const file of [...files].slice(0,8)){
      const image=new Image(),url=URL.createObjectURL(file)
      image.src=url
      try{await image.decode();images.push(image)}finally{URL.revokeObjectURL(url)}
    }
    signal.throwIfAborted()
    film.title=c.title||''
    film.palette=c.palette||null;film.style=c.filter||null
    film.resize(action==='art'?'1:1':c.ratio||'16:9',action==='preview'?360:Number(c.quality)||720,1)
    film.setSong(song,{pcm:t=>channels[0][Math.floor(t*b.sampleRate)]||0})
    film.setPictures(images)
    const range=highlight(song,Number(c.excerpt)||song.duration)
    film.range=range;film.cuts=planCuts(song,picks,range)
    await film.ready
    signal.throwIfAborted()
    film.drawCards()
    if(action==='preview'){
      player.currentTime=range.from
      const wake=()=>{
        if(frame===null&&!closed&&!signal.aborted)frame=requestAnimationFrame(draw)
      }
      const draw=()=>{
        frame=null
        if(signal.aborted||closed)return
        film.draw(Math.min(range.to,Math.max(range.from,player.currentTime)))
        if(player.paused||player.ended)return
        if(player.currentTime>=range.to)player.pause()
        else wake()
      }
      const resume=()=>{
        if(player.currentTime>=range.to||player.currentTime<range.from)player.currentTime=range.from
        wake()
      }
      player.addEventListener('play',resume)
      player.addEventListener('seeked',wake)
      unlisten=()=>{
        player.removeEventListener('play',resume)
        player.removeEventListener('seeked',wake)
      }
      draw();await player.play();signal.throwIfAborted();wake();live=true
      notify('Aperçu · '+(60/song.beat).toFixed(1)+' BPM mesurés');return
    }
    player.pause()
    if(action==='art'){
      film.draw(range.from+(range.to-range.from)*.4)
      const png=await new Promise(ok=>canvas.toBlob(ok))
      signal.throwIfAborted()
      if(!png)throw Error('Capture indisponible.')
      saveBlob(png,'pochette.png')
    }else{
      let parts=[]
      await exportFilm({film,channels,range,fps:30,signal,
        progress:p=>notify('MP4 · '+Math.floor(100*p)+' %'),
        send:async(at,bytes)=>{
          const previous=new Blob(parts)
          if(at===previous.size)parts.push(bytes)
          else parts=[previous.slice(0,at),bytes,previous.slice(at+bytes.length)]
        }})
      signal.throwIfAborted()
      saveBlob(new Blob(parts,{type:'video/mp4'}),'studio.mp4')
    }
    notify('Export terminé.')
  }finally{
    if(!live)cleanup()
  }
}
