// Read-only notation. Keep the editor ABC, the tempo map and the performed
// note times intact. Only quantize the visible systems for engraving.
import {midiClock,staffMeter} from './piano.js'
export {staffMeter}

const pitches=['C','^C','D','^D','E','F','^F','G','^G','A','^A','B']
const drums=new Map([
  [35,'F'],[36,'F'],[37,'c'],[38,'c'],[39,'c'],[40,'c'],
  [41,'A'],[43,'B'],[45,'d'],[47,'e'],[48,'f'],[50,'g'],
  [42,'^g'],[44,'D'],[46,'^a'],[49,'b'],[51,'a'],[52,'b'],[53,'a'],
  [55,'b'],[57,'b'],[59,'a']
])
function spell(n,altered){
  const octave=Math.floor(n/12)-5
  const name=pitches[n%12],sharp=name.startsWith('^')
  const letter=name.at(-1)+(octave>=0?"'":',').repeat(Math.abs(octave))
  const prefix=sharp===altered.has(letter)?'':sharp?'^':'='
  if(sharp)altered.add(letter)
  else altered.delete(letter)
  return prefix+letter
}

function staff(part,index,clock){
  let low=0
  const notes=part.notes.map(([a,b,n])=>{
    if(n<55)low++
    const start=Math.max(0,Math.round(clock.beats(a)*4))
    const end=part.drums?start+1:Math.max(start+1,Math.round(clock.beats(b)*4))
    return {start,end,n,onset:a}
  }).sort((a,b)=>a.start-b.start)
  // Never interpret track names as ABC directives or markup.
  const label=String(part.name||'').replace(/[^\p{L}\p{M}\p{N} ._()+-]/gu,' ').trim().slice(0,26)||'Piste '+(index+1)
  const clef=part.drums?'perc':low>notes.length/2?'bass':'treble'
  return {notes,drum:part.drums,header:'V:T'+index+' clef='+clef+' name="'+label+'"'}
}

function line(track,start,stop,{bar,group}){
  const cells=Array.from({length:stop-start},()=>new Map())
  for(const note of track.notes){
    if(note.start>=stop)break
    for(let i=Math.max(start,note.start);i<Math.min(stop,note.end);i++)
      cells[i-start].set(note.n,note)
  }
  let text='',altered=new Set()
  for(let i=0;i<cells.length;){
    const chord=cells[i]
    if(i%bar===0)altered.clear()
    let count=1
    while(i+count<cells.length&&(i+count)%bar){
      const other=cells[i+count]
      if(other.size!==chord.size||[...chord].some(([n,event])=>other.get(n)!==event))break
      count++
    }
    const length=[16,12,8,6,4,3,2,1].find(n=>n<=count&&(n<=group-(i%bar)%group||(i%bar)%group===0))
    const notes=[...chord.keys()].sort((a,b)=>a-b).map(n=>{
      if(track.drum)return drums.get(n)||'B'
      return spell(n,altered)+(cells[i+length]?.get(n)===chord.get(n)?'-':'')
    })
    const values=[...new Set(notes)]
    const duration=length===1?'':String(length)
    if(!values.length)text+='z'+duration
    else if(values.length===1)text+=values[0].replace(/-?$/,end=>duration+end)
    else text+='['+values.join('')+']'+duration
    i+=length
    if(i%bar===0)text+='|'
    if((i%bar)%group===0)text+=' '
  }
  return text
}

// Use engraved positions rather than a percentage of the page width.
// A beat containing sixteenth notes occupies more space than a held note.
function cursor(sheet){
  const line=document.createElementNS('http://www.w3.org/2000/svg','path')
  line.setAttribute('class','scorePlayhead')
  line.setAttribute('aria-hidden','true')
  let previousTop,previousSvg
  function reset(){
    line.remove()
    previousTop=previousSvg=null
  }
  function move(svg,points,time,offset){
    if(!points.length||!svg.isConnected)return reset()
    let lo=0,hi=points.length
    while(lo+1<hi){
      const mid=(lo+hi)>>1
      if(points[mid].at<=time)lo=mid
      else hi=mid
    }
    const p=points[lo]
    const fraction=Math.max(0,Math.min(1,(time-p.at)/(p.until-p.at||1)))
    const x=p.x+(p.end-p.x)*fraction
    const view=svg.viewBox.baseVal
    const scale=offset?Math.min(svg.clientWidth/view.width,svg.clientHeight/view.height):svg.clientWidth/view.width
    if(!scale||!Number.isFinite(x))return reset()
    const y=offset||Math.round(p.top*scale)
    if(previousSvg!==svg||previousTop!==y){
      // Stay inside the node. scrollIntoView would also move the graph.
      if(offset){
        const system=svg.parentElement
        const title=system.previousElementSibling.offsetTop
        if(title<sheet.scrollTop-1||offset+system.offsetHeight>sheet.scrollTop+sheet.clientHeight+1)
          sheet.scrollTop=title
      }else if(y<sheet.scrollTop||y+p.height*scale>sheet.scrollTop+sheet.clientHeight){
        sheet.scrollTop=Math.max(0,y-8)
      }
      if(previousSvg!==svg)svg.appendChild(line)
      line.setAttribute('d','M -5 0 H 5 L 0 7 Z M 0 3 V '+p.height)
      previousSvg=svg
      previousTop=y
    }
    const left=(x-view.x)*scale+(offset?(svg.clientWidth-view.width*scale)/2:0),visible=sheet.clientWidth
    if(sheet.scrollWidth>visible&&(left<sheet.scrollLeft+8||left>sheet.scrollLeft+visible-24))
      sheet.scrollLeft=Math.max(0,left-visible*.22)
    line.setAttribute('transform','translate('+x+' '+p.top+')')
  }
  return {move,reset}
}

// Invert the same timing anchors as the orange cursor. SVG coordinates
// already account for the graph transform, the scroll position and zoom.
function scorePoint(svg,event){
  const matrix=svg.getScreenCTM()
  if(!matrix)return null
  return new DOMPoint(event.clientX,event.clientY).matrixTransform(matrix.inverse())
}

function timeAt(points,x){
  if(!points.length||!Number.isFinite(x))return null
  for(const p of points){
    // Include the note head, which extends to the right of its anchor.
    if(x<=p.x+Math.min(9,Math.max(0,p.end-p.x)*.45))return p.at
    if(x<p.end)return p.at+(p.until-p.at)*(x-p.x)/(p.end-p.x)
  }
  // Blank paper beyond a short final bar is not a playback position.
  return null
}

// The original ABC can have pickups, repeats and its own tempo changes.
// Let abcjs resolve their times on the currently engraved page.
export function abcCursor(sheet,page,tune){
  const marker=cursor(sheet),svg=page.querySelector('svg')
  let points
  function prepare(){
    if(!points){
      const events=tune.setTiming().filter(e=>e.type==='end'||Number.isFinite(e.left))
      points=events.slice(0,-1).map((e,i)=>({
        at:e.milliseconds,until:events[i+1].milliseconds,x:e.left,end:e.endX??e.left,
        top:e.top,height:e.height
      }))
    }
  }
  return {
    playhead(seconds){
      if(seconds==null||!svg)return marker.reset()
      prepare()
      if(!points.length||seconds*1000>points.at(-1).until)return marker.reset()
      marker.move(svg,points,seconds*1000,0)
    },
    timeAtClick(event){
      if(!svg?.contains(event.target))return null
      const point=scorePoint(svg,event)
      if(!point)return null
      prepare()
      const row=points.find(p=>point.y>=p.top-4&&point.y<=p.top+p.height+4)
      if(!row)return null
      // A repeated section has one engraved position. Use its first pass.
      const ms=timeAt(points.filter(p=>p.top===row.top),point.x)
      return ms==null?null:ms/1000
    }
  }
}

// Each MIDI system has a single line of synchronized voices in 1/16 units.
// Include rests, tied notes and the final bar line as interpolation anchors.
function midiPositions(tune,svg,span){
  const group=tune.engraver.staffgroups[0]
  const positions=new Map()
  for(const voice of group.voices){
    let at=0
    for(const element of voice.children){
      if(element.type==='bar'&&at===span)positions.set(at,element.x)
      if(!(element.duration>0))continue
      positions.set(at,Math.min(element.x,positions.get(at)??Infinity))
      at+=Math.round(element.duration*16)
    }
  }
  const sorted=[...positions].sort((a,b)=>a[0]-b[0])
  return sorted.map(([at,x],i)=>({
    at,x,until:sorted[i+1]?.[0]??span,end:sorted[i+1]?.[1]??group.w,
    top:svg.viewBox.baseVal.y+3,height:svg.viewBox.baseVal.height-6
  }))
}

export function renderStaves(abc,sheet,page,data,report){
  const clock=midiClock(data.tempoMap||[[0,60e6/data.tempo]])
  const tracks=data.parts.map((part,i)=>staff(part,i,clock)).filter(t=>t.notes.length)
  let length=0
  for(const track of tracks)for(const note of track.notes)length=Math.max(length,note.end)
  if(!Number.isFinite(length)||length>64000)throw Error('Durée trop grande pour afficher les portées MIDI.')
  const meter=staffMeter(data.meter)
  const {bar}=meter,span=bar*Math.max(1,Math.min(8,Math.floor(40/bar)))
  const header=['X:1','M:'+meter.name,'L:1/16',...tracks.map(t=>t.header),'K:C'].join('\n')
  // Render only around the viewport. A full song can contain tens of
  // thousands of notes, especially with several percussion tracks.
  const marker=cursor(sheet),systems=[],layouts=new WeakMap()
  // Keep the frame invariant across measures. High notes, ledger lines
  // and ties affect the SVG viewBox, never the height of the node.
  let stride=0
  function fit(){
    if(!page.isConnected||!page.clientWidth||!page.firstElementChild)return
    const width=page.clientWidth
    const title=page.firstElementChild.offsetHeight
    const body=Math.ceil(width*(24+96*tracks.length)/1270)
    const step=body+title
    const count=Math.max(1,Math.floor(590/step))
    const height=tracks.length<=6?step*count:Math.min(step*count,890)
    const scrollbar=sheet.offsetHeight-sheet.clientHeight
    const position=stride?sheet.scrollTop/stride:(data.position||0)
    sheet.style.setProperty('--system-height',body+'px')
    sheet.style.setProperty('--staff-height',(height+scrollbar)+'px')
    if(step!==stride){
      stride=step
      sheet.scrollTop=Math.round(position*step)
    }
  }
  const resize=new ResizeObserver(fit)
  const observer=new IntersectionObserver(entries=>{
    for(const entry of entries){
      const el=entry.target
      if(!el.isConnected||!page.contains(el))continue
      if(!entry.isIntersecting){
        if(layouts.delete(el))el.replaceChildren()
        continue
      }
      if(el.childElementCount||el.dataset.failed)continue
      const start=Number(el.dataset.start),end=Math.min(start+span,Math.ceil(length/bar)*bar)
      const block=tracks.map((t,i)=>'V:T'+i+'\n'+line(t,start,end,meter)).join('\n')
      try{
        const [tune]=abc.renderAbc(el,header+'\n'+block,{responsive:'resize',selectTypes:[],staffwidth:1240,stretchlast:true,
          paddingtop:8,paddingbottom:8,staffsep:44,add_classes:true})
        // Keep even the outermost notes inside the fixed cell, without
        // stretching the music or breaking the SVG click coordinates.
        const svg=el.querySelector('svg')
        if(!svg)throw Error('Portée MIDI illisible.')
        const bounds=svg.getBBox(),view=svg.viewBox.baseVal
        const left=Math.min(0,bounds.x-5),top=Math.min(0,bounds.y-5)
        view.width=Math.max(view.width,bounds.x+bounds.width+5)-left
        view.height=Math.max(view.height,bounds.y+bounds.height+5)-top
        view.x=left
        view.y=top
        svg.setAttribute('preserveAspectRatio','xMidYMid meet')
        layouts.set(el,{svg,tune,span:end-start})
      }catch(e){
        el.dataset.failed='1'
        el.textContent='Portées illisibles à la mesure '+(start/bar+1)
        report(e.message,true)
      }
    }
  },{root:sheet,rootMargin:'320px 0px'})
  for(let start=0;start<length;start+=span){
    const el=document.createElement('div')
    el.dataset.start=start
    const range=document.createElement('div')
    range.className='measureRange'
    const first=1+start/bar,last=Math.min((start+span)/bar,Math.ceil(length/bar))
    range.textContent=first===last?'Mesure '+first:'Mesures '+first+' – '+last
    page.append(range,el)
    systems.push(el)
    observer.observe(el)
  }
  fit()
  resize.observe(page)
  return {
    position:()=>stride?sheet.scrollTop/stride:0,
    disconnect(){
      marker.reset()
      observer.disconnect()
      resize.disconnect()
      sheet.style.removeProperty('--staff-height')
      sheet.style.removeProperty('--system-height')
    },
    timeAtClick(event){
      const el=event.target.closest('[data-start]')
      const layout=layouts.get(el)
      if(!layout)return null
      const {svg,tune}=layout,point=scorePoint(svg,event)
      if(!point)return null
      const points=layout.points??=midiPositions(tune,svg,layout.span)
      const local=timeAt(points,point.x)
      if(local==null)return null
      const unit=Number(el.dataset.start)+local
      const seconds=clock.seconds(unit/4)
      // Quantization may place a very short drum hit just before the
      // printed note. Start early enough to hear its actual attack.
      if(Number.isInteger(unit)){
        let first=seconds
        for(const track of tracks)for(const note of track.notes){
          if(note.start>unit)break
          if(note.start===unit)first=Math.min(first,note.onset)
        }
        return first
      }
      return seconds
    },
    playhead(seconds){
      if(seconds==null||!systems.length)return marker.reset()
      const unit=clock.beats(seconds)*4
      const index=Math.min(systems.length-1,Math.floor(unit/span))
      const el=systems[index],layout=layouts.get(el)
      if(!layout){
        marker.reset()
        // A seek can land outside the lazy-rendered viewport.
        if(!el.dataset.failed)sheet.scrollTop=el.previousElementSibling.offsetTop
        return
      }
      layout.points??=midiPositions(layout.tune,layout.svg,layout.span)
      marker.move(layout.svg,layout.points,Math.min(layout.span,unit-index*span),el.offsetTop)
    }
  }
}
