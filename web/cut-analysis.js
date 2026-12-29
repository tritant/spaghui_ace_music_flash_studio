// Couper and Insérer. The video beat estimator accepts a positive onset envelope.
// Work in short packets, so the worker never retains a second copy of the song.
import {findBeat} from './visuals-analysis.js'
import {spectrum,resolvePulse,adaptiveGrid} from './cut-adaptive.js'

let spectral,passage,offset
const hz=100
let rate, flux, bass, lows, highs, peaks, last, low, previous, power, high, bottom, samples, tick, top

function begin(frames,sampleRate,insert){
  rate=sampleRate
  passage=insert
  offset=0
  peaks=new Float32Array(Math.ceil(frames/128))
  if(passage)frames=passage.end-passage.start
  spectral=!passage&&frames>=rate*10?spectrum(frames,rate):null
  flux=new Float32Array(Math.ceil(frames*hz/rate))
  bass=new Float32Array(flux.length)
  lows=new Float32Array(flux.length)
  highs=new Float32Array(flux.length)
  last=low=power=high=bottom=samples=tick=top=0
  previous=[0,0,0]
}

function chunk(left,right){
  // Keep the high-resolution waveform over the entire file. When the source
  // grid is known, only the inserted samples enter the rhythm analysis.
  if(passage){
    for(let i=0;i<left.length;i++){
      const bin=Math.floor((offset+i)/128)
      peaks[bin]=Math.max(peaks[bin],Math.abs(left[i]),Math.abs(right[i]))
    }
    const from=Math.max(0,passage.start-offset),to=Math.min(left.length,passage.end-offset)
    offset+=left.length
    if(to<=from)return
    left=left.subarray(from,to);right=right.subarray(from,to)
  }
  spectral?.add(left,right)
  const k=1-Math.exp(-2*Math.PI*160/rate)
  for(let i=0;i<left.length;i++){
    const l=left[i],r=right[i],x=(l+r)*.5
    low+=k*(x-low)
    bottom+=low*low
    high+=(x-last)**2
    power+=(l*l+r*r)*.5
    last=x
    if(!passage){
      const index=Math.floor(samples/128)
      peaks[index]=Math.max(peaks[index],Math.abs(l),Math.abs(r))
    }
    if(++samples*hz >= (tick+1)*rate){
      const bands=[Math.sqrt(bottom),Math.sqrt(power),Math.sqrt(high)]
      // Keep timbre separate for the meter, without changing tempo detection.
      lows[tick]=bands[0]
      highs[tick]=bands[2]
      bass[tick]=Math.max(0,bands[0]-previous[0])
      flux[tick]=bass[tick]*1.6+Math.max(0,bands[1]-previous[1])+Math.max(0,bands[2]-previous[2])
      top=Math.max(top,flux[tick])
      previous=bands
      tick++
      power=high=bottom=0
    }
  }
}

function finish(){
  if(passage){
    self.postMessage({peaks,passage:{flux,bass,hz}},[peaks.buffer,flux.buffer,bass.buffer])
    return
  }
  let rhythm=null
  if(tick>=hz*3 && top>1e-5){
    const {beat,phase}=findBeat(flux,hz)
    // Refine the phase on nearby attacks. Keep separate accent estimates for
    // different meters: a recurring loud attack is only a suggested downbeat.
    const accents=[], offsets=[]
    for(let t=phase;t<samples/rate;t+=beat){
      const mid=Math.round(t*hz)
      let best=mid, weight=0
      for(let j=Math.max(0,mid-5);j<=Math.min(tick-1,mid+5);j++){
        const w=flux[j]+bass[j]
        if(w>weight){weight=w;best=j}
      }
      accents.push(weight)
      if(weight>top*.04)offsets.push(best/hz-t)
    }
    if(offsets.length>=4){
      offsets.sort((a,b)=>a-b)
      const delta=offsets[Math.floor(offsets.length/2)]
      const bpm=60/beat,rounded=Math.round(bpm*100)/100
      const tempo=Math.abs(rounded-Math.round(rounded))<.015?Math.round(rounded):rounded
      // Keep the compact onset envelopes for meter changes at a corrected BPM.
      rhythm={bpm:tempo,phase:phase+delta,accents,flux,bass,lows,highs,hz}
    }
  }
  if(rhythm){
    rhythm=resolvePulse(rhythm)
    if(spectral)rhythm.grid=adaptiveGrid(spectral.finish(),rhythm)
  }
  self.postMessage({peaks,rhythm},rhythm?[peaks.buffer,flux.buffer,bass.buffer,lows.buffer,highs.buffer]:[peaks.buffer])
}
self.onmessage=({data})=>{
  if(data.rate)begin(data.frames,data.rate,data.insert)
  else if(data.left)chunk(data.left,data.right)
  else {finish();return}
  self.postMessage({next:true})
}
