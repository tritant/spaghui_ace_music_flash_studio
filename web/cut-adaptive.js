// Couper only. Extract transient and harmony features while the worker is
// receiving audio. Store envelopes, never a second song-sized audio buffer.
import {transform} from './visuals-analysis.js'

export const meters=[2,3,4,5,6,7,8,9,12]
const H=200, rate=12000
const clamp=(v,lo,hi)=>Math.max(lo,Math.min(hi,v))
const sum=a=>a.reduce((s,x)=>s+x,0)
const mean=a=>sum(a)/a.length
const best=a=>a.indexOf(Math.max(...a))
const median=a=>a.slice().sort((x,y)=>x-y)[a.length>>1]
const array=n=>new Float64Array(n)
const peak=(a,t,r)=>{
  let v=0
  for(let i=Math.max(0,t-r);i<=t+r&&i<a.length;i++)v=Math.max(v,a[i])
  return v
}

// A short windowed low-pass kernel for each fractional read position.
// Packet boundaries, including 44.1 kHz input, must not create onsets.
function resampler(inputRate,consume){
  const step=inputRate/rate,width=Math.max(1,step),r=Math.ceil(10*width)
  const taps=Array.from({length:128},(_,k)=>{
    const a=array(2*r+1)
    for(let i=-r;i<=r;i++){
      const x=Math.PI*(i-k/128)/width
      a[i+r]=(x?Math.sin(x)/x:1)*(.54+.46*Math.cos(x/10))
    }
    const gain=1/sum(a)
    return a.map(x=>x*gain)
  })
  let offset=0,index=0,tail=new Float32Array(2*r)
  return (l,rgt)=>{
    const block=new Float32Array(tail.length+l.length)
    block.set(tail)
    for(let i=0;i<l.length;i++)block[tail.length+i]=(l[i]+rgt[i])*.5
    while(true){
      const t=index*step-offset,n=Math.floor(t)
      if(n+r>=l.length)break
      const filter=taps[Math.floor((t-n)*128)]
      let sample=0
      for(let j=0;j<filter.length;j++)sample+=filter[j]*block[n+r+j]
      consume(sample)
      index++
    }
    tail=block.slice(-tail.length)
    offset+=l.length
  }
}

// 3rd-order Butterworth bandpasses at the analysis rate of
// 12 kHz (three second-order sections). Keep the filter state across
// packets and accumulate power in 1 ms bins for bass attack timing.
function bassDetector(frames,compound=false){
  // Use the same 25–105 Hz band as the 6/8 listening test. Keep the
  // existing 25–110 Hz response for the regular bass alignment.
  const [gain,a1,a2,b1,b2,c1,c2]=compound?
    [8.8140061265398e-6,1.95826056791221,.958965521962899,1.964777139801003,.96744470760979,1.991063586360877,.99125370414652]:
    [1.0545021773351e-5,1.9557183118511,.95645590082219,1.962189251057,.96511525930430,1.9908595177494,.99104949553404]
  const energy=array(frames)
  let a=0,b=0,c=0,d=0,e=0,f=0
  return {push(x,index){
    const u=x*gain
    const v=a+u
    a=b+2*u+a1*v
    b=u-a2*v
    const w=c+v
    c=d+b1*w
    d=-v-b2*w
    const y=e+w
    e=f-2*w+c1*y
    f=w-c2*y
    energy[Math.floor(index/12)]+=y*y
  },finish(){
    return smooth(energy,2).map(v=>Math.sqrt(v/12))
  }}
}

export function spectrum(frames,inputRate){
  const n=Math.ceil(frames*H/inputRate)
  const bands=[array(n),array(n),array(n)],power=array(n)
  const harm=Array.from({length:24},()=>array(Math.ceil(n/4)))
  const bass=bassDetector(5*n),compoundBass=bassDetector(5*n,true)
  const ring=array(2048),previous=array(240)
  function windowFFT(size){
    const fft=transform(size),re=array(size),im=array(size)
    const window=re.map((_,i)=>.5-.5*Math.cos(2*Math.PI*i/(size-1)))
    return start=>{
      for(let i=0;i<size;i++)re[i]=ring[(start+i)&2047]*window[i]
      im.fill(0)
      fft(re,im)
      for(let i=1;i<=size/2;i++)re[i]=Math.sqrt(re[i]*re[i]+im[i]*im[i])
      return re
    }
  }
  const short=windowFFT(512),long=windowFFT(2048)
  const pitch=Array.from({length:308},(_,i)=>{
    const hz=i*rate/2048
    return hz>=38&&hz<=1800?((Math.round(12*Math.log2(hz/440))%12+12)%12)+(hz>165?12:0):-1
  })
  let count=0
  function push(x){
    if(count<n*60){bass.push(x,count);compoundBass.push(x,count)}
    ring[count++&2047]=x
    if(count>=256&&(count-256)%60===0){
      const i=(count-256)/60,z=short(count-512)
      for(let j=1;j<240;j++){
        const v=Math.log1p(5*z[j])
        if(i>0&&i<=n)bands[j<7?0:j<75?1:2][i-1]+=Math.max(0,v-previous[j])
        previous[j]=v
        if(j<6&&i<n)power[i]+=z[j]*z[j]
      }
      if(i<n)power[i]=Math.sqrt(power[i])
    }
    if(count>=1024&&(count-1024)%240===0){
      const i=(count-1024)/240
      if(i>=harm[0].length)return
      const z=long(count-2048)
      for(let j=1;j<pitch.length;j++)if(pitch[j]>=0)harm[pitch[j]][i]+=z[j]**.75
    }
  }
  const add=resampler(inputRate,push)
  return {add,finish(){
    const zero=new Float32Array(Math.ceil(inputRate/10))
    add(zero,zero)
    return {bands,power,harm,bass:bass.finish(),compoundBass:compoundBass.finish}
  }}
}

function normalize(x,width=5*H,floor=.12){
  const base=floor*mean(x)+1e-8,half=width>>1
  let s=0
  for(let j=0;j<half&&j<x.length;j++)s+=x[j]
  return x.map((v,i)=>{
    const right=i+width-half
    if(right<=x.length)s+=x[right-1]
    if(i>half)s-=x[i-half-1]
    return v/(base+s/(Math.min(x.length,right)-Math.max(0,i-half)))
  })
}
function smooth(x,sigma){
  const r=Math.round(4*sigma),w=array(2*r+1).map((_,i)=>Math.exp(-.5*((i-r)/sigma)**2))
  const scale=1/sum(w)
  return x.map((_,i)=>{
    let v=0
    for(let j=0;j<w.length;j++)v+=w[j]*x[clamp(i+j-r,0,x.length-1)]
    return v*scale
  })
}

// Test other subdivisions of the initial bar (e.g. 3 at 90 vs 4 at 120).
function pulse(env,rhythm,meter){
  const step=60*H/rhythm.bpm,bar=step*meter
  const avg=mean(env),x=env.map(v=>v-avg)
  const energy=x.reduce((s,v)=>s+v*v,0)
  let score=-1,winner=step,base=-1
  for(const m of meters){
    const lag=bar/m
    if(lag<.3*H||lag>H*60/45)continue
    for(let d=Math.round(lag)-6;d<=Math.round(lag)+6;d++){
      let total=0
      for(let i=d;i<x.length;i++)total+=x[i]*x[i-d]
      const fit=total/(energy+1e-9)
      if(m===meter)base=Math.max(base,fit)
      if(fit>score){score=fit;winner=lag}
    }
  }
  if(score<.07)return null
  return score>base+.035?winner:step
}

// Autocorrelation in overlapping 14-second windows, sampled every two
// seconds. Reuse an FFT for all lags and prefer smooth tempo trajectories.
function localPeriods(env,p){
  const size=8192,fft=transform(size),re=array(size),im=array(size)
  const lags=array(Math.ceil(.41*p/.15)).map((_,i)=>.8*p+i*.15)
  const penalty=lags.map(v=>Math.log(v/p))
  const history=[],scores=array(lags.length)
  for(let t=0;t<env.length;t+=2*H){
    const x=env.subarray(Math.max(0,t-7*H),t+7*H),avg=mean(x)
    re.fill(0);im.fill(0)
    for(let j=0;j<x.length;j++)re[j]=(x[j]-avg)*Math.abs(Math.sin(Math.PI*j/(x.length-1)))**.9
    fft(re,im)
    for(let j=0;j<size;j++)re[j]=re[j]*re[j]+im[j]*im[j]
    im.fill(0);fft(re,im)
    const corr=d=>{
      const a=Math.floor(d)
      return (re[a]+(re[a+1]-re[a])*(d-a))/(re[0]+1e-6)
    }
    const prev=scores.slice(),back=new Uint16Array(lags.length)
    for(let i=0;i<lags.length;i++){
      let value=t?-Infinity:0
      if(t)for(let j=0;j<lags.length;j++){
        const v=prev[j]-95*(penalty[i]-penalty[j])**2
        if(v>value){value=v;back[i]=j}
      }
      const d=lags[i]
      scores[i]=value+corr(d)+.8*corr(2*d)+.55*corr(3*d)+.42*corr(4*d)-.8*penalty[i]**2
    }
    history.push(back)
  }
  let index=best(scores)
  const periods=array(history.length)
  for(let i=periods.length-1;i>=0;i--){
    periods[i]=lags[index]
    index=history[i][index]
  }
  return periods
}

// Second dynamic program: choose actual beat positions. A single loud
// offbeat must not pull the rest of the track away from the local pulse.
function track(env,periods){
  const n=env.length,cost=array(n),back=new Int32Array(n)
  const min=Math.floor(Math.min(...periods)*.84),max=Math.floor(Math.max(...periods)*1.16)
  for(let i=0;i<n;i++){
    const x=i/(2*H),k=Math.floor(x)
    const p=periods[k]+(x-k)*((periods[k+1]??periods[k])-periods[k])
    let top=0,prev=-1
    for(let j=Math.max(0,i-max);j<=i-min;j++){
      const value=cost[j]-1000*((i-j)/p-1)**2
      if(value>top){top=value;prev=j}
    }
    cost[i]=env[i]+top
    back[i]=prev
  }
  const start=n-Math.floor(periods.at(-1)),path=[]
  for(let j=start+best(cost.subarray(start));j>=0;j=back[j])path.push(j)
  return path.reverse()
}

function profile({bands,power,harm},ticks,env){
  const [low,mid,high]=bands.map(x=>normalize(smooth(x,2))),bass=normalize(power)
  function change(t,offset){
    const k=Math.round(t/4)
    let dot=0,left=0,right=0
    for(let i=offset;i<offset+12;i++){
      const bin=harm[i]
      const a=sum(bin.subarray(Math.max(0,k-14),k)),b=sum(bin.subarray(k,k+14))
      dot+=a*b;left+=a*a;right+=b*b
    }
    return 1-dot/(Math.sqrt(left*right)+1e-6)
  }
  const average=(a,i,j)=>i>=a.length?0:mean(a.subarray(i,j))
  return [
    t=>peak(env,t,7),t=>peak(low,t,7),t=>average(bass,t+1,t+23),
    t=>peak(mid,t,7),t=>peak(high,t,7),t=>change(t,0),t=>change(t,12),
    t=>average(high,t+8,t+32)
  ].map(fn=>{
    const row=normalize(Float64Array.from(ticks,fn),25,.15)
    const avg=mean(row),sd=Math.sqrt(mean(row.map(v=>(v-avg)**2)))
    return row.map(v=>clamp((v-avg)/(sd+1e-6),-2,2))
  })
}

// Leave one bar out and predict the accents from its neighbours. Compare
// local patterns too, since the arrangement often changes between sections.
function measure(rows){
  const weights=[.6,.7,1,.4,-.25,1.1,1.3,.15],n=rows[0].length
  const votes=rows[0].map((_,i)=>rows.reduce((s,row,j)=>s+weights[j]*row[i],0))
  function fit(row,m,parts){
    let result=0
    for(let j=0;j<parts;j++){
      const start=Math.floor(j*n/parts),count=Math.floor((Math.floor((j+1)*n/parts)-start)/m)
      const block=row.subarray(start,start+count*m),avg=mean(block),sums=array(m)
      for(let i=0;i<block.length;i++)sums[i%m]+=block[i]
      let error=0,spread=0
      for(let i=0;i<block.length;i++){
        error+=((sums[i%m]-block[i])/(count-1)-block[i])**2
        spread+=(block[i]-avg)**2
      }
      result+=1-error/(spread+1e-5*block.length)
    }
    return result/parts
  }
  const parts=Math.max(1,Math.floor(n/64))
  const ranked=meters.filter(m=>n>=3*m).map(m=>{
    const strength=rows.map(row=>(fit(row,m,1)+fit(row,m,parts))/2)
    const phase=array(m)
    votes.forEach((v,i)=>phase[i%m]+=v/Math.ceil((n-i%m)/m))
    const score=.6*mean(strength)+.4*Math.max(...strength)+({4:.028,3:.012,6:.008}[m]||0)-.002*m
    return {meter:m,score,phase,first:best(phase)}
  }).sort((a,b)=>b.score-a.score)
  let pick=ranked[0]
  // A repeated two-bar riff may outscore the bar. Require the accent to
  // land in the same position in both halves before folding the phrase.
  if([8,9,12].includes(pick.meter))for(const d of [4,3,6]){
    const shorter=ranked.find(r=>r.meter===d)
    if(pick.meter%d||shorter.score<.85*pick.score)continue
    let matches=true
    for(let j=0;j<pick.meter;j+=d)
      if(best(pick.phase.subarray(j,j+d))!==shorter.first)matches=false
    if(matches){pick=shorter;break}
  }
  const runner=ranked.find(r=>r!==pick&&r.meter%pick.meter!==0)
  const margin=clamp((pick.score-Math.max(0,runner?.score||0))/.15,0,1)
  const confidence=Math.round(95*Math.sqrt(clamp(pick.score,0,1))*(.5+.5*margin)*Math.min(1,n/(pick.meter*8)))
  return {...pick,confidence}
}

function intro(env,power,ticks){
  const ref=power.slice().sort()[Math.floor(.97*power.length)]
  if(!ref)return 0
  const hits=[],low=[]
  for(const t of ticks){
    hits.push(peak(env,t,10))
    low.push(peak(power,t,11)/ref)
  }
  // Look for a sustained entrance, never just the first kick. Keep a
  // rhythmically established opening even when it has no bass at all.
  for(let i=4;i+8<=hits.length;i++){
    if(ticks[i]<2*H||low[i]<.55||hits[i]<1.1)continue
    const before=low.slice(Math.max(0,i-8),i),after=low.slice(i,i+8)
    if(Math.max(...before)>.35||after.filter(v=>v>.5).length<4)continue
    // Do not mistake a break later in the song for its opening. A long
    // melodic intro may carry accents even without the main rhythm section.
    if(i>=8){
      const early=low.slice(0,i)
      if(early.filter(v=>v>.5).length>i*.1)continue
      if(median(after)>8*median(early)&&low.slice(i+8,i+16).filter(v=>v>.5).length>=4)return i
    }
    // A few clustered notes can match a backwards projection of the
    // groove. Require support across the opening, including its second
    // half. Preserve a regular half-time pattern as well.
    const opening=hits.slice(0,i),split=Math.floor(i/2)
    const density=row=>row.filter(v=>v>=1).length/row.length
    const steady=density(opening.slice(0,split))>=.6&&density(opening.slice(split))>=.6
    const alternate=i>=6&&[0,1].some(k=>density(opening.filter((_,j)=>j%2===k))>=.85)
    if(steady||alternate)continue
    if(hits.slice(i,i+8).filter(v=>v>1).length>=5&&median(after)>=4*median(before))return i
  }
  return 0
}

// In a compound groove the two main accents alternate in bass strength,
// with hits on the thirds rather than the halves of those pulses.
function compound(env,power,ticks,first){
  const pairs=[]
  let count=0,down=0,up=0,thirds=0,halves=0
  for(let i=first;i+2<ticks.length;i+=2){
    const a=peak(power,ticks[i],10),b=peak(power,ticks[i+1],10)
    pairs.push([a,b])
    if(a>b*1.25)down++
    if(b>a*1.25)up++
    for(let k=i;k<i+2;k++){
      const hit=f=>peak(env,Math.round(ticks[k]+f*(ticks[k+1]-ticks[k])),9)
      thirds+=Math.min(2,hit(1/3))+Math.min(2,hit(2/3))
      halves+=Math.min(2,hit(.5))*2
    }
    count++
  }
  if(count<6||thirds<=count||thirds<=halves*1.4)return null

  // A pickup of three eighth notes reverses which pulse carries the
  // bass. Require sustained alternating accents on both sides. A fill
  // or a lone syncopated kick must not reset the bar count.
  const sides=pairs.map(([a,b])=>a>1.6*b?0:b>1.6*a?1:-1)
  const restarts=[]
  let offset=-1,side=-1,lastStrong=-1
  for(let i=0;i<count;i++){
    const next=sides[i]
    if(next<0)continue
    if(next===side){lastStrong=i;continue}
    if(i+4>count||!sides.slice(i,i+4).every(v=>v===next))continue
    if(side<0)offset=next
    else{
      // When both pulses are equally strong in a transition, locate
      // the first sustained entrance on the previously weak side.
      let at=i
      const floor=median(pairs.slice(i,i+4).map(pair=>pair[next]))*.65
      while(at>lastStrong+1&&pairs[at-1][next]>=floor)at--
      restarts.push(first+2*at+next)
    }
    side=next
    lastStrong=i
  }
  if(restarts.length&&down+up>=count*.6&&thirds>2*halves){
    const support=(down+up)/count
    const confidence=Math.round(95*Math.sqrt(support)*(1-halves/thirds))
    return {offset,restarts,confidence}
  }
  return Math.max(down,up)>=count*.75?{offset:Number(up>down),restarts:[]}:null
}

function positions(ticks,env,step,origin,first,free,lock){
  const drift=ticks.map((t,i)=>(t+.5-i*step)/H).sort((a,b)=>a-b)
  const dt=step/H,offset=median(drift),n=ticks.length
  if(lock&&!free&&drift[Math.floor(.95*n)]-drift[Math.floor(.05*n)]<.055){
    // Avoid introducing jitter on perfectly stable recordings.
    const delta=origin-(offset+first*dt)
    const correction=Math.abs(delta)<.05?delta:0
    return ticks.map((t,i)=>offset+i*dt+correction)
  }
  return ticks.map((t,i)=>{
    if(free&&i>=3&&i<n-3){
      // Seven-point quadratic smoothing follows the local acceleration.
      const k=(-2*(ticks[i-3]+ticks[i+3])+3*(ticks[i-2]+ticks[i+2])+6*(ticks[i-1]+ticks[i+1])+7*t)/21
      return (k+.5)/H
    }
    let index=t,weight=env[t]
    for(let j=Math.max(0,t-16);j<=t+16&&j<env.length;j++){
      const v=env[j]*Math.exp(-.5*((j-t)/12)**2)
      if(v>weight){weight=v;index=j}
    }
    return (index+.5)/H
  })
}

function bassDelays(times,bass){
  const ref=bass.slice().sort()[Math.floor(.97*bass.length)]
  if(ref<1e-6)return times.map(()=>-1)
  return times.map(t=>{
    // Round half milliseconds to even, as in the offline reference.
    const ms=1000*t,lo=Math.floor(ms)
    const j=ms-lo===.5?lo+lo%2:Math.round(ms)
    if(j<5||j+45>=bass.length)return -1
    let rise=0,lag=0
    for(let k=0;k<=40;k++){
      const delta=bass[j+k+5]-bass[j+k-5]
      if(delta>rise){rise=delta;lag=k}
    }
    return rise>=.27*ref&&peak(bass,j+39,39)>=.68*ref?lag:-1
  })
}

// Retain the actual duration of a three-eighth pickup. Snap the initial
// downbeats to nearby transients, then follow bass attacks after a reset.
function alignCompound(times,first,restarts,env,bass){
  const delays=bassDelays(times,bass)
  let start=first
  for(let i=first;i<times.length;i++){
    if(restarts.includes(i))start=i
    if((i-start)%2)continue
    if(start!==first&&delays[i]>=0){
      times[i]+=delays[i]/1000
      continue
    }
    const at=Math.round(times[i]*H)
    let top=0
    for(let j=Math.max(0,at-7);j<=at+7&&j<env.length;j++){
      const v=env[j]*Math.exp(-.5*((j-at)/6)**2)
      if(v>top){top=v;times[i]=(j+.5)/H}
    }
  }
}

// A break followed by sustained kick attacks on every beat can move
// the perceived pulse behind the broadband transient. Follow the
// strongest local bass rise only during that section. Compute all lags
// from the original grid so corrections never accumulate.
function alignBass(times,first,meter,bass){
  const span=Math.max(8,2*meter)
  if(times.length<first+2*meter+span)return
  const delays=bassDelays(times,bass)
  const density=(a,b)=>delays.slice(a,b).filter(v=>v>=0).length/(b-a)
  let active=false
  for(let i=first;i<times.length;i+=meter){
    if(!active&&i>=first+2*meter&&i+span<=times.length&&delays[i]>=0&&
       density(i-2*meter,i)<=1/3&&density(i,i+span)>=.85)active=true
    if(!active)continue
    const end=Math.min(i+meter,times.length)
    for(let j=i;j<end;j++){
      if(delays[j]>0)times[j]+=delays[j]/1000
    }
    // Include a final isolated downbeat before the decay.
    if(density(i,end)<.6)active=false
  }
}

// Three slow pulses and six quarter notes can describe the same bar.
// Require a repeating six-slot pattern AND a clear instrumental contrast:
// a recurring bright accent separated from two recurring bass accents.
// A waltz with one strong bass note per bar must stay in three.
function sixFour(features,env,ticks,pick,base,step){
  if(pick.meter!==3||ticks.length<24||step<.6*H)return null
  const {bands,power}=features
  const slots=ticks.flatMap((t,i)=>[t,Math.round((t+(ticks[i+1]??(t+step)))/2)])
  const six=measure(profile(features,slots,env))
  if(six.meter!==6||six.score<.15)return null
  const supported=base?.meter===6&&base.confidence>=40

  // Each bar has one vote so a loud chorus cannot set the phase alone.
  const votes=array(6),low=ticks.map(t=>peak(power,t,11))
  const floor=.45*low.slice().sort((a,b)=>a-b)[Math.floor(.875*low.length)]
  if(!floor)return null
  const bass=low.map(v=>v>=floor)
  const count=Math.floor(slots.length/6)
  for(let i=0;i<count;i++){
    const hits=slots.slice(6*i,6*i+6).map(t=>Math.sqrt(peak(bands[1],t,7)*peak(bands[2],t,7)))
    const k=best(hits)
    if(hits[k]>1.35*mean(hits))votes[k]++
  }
  const k=best(votes)
  if(k%2||votes[k]<count*.55)return null
  const phase=k/2
  let matches=0
  for(let i=0;i<count;i++){
    const group=bass.slice(3*i,3*i+3)
    if(!group[phase]&&sum(group)===2)matches++
  }
  if(matches<count*.45)return null

  // If the waveform estimate also halved the rate, require either a
  // clear improvement at double time or very consistent accent votes.
  const support=Math.sqrt(votes[k]*matches)/count
  if(!supported&&six.score<pick.score+.08&&support<.75)return null

  // If the opening has no steady bass, start with the first bar containing
  // a sustained entrance, including its pickup before the first kick.
  let first=phase
  for(let i=0;i+9<=ticks.length;i++){
    if(!bass[i]||sum(bass.slice(i,i+9))<5)continue
    if(i>=6&&sum(bass.slice(0,i))<=i/6){
      first=i-(i-phase)%3
      if(peak(env,ticks[first],9)<.35)first+=3
    }
    break
  }
  return {first,confidence:Math.min(six.confidence,Math.round(95*support))}
}

// Avoid pulling the pulse towards unrelated transients in a break.
// Interpolate only weak beats bracketed by reliable nearby attacks.
function bridgeBreaks(times,ticks,env){
  let last=-1
  for(let i=0;i<times.length;i++){
    if(peak(env,ticks[i],9)<1)continue
    if(last>=0&&i-last<=9){
      for(let j=last+1;j<i;j++){
        const expected=times[last]+(times[i]-times[last])*(j-last)/(i-last)
        if(Math.abs(times[j]-expected)>.025)times[j]=expected
      }
    }
    last=i
  }
}

// A slow peak can mark a whole bar. Check the two inner beats against
// neighbouring offbeats, then compare the accent profile at triple tempo.
// Keep the existing compound and six-four decisions ahead of this test.
function fastTriple(features,env,ticks,step,pick){
  if(step<.9*H||ticks.length<12)return null
  const {bands}=features,slots=[]
  let support=0,active=0
  for(let i=0;i+1<ticks.length;i++){
    const t=ticks[i],gap=ticks[i+1]-t
    const hits=[]
    for(let k=0;k<6;k++){
      const at=Math.round(t+gap*k/6)
      if(k%2===0)slots.push(at)
      hits.push(peak(bands[1],at,7)+peak(bands[2],at,7))
    }
    if(!hits[0])continue
    active++
    const between=(hits[1]+hits[3]+hits[5])/3
    if(Math.min(hits[2],hits[4])>.2*hits[0]&&(hits[2]+hits[4])/2>between)support++
  }
  if(active<10||support<.55*active)return null
  const faster=measure(profile(features,slots,env))
  if(![3,6,12].includes(faster.meter)||faster.first%3!==0||
     faster.score<.15||faster.score<pick.score+(support<.7*active ? .04 : -.04))return null
  return {confidence:Math.round(Math.min(95*support/active,95*Math.sqrt(faster.score)))}
}

// Check for two equally strong bars within the proposed four-beat bar.
// Require both bass accents and real subdivisions, not just a backbeat.
function doubleTime(features,rhythm,ticks,step,pick){
  const bpm=120*H/step
  if(pick.meter!==4||ticks.length<32||bpm>240)return null
  const {bands,power}=features
  const lows=ticks.map(t=>peak(power,t,11))
  const floor=.65*lows.slice().sort((a,b)=>a-b)[Math.floor(.9*lows.length)]
  if(!floor)return null
  const strong=lows.map(v=>v>=floor)
  const density=array(4)
  strong.forEach((v,i)=>{if(v)density[i%4]+=1/Math.ceil((ticks.length-i%4)/4)})
  const phase=best(density)%2
  if(Math.min(density[phase],density[phase+2])<.7||
     Math.max(density[1-phase],density[3-phase])>.3)return null

  let support=0
  for(let i=0;i+1<ticks.length;i++){
    const hit=k=>{
      const t=Math.round(ticks[i]+k*(ticks[i+1]-ticks[i])/4)
      return peak(bands[1],t,7)+peak(bands[2],t,7)
    }
    const mid=hit(2)
    if(mid>.2*hit(0)&&mid>(hit(1)+hit(3))/2)support++
  }
  if(support<.55*(ticks.length-1))return null
  const faster=estimateMeter(rhythm,bpm,(ticks[phase]+.5)/H)
  if(faster?.meter!==4||faster.confidence<45)return null

  // Find the established run, then follow sparser aligned accents back
  // through the opening. Don't extend the grid to an isolated early hit.
  const bars=[]
  for(let i=phase;i<ticks.length;i+=2)bars.push(strong[i])
  let start=bars.findIndex((v,i)=>v&&sum(bars.slice(i,i+6))>=5)
  if(start<0)return null
  for(let j=start-1;j>=0&&start-j<=4;j--)if(bars[j])start=j
  // A clip may start inside a sparse phrase. Keep a short lead-in only
  // if its bass is already present and its pulse continues into the run.
  if(start>0&&start<4){
    const end=phase+2*start
    const continuing=lows.slice(0,end).every(v=>v>floor*.15)
    const regular=ticks.slice(0,end).every((t,i)=>Math.abs(t+(end-i)*step-ticks[end])<.05*H)
    if(continuing&&regular)start=0
  }
  const first=phase+2*start
  if(ticks.length-first<16)return null
  return {first,confidence:Math.min(faster.confidence,Math.round(95*support/(ticks.length-1)))}
}

// Fit the repeated treble attacks after the intro. Lock only if the
// observed attacks stay on the same clock, otherwise keep local timing.
function fitBarTimes(ticks,rhythm,local,beats){
  const {highs,hz}=rhythm
  const hits=ticks.map(t=>{
    const at=Math.min(highs.length-1,Math.round(t*hz/H))
    let top=at
    for(let i=Math.max(0,at-3);i<=at+3&&i<highs.length;i++)
      if(highs[i]>highs[top])top=i
    return top/hz
  })
  const n=hits.length,span=Math.floor(n/2)
  const period=median(hits.slice(span).map((t,i)=>(t-hits[i])/span))
  if(!(period>0))return local
  const bpm=60*beats/period
  const dt=Math.abs(bpm-Math.round(bpm))<.1?60*beats/Math.round(bpm):period
  const offsets=hits.map((t,i)=>t-i*dt),origin=median(offsets)
  if(origin<0||offsets.filter(v=>Math.abs(v-origin)<.025).length<n*.75)return local
  return hits.map((_,i)=>origin+i*dt)
}

export function adaptiveGrid(features,rhythm){
  const {bands,power}=features
  const env=array(power.length)
  bands.forEach((band,i)=>{
    const x=normalize(smooth(band,2.4)),w=[.28,.37,.35][i]
    for(let j=0;j<x.length;j++)env[j]+=w*x[j]
  })
  for(let j=0;j<env.length;j++)env[j]=clamp(env[j]-.85,0,4)
  const base=estimateMeter(rhythm,rhythm.bpm,rhythm.phase),m=base?.meter||4
  const step=pulse(env,rhythm,m)
  if(!step)return null
  const periods=localPeriods(env,step),ticks=track(env,periods)
  if(ticks.length<16)return null
  const pick=measure(profile(features,ticks,env))
  const six=sixFour(features,env,ticks,pick,base,step)
  let entry=six?(six.first>=3?six.first:0):intro(env,power,ticks)
  let {meter,first,confidence}=pick
  if(six){
    first=six.first
    confidence=six.confidence
  }else if(entry)first=entry
  const pattern=step>=.7*H&&meter%2===0?compound(env,power,ticks,first):null
  // Judge the subdivisions on the established groove, not the intro.
  const triple=!pattern&&!six?fastTriple(features,env,ticks.slice(entry),step,pick):null
  const doubled=!pattern&&!six&&!triple?doubleTime(features,rhythm,ticks,step,pick):null
  if(!doubled&&!triple&&!six&&pick.score<=.01&&!entry)return null
  const ternary=!!pattern
  let restarts=pattern?.restarts||[]
  if(doubled){
    first=doubled.first
    entry=first>=2?first:0
    confidence=doubled.confidence
  }else if(triple){
    // A partial bar before a sustained entrance is a pickup, not a
    // complete measure. Keep it free of markers.
    if(!entry){
      const low=ticks.slice(0,12).map(t=>peak(power,t,11))
      const strong=.5*median(low)
      const at=low.findIndex(v=>v>strong)
      if(at>0&&at<4&&low.slice(0,at).every(v=>v<strong*.25)&&
         low.slice(at,at+8).filter(v=>v>strong).length>=4)entry=at
    }
    first=entry
    meter=3
    confidence=triple.confidence
  }else if(ternary){
    first+=pattern.offset
    meter=6
    confidence=pattern.confidence??confidence
  }
  const origin=firstBeat(rhythm,m)
  // Hiding a free opening should not smooth away precise attacks in a
  // steady groove. Smooth only if the local tempo actually varies.
  const drifting=Math.max(...periods)>1.03*Math.min(...periods)
  let times=positions(ticks,env,step,origin,first,entry>0&&drifting,ternary||meter===m)
  if(six)bridgeBreaks(times,ticks,env)
  // At sample zero there is no preceding frame for spectral flux. Restore
  // a missing opening beat only if the independent waveform detector
  // agrees on its phase, the meter and the attack at the boundary.
  if(!doubled&&!triple&&!six&&!entry&&!ternary&&meter===m&&first===meter-1&&origin<=.025&&
      Math.abs(times[0]-step/H-origin)<.05&&rhythm.accents[0]>mean(rhythm.accents)*.5){
    const regular=times.every((t,i)=>Math.abs(t-times[0]-i*step/H)<1e-6)
    const shift=regular?origin+step/H-times[0]:0
    times=[origin,...times.map(t=>t+shift)]
    first=0
  }
  if(entry){
    times=times.slice(first)
    restarts=restarts.map(k=>k-first)
    first=0
  }
  if(six)meter=6
  if(triple)times=fitBarTimes(ticks.slice(entry),rhythm,times,3)
  if(doubled){
    const bars=ticks.slice(entry+first).filter((_,i)=>i%2===0)
    const local=times.slice(first).filter((_,i)=>i%2===0)
    const aligned=fitBarTimes(bars,rhythm,local,4)
    if(aligned!==local){
      const half=(aligned[1]-aligned[0])/2
      if(aligned[0]>=first*half)times=times.map((_,i)=>aligned[0]+(i-first)*half)
    }
  }
  if(ternary||six||triple||doubled){
    const divisions=six||doubled?2:3
    if(restarts.length)alignCompound(times,first,restarts,env,features.compoundBass())
    restarts=restarts.map(k=>3*k)
    const pulse=times
    times=[]
    for(let i=0;i<pulse.length;i++){
      const t=pulse[i],d=(pulse[i+1]??(t+step/H))-t
      for(let j=0;j<divisions;j++)times.push(t+j*d/divisions)
    }
    first*=divisions
  }
  // No extrapolated bar after the last audible attacks.
  // An isolated end-of-file transient can dominate the normalized
  // envelope after a long fade. Check its unnormalized level too.
  const floor=.04*peak(rhythm.flux,0,rhythm.flux.length)
  const bassFloor=triple ? .25*peak(power,0,power.length) : 0
  while(times.length>first+1){
    const t=Math.round(times.at(-1)*H)
    const endNoise=t>=env.length-16&&peak(rhythm.flux,Math.round(t*rhythm.hz/H),7)<floor
    const barAttack=triple&&(times.length-1)%3===0&&peak(power,t,10)>bassFloor
    if(t<env.length&&!endNoise&&(peak(env,t,12)>.32||barAttack))break
    times.pop()
  }
  if(times.length<first+2*meter)return null
  if(!ternary&&!triple&&!doubled)alignBass(times,first,meter,features.bass)
  if(times.some((t,i)=>!Number.isFinite(t)||t<0||(i>0&&t<=times[i-1])))return null
  restarts=restarts.filter(k=>k<times.length)
  const start=restarts.at(-1)??first
  const last=start+Math.floor((times.length-1-start)/meter)*meter
  const bpm=60*(last-first)/(times[last]-times[first])/(ternary?2:1)
  if(!Number.isFinite(bpm)||bpm<25||bpm>300)return null
  const grid={times,first,bpm:+bpm.toFixed(2),meter,confidence,free:entry>0,compound:ternary}
  if(six)grid.sixFour=true
  if(restarts.length)grid.restarts=restarts
  return grid
}

// Measure repetition at the selected pulse rate. The score is a consistency
// index, not a probability. A fixed tempo cannot resolve every subdivision.
export function estimateMeter({flux,bass,lows,highs,hz},bpm,origin){
  if(!flux||!bass||!(hz>0)||!(bpm>0)||!Number.isFinite(bpm))return null
  const step=60*hz/bpm,phase=((origin*hz%step)+step)%step
  const radius=Math.min(6,Math.floor(step*.21))
  const attacks=[],kicks=[],low=[],high=[],between=[]
  for(let t=phase;t+radius<flux.length;t+=step){
    const mid=Math.round(t)
    let hit=0,kick=0,lo=0,hi=0,off=0
    // Combine neighbouring frames so an attack spanning a 10 ms boundary
    // counts like a single hit. Compare bass and cymbal energy independently.
    for(let i=Math.max(0,mid-radius);i<=mid+radius;i++){
      hit=Math.max(hit,(flux[i-1]||0)+(flux[i]||0)+(flux[i+1]||0))
      kick=Math.max(kick,(bass[i-1]||0)+(bass[i]||0)+(bass[i+1]||0))
    }
    // A kick's low end usually follows its attack. Include the decay but
    // stop before the next subdivision.
    for(let i=Math.max(0,mid-3);i<=mid+Math.min(10,Math.floor(step*.3));i++){
      lo+=(lows?.[i]||0)**2
      hi+=(highs?.[i]||0)**2
    }
    for(let i=mid+radius+2;i<t+step-radius-1&&i<flux.length;i++)
      off+=bass[i]**2+flux[i]**2*.25
    attacks.push(hit);kicks.push(kick)
    low.push(Math.sqrt(lo));high.push(Math.sqrt(hi));between.push(Math.sqrt(off))
  }
  const n=attacks.length
  if(n<10)return null
  const profiles=[]
  function add(values,weight,minimum=0){
    const level=values.slice().sort((a,b)=>a-b)[Math.floor(n*.95)]
    if(!level||level<minimum)return
    // Smooth over the neighbouring beats. A loud chorus should not drown
    // out a quiet verse, nor should one isolated hit determine the meter.
    const row=values.map((v,i)=>{
      let sum=0,count=0
      for(let j=Math.max(0,i-11);j<=Math.min(n-1,i+11);j++){
        const w=12-Math.abs(i-j)
        sum+=w*values[j];count+=w
      }
      return Math.min(3,v/(level*.15+sum/count))
    })
    const mean=row.reduce((a,b)=>a+b)/n
    const variance=row.reduce((s,v)=>s+(v-mean)**2,0)/n
    if(variance>.0016)profiles.push({row,weight:weight*Math.min(1,variance/.025)})
    return level
  }
  const level=add(attacks,1)
  add(kicks,1.15)
  add(low,1)
  add(high,.8)
  add(between,.7,(level||0)*.10)
  if(!profiles.length)return null
  // Leave one bar out at a time. Also predict within sections so a change
  // of instrumentation or accent pattern does not cancel the whole song.
  function fit(row,m,parts){
    let error=0,spread=0
    for(let part=0;part<parts;part++){
      const a=Math.floor(n*part/parts),b=Math.floor(n*(part+1)/parts)
      const sums=Array(m).fill(0),counts=Array(m).fill(0)
      let mean=0
      for(let i=a;i<b;i++){
        sums[i%m]+=row[i];counts[i%m]++;mean+=row[i]
      }
      mean/=b-a
      for(let i=a;i<b;i++){
        const k=i%m,prediction=(sums[k]-row[i])/(counts[k]-1)
        error+=(row[i]-prediction)**2
        spread+=(row[i]-mean)**2
      }
    }
    return spread?1-error/spread:0
  }
  const parts=Math.max(1,Math.round(n/48))
  const ranked=meters.filter(m=>n>=3*m).map(m=>({m,score:0}))
  let total=0
  for(const {row,weight} of profiles){
    const fits=ranked.map(({m})=>{
      const all=fit(row,m,1)
      return parts>1?Math.max(all,.25*all+.75*fit(row,m,parts)):all
    })
    const strength=weight*(.035+clamp(Math.max(...fits),0,1))
    total+=strength
    ranked.forEach((v,i)=>{v.score+=strength*fits[i]})
  }
  if(total<.07)return null
  for(const v of ranked)v.score/=total
  for(const v of ranked){
    const divisor=ranked.filter(x=>x.m<v.m&&v.m%x.m===0)
      .reduce((a,b)=>a.score>b.score?a:b,{m:1,score:0})
    const simpler=Math.max(0,divisor.score)
    // Compare the improvement with the unexplained variance. A quiet but
    // consistent difference between beats 1 and 4 can reveal a six-beat bar.
    const gain=v.score-simpler
    // A longer phrase (or a tripled pattern) needs stronger evidence.
    const long=v.m>=8||v.m>2*divisor.m
    const required=long ? .15 : .045
    const needed=Math.max(long ? .015 : .002,(1-simpler)*clamp(required*84/n,required*.8,.5))
    v.rank=v.score-.0006*v.m
    if(simpler>.04&&gain<needed)v.rank-=needed
    v.distinct=gain>needed*.35
  }
  ranked.sort((a,b)=>b.rank-a.rank)
  const best=ranked[0]
  // A chance match is more likely on short clips.
  if(!best||best.score<clamp(6/n,.095,.60))return null
  const runner=ranked.slice(1).find(x=>x.m%best.m!==0||x.distinct)
  const margin=clamp((best.score-Math.max(0,runner?.score||0))/Math.max(.025,.25*(1-best.score)),0,1)
  const support=Math.min(1,n/(best.m*8),total/.6)
  const confidence=Math.round(95*Math.sqrt(best.score)*(.4+.6*margin)*Math.sqrt(support))
  return {meter:best.m,confidence}
}

// Four and six pulses may describe the same bar duration. Compare only
// the beats that differ, keeping the shared strong beats in place. Never
// change a user-entered tempo or meter.
export function resolvePulse(rhythm){
  const {bpm,flux,bass,hz}=rhythm
  const base=estimateMeter(rhythm,bpm,rhythm.phase)
  if(base?.meter!==4&&base?.meter!==6)return rhythm
  const other=base.meter===4 ? 6 : 4
  const tempo=Math.round(bpm*other/base.meter*100)/100
  if(tempo<63||tempo>188)return rhythm
  const anchor=firstBeat(rhythm,base.meter)
  const half=base.meter*30*hz/bpm
  function attack(t){
    let peak=0
    const mid=Math.round(t)
    for(let i=Math.max(0,mid-4);i<=Math.min(flux.length-1,mid+4);i++)
      peak=Math.max(peak,flux[i]+bass[i])
    return peak
  }
  let votes=0,count=0
  for(let t=(anchor*hz)%half;t+half<flux.length;t+=half){
    const binary=attack(t+half/2)
    const ternary=Math.sqrt(attack(t+half/3)*attack(t+2*half/3))
    if(binary+ternary<=0)continue
    votes+=(ternary-binary)/(binary+ternary)
    count++
  }
  if(count<12||votes*(other===6?1:-1)<count*.14)return rhythm
  const phase=anchor%(60/tempo)
  const alternative=estimateMeter(rhythm,tempo,phase)
  if(alternative?.meter!==other||alternative.confidence<45)return rhythm
  const accents=[]
  for(let t=phase*hz;t<flux.length;t+=60*hz/tempo)accents.push(attack(t))
  return {...rhythm,bpm:tempo,phase,accents}
}

export function firstBeat(rhythm,meter){
  const scores=Array(meter).fill(0)
  rhythm.accents.forEach((v,i)=>{scores[i%meter]+=v})
  const step=60/rhythm.bpm,bar=step*meter
  let first=rhythm.phase+scores.indexOf(Math.max(...scores))*step
  if(first<-.025)first+=bar
  return Math.max(0,+first.toFixed(3))
}

