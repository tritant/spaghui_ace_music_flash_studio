// Variation · shared, non-audible views of the selected stereo stream and render traces.
const mint='#73ddc1',orange='#ffb351',blue='#73baff',purple='#ceabff',red='#ff8d8a'
const palette=[blue,orange,purple]
const clamp=(v,l=0,h=1)=>Math.min(h,Math.max(l,v))
const fmt=n=>n==null?'—':Number(n).toFixed(1).replace('.',',')
const hz=f=>f>=1000?String(+(f/1000).toFixed(1)).replace('.',',')+'k':Math.round(f)
const frequency=f=>f>=1000?fmt(f/1000)+' kHz':Math.round(f)+' Hz'
const xfreq=f=>Math.log10(f/20)/3
const freq=x=>20*1000**clamp(x)
const el=(tag,cls,text='')=>{
  const node=document.createElement(tag)
  node.className=cls
  node.textContent=text
  return node
}

// The three compressor band symbols also match their colours on the graph.
const icons={
  listen:'M3 15v-3a9 9 0 0 1 18 0v3M3 14a2 2 0 0 1 2-2h2v9H5a2 2 0 0 1-2-2zM21 14a2 2 0 0 0-2-2h-2v9h2a2 2 0 0 0 2-2z',
  denoise:'M2 10v4m4-8v12m4-15v18m4-15v12m4-9v6m4-4v2M3 21 21 3',
  eq:'M4 3v9m0 5v4M12 3v4m0 5v9M20 3v11m0 5v2M2 12h4v5H2zM10 7h4v5h-4zM18 14h4v5h-4z',
  dynamic:'M2 17h3c4 0 3-10 7-10s3 10 7 10h3M12 13v8m-3-3 3 3 3-3',
  resonance:'M2 17h4l3-12 3 12h2l2-7 2 7h4M3 21h18M14 4h7',
  multiband:'M3 21v-8h4v8zM10 21V9h4v12zM17 21V6h4v15zM3 9h4m3-4h4m3-3h4',
  glue:'M3 5h4c4 0 3 6 7 6h7M3 19h4c4 0 3-6 7-6h7M17 7l4 4m-4 6 4-4M3 12h4',
  exciter:'M14 2 4 14h7l-1 8 10-13h-7z',
  imager:'M10 7a6 6 0 1 0 0 10M14 7a6 6 0 1 1 0 10M12 3v18',
  target:'M3 12h18M12 2v7m-3-3 3 3 3-3M12 22v-7m-3 3 3-3 3 3',
  limiter:'M3 4h18M2 14h3l3-6h3l3 11 3-9h2l2 4h1',
  'band-low':'M2 6h5c6 0 4 12 10 12h5',
  'band-mid':'M2 18h3c4 0 3-12 7-12s3 12 7 12h3',
  'band-high':'M2 18h5c6 0 4-12 10-12h5'
}
function symbol(path){
  const ns='http://www.w3.org/2000/svg'
  const svg=document.createElementNS(ns,'svg')
  const line=document.createElementNS(ns,'path')
  svg.setAttribute('viewBox','0 0 24 24')
  svg.setAttribute('aria-hidden','true')
  line.setAttribute('d',path)
  svg.append(line)
  return svg
}

export function setExpanded(button,open){
  button.parentElement.nextElementSibling.hidden=!open
  button.setAttribute('aria-expanded',String(open))
}

// The title and activation switch always have separate keyboard and pointer targets.
export function section(card,key,title,box,open=false){
  const head=el('div','fxHead'),body=el('div','fxBody')
  const toggle=el('button','fxOpen')
  toggle.type='button'
  body.id='masterPart-'+key
  toggle.setAttribute('aria-controls',body.id)
  const summary=el('span','fxSummary')
  card.dataset.part=key
  const label=el('span','fxTitle',title)
  label.prepend(symbol(icons[key]))
  const caret=symbol('m6 9 6 6 6-6')
  caret.classList.add('fxCaret')
  toggle.append(label,summary,caret)
  if(box){
    box.setAttribute('aria-label','Activer '+title)
    head.append(box)
  }
  head.append(toggle)
  body.append(...card.childNodes)
  card.classList.add('fxModule')
  card.append(head,body)
  const fold=value=>setExpanded(toggle,value)
  toggle.onclick=()=>{
    fold(body.hidden)
    toggle.dispatchEvent(new Event('masterfold',{bubbles:true}))
  }
  function sync(){
    card.classList.toggle('fxOn',!!box?.checked)
    if(box)summary.textContent=box.checked?'Actif':'Inactif'
  }
  box?.addEventListener('input',()=>{
    sync()
    if(box.checked&&body.hidden){
      fold(true)
      toggle.dispatchEvent(new Event('masterfold',{bubbles:true}))
    }
  })
  fold(open)
  sync()
  return {body,fold,summary,sync}
}

export function setSlider(node,value){
  if(!node||node.matches(':disabled'))return
  const min=+node.min,step=+node.step
  const n=clamp(min+Math.round((value-min)/step)*step,min,+node.max)
  if(Math.abs(+node.value-n)<1e-6)return
  node.value=Number(n.toFixed(5))
  node.dispatchEvent(new Event('input',{bubbles:true}))
}

const hints={
  denoise:'Glisse le point pour régler la réduction du bruit. La courbe indique la limite selon la fréquence.',
  dynamic:'Glisse le point pour régler la fréquence et la réduction maximale. La seconde courbe suit la réduction mesurée.',
  resonance:'Glisse les bornes de la zone à traiter et le point central pour régler la réduction maximale.',
  multiband:'Déplace les deux coupures et les trois seuils. Les indicateurs donnent la réduction avant gain et mix.',
  glue:'Déplace le point orange pour le seuil, le violet pour le ratio et le bleu pour le gain. La courbe verte inclut le mix. La réduction est mesurée avant gain et mix.',
  exciter:'Glisse le point de la courbe pour régler l’intensité et le repère du spectre pour choisir la coupure.',
  imager:'Déplace le point de largeur. Le nuage et la corrélation suivent le signal écouté.',
  target:'Active la normalisation pour appliquer la cible à la source. Le même gain est conservé à l’export.',
  limiter:'Glisse le point pour régler le plafond. La réduction et les crêtes suivent la lecture du master.'
}

function unpack(source){
  const traces={}
  for(const [key,trace] of Object.entries(source)){
    const bytes=Uint8Array.from(atob(trace.bytes),c=>c.charCodeAt(0))
    traces[key]=(time,i=0)=>{
      const row=clamp(Math.floor(time*trace.rate),0,bytes.length/trace.width-1)
      return bytes[row*trace.width+i]/trace.scale
    }
  }
  return traces
}

export function displays(){
  const views=new Map()
  let levels=null,side=1,time=0,traces={},spectrum=null,stereo=null,origin=0,momentary=null,frame=0
  let windows=[],meterStart=0,exported=false
  function selectWindow(){
    const sample=Math.round(time*48000)
    const current=windows.findLast(v=>v.start<=sample)??windows[0]
    traces=current?.traces??{}
    origin=(current?.left??0)/48000
  }
  const observer=new ResizeObserver(entries=>{
    for(const entry of entries)views.get(entry.target)?.draw()
  })
  function repaint(){
    if(frame)return
    frame=requestAnimationFrame(()=>{
      frame=0
      for(const chart of views.values())if(chart.visible())chart.draw()
    })
  }
  function add(host,key,read,set,params){
    const wrapper=el('div','fxPlot')
    const cv=el('canvas','fxCanvas')
    const output=el('div','fxReadout')
    const hint=el('small','fxGuide',hints[key])
    cv.setAttribute('aria-label',hints[key])
    cv.dataset.graph=key
    wrapper.append(output,cv,hint)
    host.prepend(wrapper)
    const ctx=cv.getContext('2d')
    let handles=[],drag=null
    const visible=()=>cv.clientWidth>0&&cv.clientHeight>0
    function draw(){
      if(!visible())return
      const w=cv.clientWidth,h=cv.clientHeight,scale=Math.min(2,window.devicePixelRatio||1)
      if(cv.width!==Math.round(w*scale)||cv.height!==Math.round(h*scale)){
        cv.width=Math.round(w*scale);cv.height=Math.round(h*scale)
      }
      ctx.setTransform(scale,0,0,scale,0,0)
      ctx.clearRect(0,0,w,h)
      const W=w-68,H=h-43
      if(W<40||H<30)return
      ctx.save()
      ctx.translate(34,18)
      ctx.font='11px system-ui'
      ctx.textBaseline='middle'
      const labels=[],p=read()
      const trace=(k,i)=>traces[k]?.(time-origin,i)
      const reduction=k=>trace(k)??0
      const noTrace=exported&&!traces[key]
      const listen=side?'Master':'Source'
      const tag=(text,color=mint)=>labels.push([text,color])
      handles=[]
      function text(t,x,y,color='#a5bad2',align='center'){
        ctx.textAlign=align;ctx.fillStyle=color;ctx.fillText(t,x,y)
      }
      function line(x,y,r,b,color='#293c52',width=1){
        ctx.strokeStyle=color;ctx.lineWidth=width;ctx.beginPath()
        ctx.moveTo(x,y);ctx.lineTo(r,b);ctx.stroke()
      }
      function area(x,y,r,b,color){
        ctx.fillStyle=color;ctx.fillRect(x,y,r-x,b-y)
      }
      function curve(fn,color,left=0,right=W,fill=false,width=2){
        ctx.save();ctx.beginPath();ctx.rect(left,0,right-left,H);ctx.clip()
        ctx.beginPath()
        for(let x=0;x<=Math.ceil(right-left);x++){
          const y=fn(clamp(x/(right-left)))
          if(x===0)ctx.moveTo(left,y);else ctx.lineTo(left+x,y)
        }
        ctx.lineWidth=width;ctx.strokeStyle=color;ctx.stroke()
        if(fill){
          const gradient=ctx.createLinearGradient(0,0,0,H)
          gradient.addColorStop(0,color+'9c');gradient.addColorStop(1,color+'0c')
          ctx.lineTo(right,H);ctx.lineTo(left,H);ctx.closePath()
          ctx.fillStyle=gradient;ctx.fill()
        }
        ctx.restore()
      }
      function axes(ticks,map){
        for(const v of ticks){
          const y=map(v)
          line(0,y,W,y,v===0?'#55718c':'#283a50')
          text(String(v),-7,y,'#a5bad2','right')
        }
      }
      function handle(x,y,move,color=orange,axis=''){
        handles.push({x,y,move,color,axis})
      }
      function spectrumGrid(left=0,labelsLeft=true){
        const span=W-left
        for(const f of span<230?[20,1000,20000]:span<370?[20,100,1000,20000]:[20,50,100,200,500,1000,2000,5000,10000,20000]){
          const x=left+xfreq(f)*span
          line(x,0,x,H)
          text(hz(f),x,H+14)
        }
        for(const db of [0,-24,-48,-72,-96]){
          const y=-db*H/96
          if(labelsLeft)line(left,y,W,y)
          text(String(db),W+5,y,mint,'left')
        }
        if(spectrum){
          let last=3
          curve(t=>{
            const end=Math.round(freq(t)*8192/48000)
            let db=-96
            for(let i=last;i<=end;i++)db=Math.max(db,spectrum[i])
            last=end
            return H*clamp(-db/96)
          },mint,left,W,true,1.3)
        }
        tag('Spectre '+listen+' · dBFS')
      }
      function difference(left=0){
        if(!traces[key])return
        curve(t=>H*clamp(trace(key,Math.min(95,Math.floor(t*96)))/96),orange,left,W,false,1.6)
        tag((key==='exciter'?'Ajout':'Retrait')+' · Master',orange)
      }
      function meter(x,y,width,value,color){
        area(x,y,x+width,y+5,'#30445b')
        area(x,y,x+width*clamp(value/18),y+5,color)
      }
      const fx=f=>xfreq(f)*W
      if(['dynamic','denoise','resonance'].includes(key)){
        const y=db=>H*(.12-db/14)
        axes([0,-3,-6,-9,-12],y)
        spectrumGrid(0,false)
        const depth=p.depth
        if(key==='dynamic'){
          const wc=2*Math.PI*p.freq/48000,alpha=Math.sin(wc)/(2*p.q)
          const shape=(t,db)=>{
            const w=2*Math.PI*freq(t)/48000
            const num=(alpha*Math.sin(w))**2
            const b=num/(num+(Math.cos(w)-Math.cos(wc))**2)
            return y(20*Math.log10(1+b*(10**(-db/20)-1)))
          }
          curve(t=>shape(t,depth),orange)
          if(traces.dynamic)curve(t=>shape(t,reduction(key)),purple)
          handle(fx(p.freq),y(-depth),(x,v)=>{set('freq',freq(x));set('depth',(v-.12)*14)})
          tag(frequency(p.freq)+' · Q '+fmt(p.q)+' · −'+fmt(depth)+' dB',orange)
          if(traces.dynamic)tag('Réduction · '+fmt(reduction(key))+' dB',purple)
        }else if(key==='resonance'){
          const a=fx(p.lowHz),b=fx(p.highHz),d=y(-depth)
          area(a,y(0),b,d,'#ffb3511c')
          for(const [x,k] of [[a,'lowHz'],[b,'highHz']]){
            line(x,0,x,H,orange,1.5)
            handle(x,H*.6,u=>set(k,freq(u)),orange,'x')
          }
          line(a,d,b,d,orange,2)
          handle((a+b)/2,d,(_,v)=>set('depth',(v-.12)*14),blue,'y')
          let max=0,which=0
          if(traces.resonance){
            for(let i=0;i<96;i++){
              const amount=trace(key,i)
              if(amount>max){max=amount;which=i}
              if(amount>0)area(i*W/96,y(0),(i+1)*W/96,y(-amount),'#ceabffc0')
            }
            tag('Master · '+fmt(max)+' dB'+(max?' vers '+frequency(freq((which+.5)/96)):''),purple)
          }
          tag(frequency(p.lowHz)+' – '+frequency(p.highHz)+' · −'+fmt(depth)+' dB',orange)
        }else{
          const freqs=[0,80,200,500,1000,2200,4000,7000,10000]
          const weights=[0,.015,.075,.19,.34,.52,.70,.90,1]
          curve(t=>{
            const f=freq(t),i=freqs.findIndex(v=>v>=f)
            if(i<0)return y(-depth)
            const a=(f-freqs[i-1])/(freqs[i]-freqs[i-1])
            return y(-depth*((1-a)*weights[i-1]+a*weights[i]))
          },blue)
          handle(fx(12500),y(-depth),(_,v)=>set('depth',(v-.12)*14),blue,'y')
          tag('Limite · −'+fmt(depth)+' dB',blue)
          difference()
        }
      }else if(key==='multiband'){
        const y=db=>-db/96*H
        axes([0,-24,-48,-72,-96],y)
        spectrumGrid(0,false)
        const edges=[0,fx(p.cross1),fx(p.cross2),W]
        ;['low','mid','high'].forEach((band,i)=>{
          const a=edges[i],b=edges[i+1],m=(a+b)/2,c=palette[i]
          const cfg=p[band]
          if(!cfg){text('OFF',m,H*.5);return}
          const db=cfg.threshold,t=y(db)
          area(a,t,b,H,c+'0d')
          line(a,t,b,t,c,1.8)
          handle(m,t,(_,v)=>set('threshold',-96*v,band),c,'y')
          if(b-a>55)text(db+' dB',m,Math.max(14,t-15),c)
          if(traces[band]){
            meter(a+6,H-12,b-a-12,reduction(band),c)
            if(b-a>45)text('−'+fmt(reduction(band)),m,H-24,c)
          }
          tag((traces[band]?'Master · ':'')+['Graves','Médiums','Aigus'][i]+' · '+(traces[band]?fmt(reduction(band))+' dB':cfg.ratio+'∶1'),c)
        })
        for(const [x,k] of [[edges[1],'cross1'],[edges[2],'cross2']]){
          line(x,0,x,H,orange,1.5)
          handle(x,H*.55,u=>set(k,freq(u)),orange,'x')
          if(W>350)text(frequency(p[k]),x,H*.67,orange)
        }
      }else if(key==='glue'){
        const compact=W<410
        const plot=Math.max(W*.4,W-(compact?106:178))
        const x=db=>plot*(db+60)/60,y=db=>H*(12-db)/72
        const tx=x(p.threshold)
        const outputDb=input=>{
          const over=input-p.threshold,k=p.knee
          const amount=k&&Math.abs(over)<k/2?(over+k/2)**2/(2*k):Math.max(0,over)
          const wet=10**((p.makeup-amount*(1-1/p.ratio))/20)
          return input+20*Math.log10(1+(wet-1)*p.dryWet/100)
        }
        const ticks=plot<250?[-60,0]:[-60,-48,-12,0]
        if(p.knee)area(x(Math.max(-60,p.threshold-p.knee/2)),0,
          x(Math.min(0,p.threshold+p.knee/2)),H,orange+'12')
        for(const v of [-60,-48,-36,-24,-12,0,12]){
          line(0,y(v),plot,y(v),v===0?'#55718c':'#283a50')
          text(String(v),-7,y(v),'#a5bad2','right')
        }
        for(const v of ticks){
          line(x(v),0,x(v),H)
          text(String(v),x(v),H+14)
        }
        line(0,H,plot,y(0),'#607892',1.3)
        curve(t=>y(outputDb(60*t-60)),mint,0,plot,false,2.4)
        line(tx,0,tx,H,orange,1.3)
        handle(tx,clamp(y(outputDb(p.threshold)),0,H),u=>set('threshold',60*u*W/plot-60),orange,'x')
        const rail=(i,title,value,t,move,color)=>{
          const cx=plot+(W-plot)*(i+.65)/3
          line(cx,19,cx,H-18,'#364c65',3)
          const pos=19+(H-37)*t
          line(cx,pos,cx,H-18,color,3)
          text(title,cx,6,color)
          text(value,cx,H-4,color)
          handle(cx,pos,(_,v)=>move(clamp((v*H-19)/(H-37))),color,'y')
        }
        rail(0,'Ratio',fmt(p.ratio),1-Math.log10(p.ratio),t=>set('ratio',10**(1-t)),purple)
        rail(1,'Gain',fmt(p.makeup),.5-p.makeup/24,t=>set('makeup',12-24*t),blue)
        const gr=noTrace?null:side?reduction('glue'):0,cx=plot+(W-plot)*2.65/3
        text(compact?'Réd.':'Réduc.',cx,6,orange)
        area(cx-5,19,cx+5,H-18,'#283a50')
        if(gr!=null)area(cx-5,19,cx+5,19+(H-37)*clamp(gr/12),gr>6?red:orange)
        text(fmt(gr),cx,H-4,orange)
        if(side&&traces.glueLevel){
          const db=trace('glueLevel')-60
          if(db> -60){
            const px=x(db),py=clamp(y(outputDb(db)),0,H)
            line(px,H,px,py,mint+'66')
            ctx.beginPath();ctx.arc(px,py,4,0,Math.PI*2);ctx.fillStyle=mint;ctx.fill()
          }
        }
        if(!compact)text('Sortie · dBFS',8,12,'#a5bad2','left')
        if(plot>=72)text(compact?'dBFS':'Entrée · dBFS',plot/2,H+14,'#a5bad2')
        tag('Seuil · '+fmt(p.threshold)+' dBFS',orange)
        tag('Ratio · '+fmt(p.ratio)+'∶1',purple)
        tag('Gain · '+fmt(p.makeup)+' dB',blue)
        if(gr!=null)tag('Réduction · '+fmt(gr)+' dB',mint)
      }else if(key==='exciter'){
        const left=Math.round(W*.4),right=left+22
        const sy=v=>H*(.5-v*.45)
        for(const v of [-1,-.5,0,.5,1]){
          line(0,sy(v),left,sy(v))
          text(String(v),-6,sy(v),mint,'right')
        }
        line(left/2,0,left/2,H)
        line(0,sy(-1),left,sy(1),'#577392')
        const shape=x=>(3+p.drive)*x*20*(Math.PI/180)/(Math.PI+p.drive*Math.abs(x))
        curve(t=>sy(shape(t*2-1)),orange,0,left)
        text('Saturation',left/2,H+14,orange)
        const pos=.15+.7*p.drive/60
        handle(pos*left,sy(shape(2*pos-1)),u=>set('drive',(u*W/left-.15)*60/.7),orange,'x')
        spectrumGrid(right)
        difference(right)
        const x=right+xfreq(p.freq)*(W-right)
        line(x,0,x,H,blue,1.5)
        handle(x,H*.36,u=>set('freq',freq((u*W-right)/(W-right))),blue,'x')
        tag('Intensité '+p.drive+' · '+frequency(p.freq),orange)
      }else if(key==='imager'){
        const cx=W*.5,cy=H*.4,r=Math.min(W*.46,H*.38)
        const widthMax=params.width[3],a=Math.atan(p.width/100)
        for(const f of [.5,1]){
          ctx.beginPath();ctx.arc(cx,cy,r*f,0,Math.PI*2);ctx.strokeStyle='#324a61';ctx.stroke()
        }
        line(cx-r,cy,cx+r,cy);line(cx,cy-r,cx,cy+r)
        for(const dir of [-1,1]){
          line(cx-dir*r*.7,cy+r*.7,cx+dir*r*.7,cy-r*.7,'#465b75')
          text(dir<0?'G':'D',cx+dir*r*.84,cy-r*.76)
          line(cx,cy,cx+dir*r*Math.sin(a),cy-r*Math.cos(a),orange,1.6)
        }
        let corr=null
        if(stereo){
          const [l,rch]=stereo
          let lr=0,ll=0,rr=0,max=.0001
          for(let i=0;i<l.length;i++){
            lr+=l[i]*rch[i];ll+=l[i]**2;rr+=rch[i]**2
            max=Math.max(max,Math.hypot(l[i],rch[i]))
          }
          if(ll*rr>1e-14)corr=clamp(lr/Math.sqrt(ll*rr),-1,1)
          const factor=r/Math.SQRT2/max
          ctx.fillStyle='#73ddc175'
          for(let i=0;i<l.length;i++){
            ctx.fillRect(cx+(rch[i]-l[i])*factor,cy-(l[i]+rch[i])*factor,1.6,1.6)
          }
        }
        tag('Corrélation '+listen+' · '+(corr==null?'—':corr.toFixed(2).replace('.',',')),corr<0?red:mint)
        const y=H*.87
        line(0,y,W/2,y,'#b86570',4);line(W/2,y,W,y,'#438d83',4)
        if(corr!=null)line((1+corr)*W/2,y-5,(1+corr)*W/2,y+5,'#fff',3)
        text('−1',-6,y,red,'right');text('+1',W+6,y,mint,'left')
        line(0,H,W,H,'#597392',2)
        handle(W*p.width/widthMax,H,u=>set('width',u*widthMax),orange,'x')
        const step=100*Math.max(1,Math.ceil(widthMax*60/(100*W)))
        for(let v=0;v<widthMax;v+=step){
          const x=W*v/widthMax
          if(!v||x<=W-60)text(v+' %',x,H+15)
        }
        text(widthMax+' %',W,H+15)
        tag('Largeur · '+p.width+' %',orange)
        tag('Ouverture · '+fmt(360*a/Math.PI)+'°',orange)
      }else if(key==='target'){
        const x=v=>W*clamp((v+36)/36)
        for(let v=-36;v<=0;v+=W<380?6:3){
          line(x(v),0,x(v),H)
          text(String(v),x(v),H+14)
        }
        levels?.forEach((level,i)=>{
          const y=H*(.28+i*.45),color=i?mint:blue
          text(i?'M':'S',-14,y,color)
          const reading=i&&momentary?momentary[clamp(Math.floor((time-meterStart)*10),0,momentary.length-1)]:null
          area(0,y-9,x(reading??level.lufs??-36),y+9,color+'99')
          if(reading!=null){
            tag('Master · 400 ms · '+fmt(reading)+' LUFS',color)
            return
          }
          if(i&&level.target)return
          tag((i?'Master':'Source')+' · '+fmt(level.lufs)+' LUFS',color)
        })
        line(x(p.target),0,x(p.target),H,orange,2)
        handle(x(p.target),H*.5,u=>set('target',u*36-36),orange,'x')
        tag(p.enabled?'Cible source · '+fmt(p.target)+' LUFS':'Normalisation désactivée',orange)
      }else if(key==='limiter'){
        const x=v=>W*(v+18)/24,y=v=>H*(6-v)/24
        axes([-18,-12,-6,0,6],y)
        for(let v=-18;v<=6;v+=6){
          line(x(v),0,x(v),H)
          text(String(v),x(v),H+14)
        }
        line(0,H,W,0,'#527087')
        const X=x(p.ceiling),Y=y(p.ceiling)
        line(0,H,X,Y,orange,2)
        line(X,Y,W,Y,orange,2)
        handle(X,Y,(u,v)=>set('ceiling',6-24*v),orange,'y')
        tag('Plafond · '+fmt(p.ceiling)+' dBTP',orange)
        if(levels?.[1].truePeak!=null)tag('Pic master · '+levels[1].truePeak.toFixed(2).replace('.',',')+' dBTP')
        if(levels&&levels[1].lufs!=null)tag((levels[1].target?'Cible source · ':'Master · ' )+fmt(levels[1].lufs)+' LUFS',blue)
        if(traces.limiter){
          const gr=reduction(key),peak=-trace('tp')
          tag('Pic · '+fmt(peak)+' dBTP',mint)
          meter(W*.55,H*.81,W*.40,gr,purple)
          text('−'+fmt(gr)+' dB',W*.75,H*.81-12,purple)
          line(W-7,y(clamp(peak,-18,6)),W,y(clamp(peak,-18,6)),mint,4)
          tag('Réduction · '+fmt(gr)+' dB',purple)
        }
      }
      if(noTrace&&['glue','dynamic','limiter'].includes(key))
        tag('WAV exporté · Mesure instantanée indisponible',blue)
      for(const pt of handles){
        ctx.beginPath();ctx.arc(pt.x,pt.y,drag===pt?7:5.5,0,Math.PI*2)
        ctx.fillStyle=pt.color;ctx.fill()
        ctx.strokeStyle='#091320';ctx.lineWidth=1.5;ctx.stroke()
      }
      ctx.restore()
      const id=JSON.stringify(labels)
      if(output.dataset.prev!==id){
        output.dataset.prev=id
        output.replaceChildren(...labels.map(([str,color])=>{
          const item=el('span','',str);item.style.color=color;return item
        }))
      }
    }
    function pos(e){
      const rect=cv.getBoundingClientRect()
      const x=(e.clientX-rect.left)*cv.clientWidth/rect.width-34
      const y=(e.clientY-rect.top)*cv.clientHeight/rect.height-18
      return {x,y,u:clamp(x/(cv.clientWidth-68)),v:clamp(y/(cv.clientHeight-43))}
    }
    function hit(e){
      const {x,y}=pos(e)
      let best=19,found=null
      for(const h of handles){
        const d=Math.hypot(h.x-x,h.y-y)
        if(d<best){best=d;found=h}
      }
      return found
    }
    cv.onpointerdown=e=>{
      if(e.button!==0||!e.isPrimary||cv.closest('fieldset:disabled'))return
      drag=hit(e)
      if(!drag)return
      e.preventDefault()
      cv.setPointerCapture(e.pointerId)
    }
    cv.onpointermove=e=>{
      if(drag&&cv.hasPointerCapture(e.pointerId)){
        const {u,v}=pos(e)
        drag.move(u,v)
        draw()
      }else{
        const handle=hit(e)
        cv.style.cursor=!handle?'default':handle.axis==='x'?'ew-resize':handle.axis==='y'?'ns-resize':'move'
      }
    }
    cv.onlostpointercapture=()=>{drag=null;draw()}
    views.set(cv,{visible,draw})
    observer.observe(cv)
  }
  return {
    add,
    levels(data,isExported=false){levels=data;exported=isExported;repaint()},
    block(meta){
      windows=meta.views.map(v=>({...v,traces:unpack(v.traces)}))
      momentary=meta.momentary;meterStart=meta.start/48000
      selectWindow();repaint()
    },
    tick(meters,current,t){
      side=current;time=t;selectWindow()
      if(!Array.from(views.values()).some(c=>c.visible()))return
      if(!spectrum)spectrum=new Float32Array(4096)
      const [l,r]=meters
      for(let i=0;i<spectrum.length;i++)spectrum[i]=Math.max(l.data[i],r.data[i])
      if(!stereo)stereo=[new Float32Array(2048),new Float32Array(2048)]
      meters.forEach((meter,i)=>meter.analyser.getFloatTimeDomainData(stereo[i]))
      repaint()
    },
    stop(){windows=[];traces={};momentary=null;spectrum=stereo=null;repaint()},
    dispose(){cancelAnimationFrame(frame);observer.disconnect();views.clear()}
  }
}
