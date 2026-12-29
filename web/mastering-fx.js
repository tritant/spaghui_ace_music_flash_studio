// Variation's optional mastering processors. The Python render service owns
// the parameter ranges, units, defaults and order.
import {section,setSlider} from './mastering-graphs.js'
const labels={low:'Graves',mid:'Médiums',high:'Aigus'}
const help={
  dynamic:'Atténue la bande choisie quand son niveau dépasse le seuil. Q règle la largeur.',
  resonance:'Réduit les pics persistants qui dépassent les fréquences voisines. Un seuil d’émergence plus élevé préserve davantage de détails.',
  multiband:'Règle les deux coupures, puis la compression de chaque bande. Le gain de sortie se règle par bande.',
  glue:'Une seule réduction pour tout le mix stéréo. Le passe-haut agit sur le détecteur uniquement (0 Hz pour le couper). Pour un effet discret, vise 1 à 2 dB de réduction sur les passages forts.',
  exciter:'Ajoute des harmoniques dans les aigus. Monte le mix progressivement.',
  imager:'0 % donne un signal mono. 100 % conserve la largeur initiale. Au-delà, surveille les crêtes et la corrélation.',
  limiter:'Le plafond a priorité sur la cible LUFS. La crête est contrôlée à 8× après traitement.'
}
const describe={
  dynamic:p=>p.freq+' Hz · −'+p.depth+' dB max.',
  resonance:p=>p.lowHz+' – '+p.highHz+' Hz',
  multiband:p=>p.cross1+' / '+p.cross2+' Hz · '+p.dryWet+' %',
  glue:p=>p.threshold+' dBFS · '+p.ratio+'∶1 · '+(p.autoRelease?'Auto':p.release+' ms')+' · '+p.dryWet+' %',
  exciter:p=>p.freq+' Hz · '+p.mix+' %',
  imager:p=>p.width+' %',
  limiter:p=>p.ceiling+' dBTP'
}
// The audio request omits bypassed effects. A Studio snapshot must keep
// their values so toggling a module or band back on is lossless.
function restoreValue(value,[,fallback,min,max,step]){
  if(!Number.isFinite(value)||value<min||value>max)return fallback
  return Number((min+Math.round((value-min)/step)*step).toFixed(6))
}
function defaults(spec,saved){
  return Object.fromEntries(Object.entries(spec).map(([k,v])=>[k,restoreValue(saved?.[k],v)]))
}
function initial(spec,saved){
  const data=defaults(spec.params,saved)
  for(const [k,params] of Object.entries(spec.bands||{}))data[k]=defaults(params,saved?.[k])
  return data
}
function element(parent,type,cls,text){
  const node=document.createElement(type)
  node.className=cls
  if(text!=null)node.textContent=text
  parent.append(node)
  return node
}
function button(parent,cls,title){
  const btn=element(parent,'button',cls,title)
  btn.type='button'
  return btn
}

export function masteringRack(host,schema,changed,graphs){
  const modules=new Map()
  const output={target:schema.target[1],enabled:false}
  const normalize=document.createElement('input')
  normalize.type='checkbox'
  let targetCard
  function syncTarget(){
    output.enabled=normalize.checked
    targetCard.sync()
    if(output.enabled)targetCard.summary.textContent=output.target+' LUFS · source'
  }
  function fields(parent,spec,data,update){
    const row=element(parent,'div','fxParams')
    let syncRelease
    for(const [k,[label,def,min,max,step,unit]] of Object.entries(spec)){
      const field=element(row,'div','fxParam')
      field.dataset.param=k
      if(k==='autoRelease'){
        const labelBox=element(field,'label','glueAuto')
        const input=element(labelBox,'input')
        input.type='checkbox'
        input.checked=!!data[k]
        element(labelBox,'span','',label)
        element(field,'small','','Retour rapide sur les pics, plus lent sur les sons tenus.')
        const toggle=()=>{
          data[k]=Number(input.checked)
          const manual=row.querySelector('[data-param="release"]')
          for(const node of manual.querySelectorAll('input'))node.disabled=input.checked
          manual.classList.toggle('glueManualOff',input.checked)
        }
        input.oninput=()=>{toggle();update()}
        syncRelease=toggle
        continue
      }
      const top=element(field,'div','fxLine')
      element(top,'span','fxName',label)
      const number=element(top,'input','fxValue')
      number.type='number'
      if(unit)element(top,'span','fxUnit',unit)
      const slider=element(field,'input','fxSlider')
      slider.type='range'
      for(const ctrl of [slider,number]){
        ctrl.min=min
        ctrl.max=max
        ctrl.step=step
        ctrl.value=data[k]
        ctrl.setAttribute('aria-label',label+' '+unit)
      }
      function set(value){
        data[k]=value
        slider.value=value
        if(number.valueAsNumber!==value)number.value=value
        update()
      }
      slider.oninput=()=>set(slider.valueAsNumber)
      slider.ondblclick=()=>set(def)
      slider.title='Double-clic pour réinitialiser'
      number.oninput=()=>{
        if(number.validity.valid&&Number.isFinite(number.valueAsNumber))set(number.valueAsNumber)
      }
      number.onchange=number.onblur=()=>{number.value=data[k]}
      number.onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();number.blur()}}
    }
    syncRelease?.()
  }
  const setField=(node,k,v,band)=>{
    const root=band?node.querySelector('[data-fx-band="'+band+'"]'):node
    setSlider(root.querySelector('[data-param="'+k+'"] .fxSlider'),v)
  }
  for(const [key,spec] of Object.entries(schema.modules)){
    if(key==='limiter'){
      const card=element(host,'div','')
      targetCard=section(card,'target','Normalisation',normalize)
      const {body}=targetCard
      const updateTarget=()=>{syncTarget();changed()}
      normalize.oninput=updateTarget
      const dest=element(body,'div','fxLoudness')
      fields(dest,{target:schema.target},output,updateTarget)
      element(dest,'small','','Gain fixe calculé sur la source et appliqué avant le maximiseur. Le niveau final peut varier avec les effets.')
      graphs.add(body,'target',()=>output,(k,v)=>setField(dest,k,v))
    }
    const card=element(host,'div','fxModule')
    card.dataset.fx=key
    const enabled=document.createElement('input')
    enabled.type='checkbox'
    const {body,summary}=section(card,key,spec.title,enabled)
    const controls=element(body,'div','fxSettings')
    const data=initial(spec)
    const bypass=new Set()
    function config(){
      const conf={...data}
      for(const band of bypass)conf[band]=null
      return conf
    }
    graphs.add(body,key,config,(k,v,b)=>setField(controls,k,v,b),spec.params)
    function sync(){
      card.classList.toggle('fxOn',enabled.checked)
      summary.textContent=enabled.checked?describe[key](data):'Inactif'
    }
    function update(){sync();changed()}
    function populate(){
      controls.replaceChildren()
      element(controls,'small','fxHelp',help[key])
      fields(controls,spec.params,data,update)
      if(spec.bands){
        const bands=element(controls,'div','fxBands')
        for(const [band,params] of Object.entries(spec.bands)){
          const col=element(bands,'div','fxBand')
          col.dataset.fxBand=band
          const box=document.createElement('input')
          box.type='checkbox'
          box.checked=!bypass.has(band)
          const sub=section(col,'band-'+band,labels[band],box,true)
          const inner=element(sub.body,'fieldset','fxInner')
          inner.disabled=!box.checked
          fields(inner,params,data[band],update)
          box.oninput=()=>{
            if(box.checked)bypass.delete(band)
            else bypass.add(band)
            inner.disabled=!box.checked
            update()
          }
        }
      }
      const reset=button(controls,'fxDefault','Valeurs par défaut')
      reset.onclick=()=>{
        Object.assign(data,initial(spec))
        bypass.clear()
        populate()
        update()
      }
    }
    enabled.oninput=update
    modules.set(key,{
      snapshot(){
        return {enabled:enabled.checked,values:structuredClone(data),
          bypass:Object.fromEntries([...bypass].map(k=>[k,true]))}
      },
      read(){
        if(!enabled.checked)return null
        return structuredClone(config())
      },
      fill(previous){
        enabled.checked=previous?.enabled===true
        Object.assign(data,initial(spec,previous?.values))
        bypass.clear()
        for(const k of Object.keys(spec.bands||{}))if(previous?.bypass?.[k]===true)bypass.add(k)
        populate()
        sync()
      }
    })
  }
  return {
    snapshot(){
      return {normalize:normalize.checked,target:output.target,modules:Object.fromEntries([...modules].map(([key,ctrl])=>[key,ctrl.snapshot()]))}
    },
    settings(){
      const rack=normalize.checked?{target:output.target}:{}
      for(const [key,ctrl] of modules){
        const conf=ctrl.read()
        if(conf)rack[key]=conf
      }
      return rack
    },
    fill(saved){
      for(const [key,ctrl] of modules)ctrl.fill(saved?.modules?.[key])
      normalize.checked=saved?.normalize===true
      output.target=restoreValue(saved?.target,schema.target)
      syncTarget()

      for(const node of host.querySelectorAll('.fxLoudness input'))node.value=output.target
    }
  }
}
