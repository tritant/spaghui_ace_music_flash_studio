import {mountStudio} from './studio.js'

export const replaceFields=true
const live=new Map()

// runWorkflow dispatches all active outputs in the current cluster. Read
// the graph only. Muting nodes temporarily would alter undo and queued runs.
let schemas,loadingSchemas
function loadSchemas(){
  if(!schemas&&!loadingSchemas){
    loadingSchemas=fetch('/api/nodes').then(r=>r.ok?r.json():null).then(data=>{schemas=data})
      .catch(()=>{}).finally(()=>{loadingSchemas=null})
  }
}
// Older graph snapshots omit text parameters. Read only the matching
// saver in the current tab. If it cannot be identified, keep the warning.
function saverHasText(graph,n){
  if(n.params)return !!String(n.params.txt??'').trim()
  if(!graph.cacheId||typeof activeTab==='undefined'||activeTab?.root?.cacheId!==graph.cacheId)return true
  let root=activeTab.root
  for(const id of n.path||[])root=root?.nodes?.find(item=>item.id===id)?.graph
  const id=String(n.id).split('/').pop()
  const saver=root?.nodes?.find(item=>String(item.id)===id&&item.type===n.type)
  return !saver||!!String(saver.params?.txt??'').trim()
}
function checkDispatch(api,spin){
  const graph=api.getGraphSnapshot?.()
  const id=String(api.nodeId),scope=id.slice(0,id.lastIndexOf('/')+1)
  const nodes=graph?.nodes
  let others
  if(nodes){
    const disabled=new Set(nodes.filter(n=>n.effectiveMode||n.mode).map(n=>n.id))
    const active=n=>!disabled.has(n.id)&&!(n.path||[]).some((_,i)=>disabled.has(n.path.slice(0,i+1).join('/')))
    const self=nodes.find(n=>String(n.id)===id)
    if(!self||!active(self))throw Error('Le Studio ou son groupe est désactivé.')
    others=nodes.filter(n=>{
      if(n===self||!String(n.id).startsWith(scope)||!active(n))return false
      const def=schemas?.[n.type]
      if(!def)return !['cluster','cluster_input','cluster_output'].includes(n.type)
      const connected=Object.keys(n.inputs||{}).length>0
      if(def.editor==='super-saver')return connected||saverHasText(graph,n)
      if(n.type==='save_image'&&!n.inputs?.image)return false
      if(['lut-generator','image-compare'].includes(def.editor)&&def.ports?.some(
        ([port])=>!def.optionalPorts?.includes(port)&&!n.inputs?.[port]))return false
      if(def.runTarget&&def.editor!=='display')return true
      return (def.terminal||def.runTarget)&&connected
    })
    if(!others.length)return
  }
  const names=others?.map(n=>(n.title||n.name||n.type)+' · '+n.id).join('\n')||'Liste des sorties indisponible'
  // Approve only the current Spin sequence, and check for added targets again.
  if(spin?.approvedTargets===names)return
  if(!confirm('SpaghUI peut aussi lancer ces sorties du graphe.\n\n'+names+
    '\n\nContinuer'+(spin?' pour cette série Spin':'')+' ? Pour isoler le Studio, annule et désactive les autres sorties.'))
    throw Error('Lancement annulé. Aucune commande envoyée.')
  if(spin)spin.approvedTargets=names
}
// The user can override this default width by resizing the card.
const defaultWidth=1480
const signature=api=>{
  // A queue acknowledgement can clear the command without changing the editor.
  const {command,...params}=api.getParams()
  return JSON.stringify([params,['audio','prompt','lyrics','abc','seed','artwork'].map(k=>api.isConnected(k))])
}

// SpaghUI rebuilds all cards synchronously on setParams. Reuse the editor
// during that redraw, but let undo, reconnection or removal replace it.
export function render(panel,api){
  const key=JSON.stringify([api.cacheId,api.nodeId])
  let view=live.get(key)
  if(!view||view.panel||view.signature!==signature(api)){
    const host=document.createElement('div')
    // A redraw after Undo may restore the empty node parameters.
    // Keep only that card's original project ID across synchronous redraws.
    const identity=(!view?.panel&&view?.identity)||{}
    view={host,api,identity,signature:signature(api)}
    loadSchemas()
    const bridge={
      checkDispatch:spin=>checkDispatch(view.api,spin),
      getParams:()=>view.api.getParams(),
      isConnected:k=>view.api.isConnected(k),
      runWorkflow:()=>!!view.panel&&view.api.runWorkflow(),
      setParams(values){
        if(!view.panel&&!view.flushing)return false
        const next=view.api.getParams()
        for(const [k,v] of Object.entries(values))if(!view.api.isConnected(k))next[k]=v
        view.signature=signature({getParams:()=>next,isConnected:bridge.isConnected})
        return view.api.setParams(values)
      }
    }
    view.dispose=mountStudio(host,bridge,identity)
    live.set(key,view)
  }
  view.api=api
  view.panel=panel
  const size=document.createElement('style')
  // SpaghUI records an inline min-height even on a horizontal resize.
  // Ignore only that constraint on Studio cards so shorter tabs shrink.
  size.textContent=`.node:not(.collapsed):has(> .node-body > .node-extension.ace-music-flash){
    width:${defaultWidth}px;
    min-height:0 !important;
  }`
  panel.classList.add('ace-music-flash')
  panel.append(view.host,size)
  const root=view.host.shadowRoot
  queueMicrotask(()=>{
    if(view.panel!==panel||!panel.isConnected)return
    const focus=view.focus
    view.focus=null
    if(focus?.isConnected&&document.activeElement===document.body)focus.focus({preventScroll:true})
    for(const [el,x,y] of view.scroll||[]){el.scrollLeft=x;el.scrollTop=y}
    view.scroll=null
    if(view.resumeAudio)root.getElementById(view.resumeAudio)?.play().catch(()=>{})
    view.resumeAudio=false
  })
  api.onDispose(()=>{
    if(view.panel!==panel)return
    view.panel=null
    view.focus=root.activeElement||view.focus
    view.scroll=Array.from(root.querySelectorAll('textarea,main,#sheet,#piano,#themes')).map(el=>[el,el.scrollLeft,el.scrollTop])
    view.resumeAudio=Array.from(root.querySelectorAll('audio')).find(a=>!a.paused)?.id
    queueMicrotask(()=>{
      if(view.panel||view.disposed)return
      view.disposed=true
      if(live.get(key)===view)live.delete(key)
      // Folding a card may precede the debounce timer. Save its final edit
      // only if the original node still owns these exact parameters.
      view.flushing=!live.has(key)&&view.api.setParams({})&&signature(view.api)===view.signature
      view.dispose(view.flushing)
      view.flushing=false
    })
  })
}
