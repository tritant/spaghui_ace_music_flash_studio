// Factory starting points only. Personal snapshots take precedence in mastering.js.
// Keep the band settings available for manual use, with the multiband bypassed.
const band=(threshold,ratio,attack,release)=>({threshold,ratio,attack,release})
function preset(label,note,[bass,low,center,mid,q,air,high],effects){
  const eq={enabled:true,low:{freq:bass,gain:low},mid:{freq:center,gain:mid,q},high:{freq:air,gain:high}}
  const modules=Object.fromEntries(Object.entries(effects).map(([key,values])=>[key,{enabled:key!=='multiband',values}]))
  return {label,note,chain:{eq,denoising:true,db:3,rack:{target:-16,modules}}}
}

export const presets={
  personal:{label:'Mes réglages',note:'Ta chaîne personnelle',chain:{}},
  rock:preset('Rock','Attaque de la batterie préservée, guitares présentes',
    [95,.8,320,-.9,.9,8500,.6],{
      dynamic:{freq:3300,q:1.6,threshold:-22,depth:1.5,ratio:1.7,attack:12,release:115},
      resonance:{lowHz:1900,highHz:10600,contrast:12,depth:1},
      multiband:{cross1:140,cross2:3200,dryWet:45,low:band(-17,1.8,28,140),
        mid:band(-19,1.4,22,110),high:band(-23,1.5,12,100)},
      glue:{threshold:-8.5,ratio:1.7,knee:6,attack:30,release:120,autoRelease:0,highpass:80,makeup:0,dryWet:85},
      imager:{width:105},limiter:{ceiling:-1,lookahead:5,release:115}
    }),
  metal:preset('Metal','Double pédale précise, haut-médiums des guitares maîtrisés',
    [80,.4,280,-1.2,1,9800,-.4],{
      dynamic:{freq:3900,q:1.8,threshold:-23,depth:2,ratio:2,attack:5,release:85},
      resonance:{lowHz:2300,highHz:14000,contrast:10,depth:1.5},
      multiband:{cross1:125,cross2:4000,dryWet:60,low:band(-18,2.1,14,85),
        mid:band(-20,1.6,16,95),high:band(-24,1.8,8,90)},
      glue:{threshold:-7,ratio:1.5,knee:5,attack:18,release:75,autoRelease:0,highpass:105,makeup:0,dryWet:80},
      imager:{width:103},limiter:{ceiling:-1,lookahead:4,release:90}
    }),
  blues:preset('Blues','Bas-médiums chaleureux, compression souple et progressive',
    [110,.4,750,.5,.7,8000,-.5],{
      dynamic:{freq:3100,q:1.1,threshold:-21,depth:1.5,ratio:1.4,attack:22,release:180},
      resonance:{lowHz:2300,highHz:8800,contrast:14,depth:1},
      multiband:{dryWet:25,low:band(-14,1.4,38,190),mid:band(-18,1.3,32,175),high:band(-22,1.2,20,150)},
      glue:{threshold:-9.5,ratio:1.3,knee:10,attack:40,release:180,autoRelease:1,highpass:65,makeup:0,dryWet:75},
      limiter:{ceiling:-1,lookahead:6,release:180}
    }),
  funk:preset('Funk','Basse articulée, caisse claire et percussions nettes',
    [90,.9,390,-.9,1.1,7800,.6],{
      dynamic:{freq:130,q:1.2,threshold:-16,depth:1.5,ratio:1.6,attack:28,release:90},
      multiband:{cross1:150,cross2:3000,dryWet:48,low:band(-16,1.9,32,95),
        mid:band(-20,1.4,24,90),high:band(-23,1.4,18,85)},
      glue:{threshold:-9,ratio:1.6,knee:5,attack:35,release:80,autoRelease:0,highpass:100,makeup:0,dryWet:85},
      exciter:{freq:5200,drive:9,mix:6},imager:{width:106},limiter:{ceiling:-1,lookahead:4,release:95}
    }),
  pop:preset('Pop','Voix présente, sifflantes contrôlées et aigus aérés',
    [105,.6,1850,.5,.8,10500,.6],{
      dynamic:{freq:6800,q:2,threshold:-27,depth:2,ratio:1.8,attack:4,release:80},
      resonance:{lowHz:2400,highHz:9800,contrast:12,depth:1},
      multiband:{dryWet:40,low:band(-17,1.6,25,130),mid:band(-20,1.5,15,115),high:band(-23,1.5,9,90)},
      glue:{threshold:-8.5,ratio:1.5,knee:8,attack:22,release:135,autoRelease:1,highpass:90,makeup:0,dryWet:90},
      exciter:{freq:8500,drive:7,mix:4},imager:{width:107},limiter:{ceiling:-1,lookahead:5,release:120}
    }),
  electro:preset('Électro','Sous-grave contrôlé, attaques nettes et stéréo large',
    [65,.8,300,-.8,.8,10000,.5],{
      dynamic:{freq:65,q:1.1,threshold:-14,depth:2,ratio:1.8,attack:20,release:105},
      resonance:{lowHz:2800,highHz:13800,contrast:12,depth:1},
      multiband:{cross1:110,cross2:4500,dryWet:55,low:band(-17,2,18,100),
        mid:band(-19,1.5,18,105),high:band(-24,1.5,8,85)},
      glue:{threshold:-8,ratio:1.7,knee:4,attack:25,release:95,autoRelease:0,highpass:125,makeup:0,dryWet:80},
      exciter:{freq:6400,drive:8,mix:5},imager:{width:110},limiter:{ceiling:-1,lookahead:4,release:100}
    }),
  hiphop:preset('Hip-hop','Sous-grave soutenu, voix nette et centre stable',
    [70,1,340,-1,1,9000,.5],{
      dynamic:{freq:6200,q:1.6,threshold:-26,depth:1.5,ratio:1.7,attack:5,release:95},
      resonance:{lowHz:1800,highHz:9600,contrast:13,depth:1},
      multiband:{cross1:115,cross2:3800,dryWet:50,low:band(-16,2,24,130),
        mid:band(-19,1.5,20,130),high:band(-23,1.3,14,100)},
      glue:{threshold:-9,ratio:1.5,knee:7,attack:32,release:145,autoRelease:0,highpass:140,makeup:0,dryWet:85},
      limiter:{ceiling:-1,lookahead:5,release:135}
    }),
  jazz:preset('Jazz','Compression très légère, nuances et image stéréo préservées',
    [95,.3,460,-.4,.7,11200,.4],{
      dynamic:{freq:2800,q:1.2,threshold:-19,depth:1,ratio:1.3,attack:28,release:220},
      resonance:{lowHz:2600,highHz:10400,contrast:15,depth:.5},
      glue:{threshold:-9,ratio:1.2,knee:12,attack:55,release:240,autoRelease:1,highpass:70,makeup:0,dryWet:65},
      limiter:{ceiling:-1,lookahead:8,release:230}
    }),
  acoustic:preset('Acoustique','Attaque des cordes préservée, résonances atténuées',
    [85,-.5,250,-.7,1.2,9500,.7],{
      dynamic:{freq:3400,q:1.4,threshold:-22,depth:1,ratio:1.4,attack:18,release:155},
      resonance:{lowHz:150,highHz:9500,contrast:13,depth:1},
      glue:{threshold:-10,ratio:1.3,knee:10,attack:45,release:200,autoRelease:1,highpass:75,makeup:0,dryWet:70},
      imager:{width:103},limiter:{ceiling:-1,lookahead:7,release:190}
    })
}
