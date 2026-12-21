'use strict';
const el=id=>document.getElementById(id), pad=el('pad'), ctx=pad.getContext('2d',{willReadFrequently:true});
let layers=[], drawing=false, revision=0;
const photos=new URLSearchParams(location.search).get('modelo')==='fotos';
const modelFolder=photos?'modelo-fotos':'modelo';
const feedbackKey=photos?'tinta-feedback-fotos-v1':'tinta-feedback-uci-v1';
let currentInputs=null, baseHead, anchors;
function clearFeedback(){
  currentInputs=null;
  el('feedback').hidden=true;
  el('correct').value='';
}
function readFeedback(){
  return JSON.parse(localStorage.getItem(feedbackKey)||'[]');
}
// Freeze both hidden layers. Refit the output weights using the gradient of
// cross-entropy, replaying previous corrections from the original checkpoint.
function trainHead(records){
  return tf.tidy(()=>{
    const samples=[...anchors.map((pixels,label)=>({pixels,label})),...records];
    let features=tf.tensor2d(samples.map(sample=>sample.pixels));
    for(const {w,b} of layers.slice(0,-1))features=features.matMul(w).add(b).relu();
    const targets=tf.oneHot(tf.tensor1d(samples.map(s=>s.label),'int32'),10);
    let w=tf.tensor2d(baseHead.w),b=tf.tensor1d(baseHead.b);
    const scale=.035/samples.length;
    for(let epoch=0;epoch<100;epoch++){
      const next=tf.tidy(()=>{
        const error=features.matMul(w).add(b).softmax().sub(targets);
        return [w.sub(features.transpose().matMul(error).mul(scale)),b.sub(error.sum(0).mul(scale))];
      });
      w.dispose();b.dispose();[w,b]=next;
    }
    return {w,b};
  });
}
function installHead(head){
  const previous=layers[layers.length-1];
  layers[layers.length-1]=head;
  previous.w.dispose();previous.b.dispose();
}
el('feedback').onsubmit=event=>{
  event.preventDefault();
  const code=el('correct').value.trim();
  if(!currentInputs)return;
  if(!/^[0-9]+$/.test(code)||code.length!==currentInputs.length){
    el('status').textContent='Escribe una cifra por segmento ('+currentInputs.length+'). Si faltan cifras, sepáralas y repite la lectura.';
    return;
  }
  let candidate;
  try{
    const records=readFeedback();
    currentInputs.forEach((pixels,i)=>{
      const existing=records.find(sample=>sample.pixels.every((v,j)=>v===pixels[j]));
      if(existing)existing.label=Number(code[i]);
      else records.push({pixels,label:Number(code[i])});
    });
    candidate=trainHead(records);
    localStorage.setItem(feedbackKey,JSON.stringify(records));
  }catch{
    if(candidate){candidate.w.dispose();candidate.b.dispose();}
    el('status').textContent='No se pudo guardar la corrección. La versión anterior sigue activa.';
    return;
  }
  installHead(candidate);
  predict(currentInputs);
  el('status').textContent='Corrección guardada. Lectura recalculada con el modelo personalizado.';
};
let marking=false;
let cutsManual=[];
el('split').onclick=()=>{
  marking=!marking;
  cutsManual=[];
  el('split').textContent=marking?'Volver a automático':'Marcar separaciones';
  readPad();
  if(marking)el('status').textContent='Pulsa entre cada par de cifras. La lectura se actualizará tras cada marca.';
};
function reset(){
  marking=false;cutsManual=[];
  el('split').hidden=true;el('split').textContent='Marcar separaciones';
  clearFeedback();
  revision++;ctx.fillStyle='white';ctx.fillRect(0,0,pad.width,pad.height);
  el('digit').textContent='—';el('confidence').textContent='Sin lectura';el('bars').replaceChildren();
}
function point(e){const r=pad.getBoundingClientRect();return [(e.clientX-r.left)*pad.width/r.width,(e.clientY-r.top)*pad.height/r.height];}
pad.onpointerdown=e=>{if(marking){cutsManual.push(Math.round(point(e)[0]));readPad();return;}clearFeedback();revision++;drawing=true;pad.setPointerCapture(e.pointerId);ctx.lineWidth=26;ctx.lineCap='round';ctx.strokeStyle='#111';ctx.beginPath();const [x,y]=point(e);ctx.moveTo(x-.01,y);ctx.lineTo(x,y);ctx.stroke();};
pad.onpointermove=e=>{if(drawing){ctx.lineTo(...point(e));ctx.stroke();}};
pad.onpointerup=pad.onpointercancel=()=>{if(drawing){drawing=false;readPad();}};
el('clear').onclick=()=>{reset();el('status').textContent='Mesa vacía.';};
function readPad(){
  const {width,height}=pad;
  const raw=ctx.getImageData(0,0,width,height).data;
  const ink=new Uint8Array(width*height);
  const stack=new Int32Array(ink.length);
  for(let i=0;i<ink.length;i++){
    const offset=i*4;
    ink[i]=(.299*raw[offset]+.587*raw[offset+1]+.114*raw[offset+2])<150;
  }
  if(marking&&cutsManual.length){
    const bounds=[0,...new Set(cutsManual.filter(x=>x>0&&x<width)),width].sort((a,b)=>a-b);
    const inputs=[];
    for(let i=1;i<bounds.length;i++){
      const points=[];
      let left=width,right=0,top=height,bottom=0;
      for(let y=0;y<height;y++)for(let x=bounds[i-1];x<bounds[i];x++){
        const id=y*width+x;
        if(!ink[id])continue;
        points.push(id);left=Math.min(left,x);right=Math.max(right,x);
        top=Math.min(top,y);bottom=Math.max(bottom,y);
      }
      if(points.length)inputs.push(normalize(raw,left,right,top,bottom,points));
    }
    if(inputs.length)predict(inputs);
    return;
  }
  const components=[];
  for(let seed=0;seed<ink.length;seed++){
    if(!ink[seed])continue;
    let size=1,left=width,right=0,top=height,bottom=0;
    stack[0]=seed;ink[seed]=0;
    const points=[];
    while(size){
      const id=stack[--size],x=id%width,y=Math.floor(id/width);
      points.push(id);
      left=Math.min(left,x);right=Math.max(right,x);
      top=Math.min(top,y);bottom=Math.max(bottom,y);
      for(let ny=Math.max(0,y-1);ny<=Math.min(height-1,y+1);ny++){
        for(let nx=Math.max(0,x-1);nx<=Math.min(width-1,x+1);nx++){
          const neighbor=ny*width+nx;
          if(ink[neighbor]){ink[neighbor]=0;stack[size++]=neighbor;}
        }
      }
    }
    components.push({left,right,top,bottom,points});
  }
  const tallest=components.reduce((max,c)=>Math.max(max,c.bottom-c.top+1),0);
  const parts=[];
  for(const component of components){
    if(component.bottom-component.top+1<Math.max(3,tallest*.18))continue;
    const columns=new Int32Array(component.right-component.left+1);
    for(const id of component.points)columns[id%width-component.left]++;
    const cuts=[];
    function split(start,end){
      const h=component.bottom-component.top+1;
      if(end-start+1<h*1.45)return;
      const margin=Math.max(2,Math.round(h*.38));
      let cut=-1,best=Infinity;
      for(let k=start+margin;k<=end-margin;k++){
        // Prefer a narrow ink bridge away from the outer edges.
        const cost=columns[k]/h+.035*Math.abs(2*k-start-end)/(end-start);
        if(cost<best){best=cost;cut=k;}
      }
      if(cut<0||columns[cut]>h*.14)return;
      split(start,cut-1);cuts.push(cut);split(cut,end);
    }
    split(0,columns.length-1);
    let lower=component.left;
    for(const stop of [...cuts.map(k=>component.left+k),component.right+1]){
      const points=component.points.filter(id=>id%width>=lower&&id%width<stop);
      if(points.length){
        let t=height,b=0;
        for(const id of points){const y=Math.floor(id/width);t=Math.min(t,y);b=Math.max(b,y);}
        parts.push({left:lower,values:normalize(raw,lower,stop-1,t,b,points)});
      }
      lower=stop;
    }
  }
  parts.sort((a,b)=>a.left-b.left);
  const inputs=parts.map(part=>part.values);
  if(!inputs.length){reset();el('status').textContent='No se detectaron cifras oscuras.';return;}
  predict(inputs);
}
function normalize(raw,left,right,top,bottom,points){
  const w=right-left+1,h=bottom-top+1,scale=Math.min(7/w,8/h),values=Array(64).fill(0);
  for(const id of points){
    const y=Math.floor(id/pad.width),x=id%pad.width;
    const col=Math.min(7,Math.floor((8-w*scale)/2+(x-left+.5)*scale));
    const row=Math.min(7,Math.floor((8-h*scale)/2+(y-top+.5)*scale));
    values[row*8+col]+=(1-(.299*raw[(y*pad.width+x)*4]+.587*raw[(y*pad.width+x)*4+1]+.114*raw[(y*pad.width+x)*4+2])/255)*scale*scale;
  }
  return values.map(v=>Math.min(1,v));
}
function predict(inputs){
  if(!layers.length)return;
  currentInputs=inputs;
  el('feedback').hidden=false;
  el('correct').value='';
  const scores=tf.tidy(()=>{let x=tf.tensor2d(inputs);layers.forEach(({w,b},i)=>{x=x.matMul(w).add(b);if(i<layers.length-1)x=x.relu();});return x.softmax().arraySync();});
  const digits=scores.map(row=>row.indexOf(Math.max(...row)));
  el('digit').textContent=digits.join('');
  el('confidence').textContent=digits.length===1?'Probabilidades por clase':'Puntuación por cifra, de izquierda a derecha';
  const entries=digits.length===1?scores[0].map((v,i)=>[i,v]):digits.map((digit,i)=>[digit,scores[i][digit]]);
  el('bars').replaceChildren(...entries.map(([digit,v])=>{
    const row=document.createElement('div'),bar=document.createElement('progress');
    bar.max=1;bar.value=v;row.append(String(digit),bar,(100*v).toFixed(1)+'%');return row;
  }));
  el('status').textContent='Imagen analizada localmente.';
}
el('file').onchange=async e=>{const file=e.target.files[0];if(!file)return;clearFeedback();const ticket=++revision;e.target.value='';
  try{const img=await createImageBitmap(file);if(ticket!==revision){img.close();return;}reset();const s=Math.min(pad.width/img.width,pad.height/img.height);ctx.imageSmoothingEnabled=true;ctx.drawImage(img,(pad.width-img.width*s)/2,(pad.height-img.height*s)/2,img.width*s,img.height*s);img.close();readPad();el('split').hidden=false;}
  catch{if(ticket===revision)el('status').textContent='No se pudo leer la imagen. Prueba con PNG o JPEG.';}
};
function thumbnail(values){const c=document.createElement('canvas');c.width=c.height=8;const g=c.getContext('2d');values.forEach((v,i)=>{const n=Math.round(255*(1-v));g.fillStyle='rgb('+[n,n,n].join(',')+')';g.fillRect(i%8,Math.floor(i/8),1,1);});return c;}
async function start(){
  reset();const [weights,data]=await Promise.all(['pesos','evaluacion'].map(async name=>{const r=await fetch(modelFolder+'/'+name+'.json');if(!r.ok)throw Error(name);return r.json();}));
  layers=weights.map(({w,b})=>({w:tf.tensor2d(w),b:tf.tensor1d(b)}));
  baseHead=weights.at(-1);
  anchors=data.ejemplos;
  try {const saved=readFeedback();if(saved.length)installHead(trainHead(saved));} catch {el('status').textContent='No se pudieron cargar las correcciones locales.';}
  data.ejemplos.forEach((v,i)=>{const c=thumbnail(v),b=document.createElement('button');b.setAttribute('aria-label','Probar muestra '+i);b.append(c);b.onclick=()=>{reset();ctx.imageSmoothingEnabled=false;ctx.drawImage(c,(pad.width-pad.height)/2,0,pad.height,pad.height);predict([v]);};el('samples').append(b);});
  el('metrics').textContent=data.aciertos+' aciertos de '+data.total+(photos?' códigos completos de prueba (':' dígitos UCI de prueba (')+(100*data.aciertos/data.total).toFixed(1)+' %). Modelo seleccionado en la época '+data.epoca+'.';
  const g=el('chart').getContext('2d'),max=Math.max(...data.historia.flat());
  ['#21493b','#c05432'].forEach((color,j)=>{g.beginPath();g.strokeStyle=color;g.lineWidth=3;data.historia.forEach((v,i)=>g.lineTo(2+i*796/Math.max(1,data.historia.length-1),116-v[j]*110/max));g.stroke();});
  el('status').textContent='Listo para leer.';
}
window.addEventListener('pagehide',e=>{if(!e.persisted)layers.forEach(({w,b})=>{w.dispose();b.dispose();});});
start().catch(()=>{el('status').textContent='No se pudo iniciar el modelo. Abre la aplicación desde el servidor local.';});
