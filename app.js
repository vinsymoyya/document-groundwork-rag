const $ = id => document.getElementById(id);
const samples = ['sample_api.pdf','sample_operations.pdf'];
const localTypes = ['pdf','txt','md'];
const remoteTypes = ['pdf','jpg','jpeg','webp','png','mp4'];
const docs = [];
let remote, session, pending=false, previewURL, previewJob;
const el=(tag,text,cls)=>{
  const node=document.createElement(tag);
  if (text!==undefined) node.textContent=text;
  if (cls) node.className=cls;
  return node;
};
const notice=(text='',error=false)=>{
  $('notice').textContent=text;
  $('notice').classList.toggle('error',error);
};
function busy(value) {
  pending=value;
  for(const node of document.querySelectorAll('main button,main textarea')) node.disabled=value;
}
function reset() {
  $('log').replaceChildren();
  $('log').hidden=$('reset').hidden=true;
  $('hero').hidden=false;
  $('ideas').hidden=!docs.length||docs.some(d=>!d.sample);
  $('question').value='';
  notice();
  if(session){
    api('/api/sessions/'+encodeURIComponent(session),{method:'DELETE'}).catch(()=>{
      notice('The server could not confirm session removal. Check your server.',true);
    });
    session=null;
  }
}
function refresh() {
  reset();
  $('list').replaceChildren();
  $('count').textContent=docs.length;
  $('scope').textContent=docs.length+' source'+(docs.length===1?'':'s');
  $('list-title').textContent=!docs.length?'No files':docs.every(d=>d.sample)?'Sample files':'Your files';
  $('samples').hidden=!!docs.length;
  $('clear').hidden=!docs.length;
  for (const doc of docs){
    const item=el('li'),button=el('button',undefined,'doc'),remove=el('button','×','remove');
    const name=el('span',doc.file.name);
    name.append(el('small',doc.pages.length?doc.pages.length+' page'+(doc.pages.length===1?'':'s'):'View file'));
    button.append(el('b',doc.type.toUpperCase()),name);
    button.title='Preview '+doc.file.name;
    button.onclick=()=>preview(doc);
    remove.setAttribute('aria-label','Remove '+doc.file.name);
    remove.onclick=()=>{docs.splice(docs.indexOf(doc),1);refresh()};
    item.append(button,remove);
    $('list').append(item);
  }
}
async function pdf(file) {
  const lib=await import('./vendor/pdf.min.js');
  lib.GlobalWorkerOptions.workerSrc=new URL('./vendor/pdf.worker.min.js',import.meta.url).href;
  const task=lib.getDocument({data:await file.arrayBuffer(),isEvalSupported:false,stopAtErrors:false});
  try{return {book:await task.promise,task}}
  catch(e){await task.destroy();throw e}
}
async function read(file,sample) {
  const type=file.name.split('.').pop().toLowerCase();
  if(!(remote?remoteTypes:localTypes).includes(type)) throw Error(remote?'Choose a PDF, JPG, PNG, WebP or MP4.':'Choose PDF, TXT or Markdown. Connect a model to include images and video.');
  if(file.size>10*1024**2||!file.size) throw Error('Use nonempty files up to 10 MiB each.');
  const pages=[];
  if(type==='pdf'){
    let book,task;
    try {({book,task}=await pdf(file))} catch {throw Error('Cannot open '+file.name+'. Try a readable, unencrypted text PDF in an up-to-date browser.')}
    try{
      if(book.numPages>150) throw Error('Use PDFs up to 150 pages.');
      let size=0;
      for(let p=1;p<=book.numPages;p++){
        const page=await book.getPage(p);
        const content=await page.getTextContent();
        const text=content.items.map(t=>t.str||'').join(' ').replace(/\s+/g,' ').trim();
        size+=text.length;
        if(size>200000)throw Error('Reduce each document to 200,000 text characters.');
        pages.push(text);
        page.cleanup();
      }
    } finally {await task.destroy()}
  }else if(localTypes.includes(type)){
    const text=await file.text();
    if(text.length>200000)throw Error('Reduce each document to 200,000 text characters.');
    pages.push(text.trim());
  }
  if(localTypes.includes(type)&&!pages.some(Boolean))throw Error('No extractable text in '+file.name+'. Scans need OCR first.');
  return {file,type,pages,sample};
}
async function add(files,sample=false) {
  if(pending||!files.length)return;
  busy(true);
  notice('Reading files…');
  try {
    const keep=sample||docs.every(d=>d.sample)?[]:docs;
    if(files.length+keep.length>5)throw Error('Choose up to five files.');
    const names=[...keep.map(d=>d.file),...files].map(f=>f.name.toLowerCase());
    if(new Set(names).size!==names.length)throw Error('Use a distinct name for every file.');
    const added=[];
    for(const file of files)added.push(await read(file,sample));
    docs.splice(0,docs.length,...keep,...added);
    refresh();
  }catch(e){if(!docs.length)refresh();notice(e.message,true)}
  finally{busy(false)}
}
async function loadSamples(){
  busy(true);notice('Opening sample PDFs…');
  try {
    const files=await Promise.all(samples.map(async name=>{
      const response=await fetch('./'+name);
      if(!response.ok) throw Error('Sample unavailable.');
      return new File([await response.blob()],name,{type:'application/pdf'});
    }));
    busy(false);
    await add(files,true);
  } catch {busy(false);refresh();notice('Unable to load the sample PDFs. Add a file to start.',true)}
}
async function preview(doc,page=1,ms=null){
  const viewer=$('viewer');
  $('filename').textContent=doc.file.name;
  viewer.textContent='Opening…';
  $('preview').showModal();
  const job=previewJob={};
  try{
    if(doc.type==='pdf'){
      const {book,task}=await pdf(doc.file);
      try{
        const sheet=await book.getPage(page);
        const base=sheet.getViewport({scale:1}); const scale=Math.min(1.6,1800/Math.max(base.width,base.height));
        const viewport=sheet.getViewport({scale});
        const canvas=el('canvas');
        canvas.width=viewport.width;canvas.height=viewport.height;canvas.style.width='100%';
        await sheet.render({canvasContext:canvas.getContext('2d'),viewport}).promise;
        if(previewJob===job) viewer.replaceChildren(el('p','Page '+page+' of '+book.numPages,'small'),canvas);
      } finally{await task.destroy()}
    } else if(localTypes.includes(doc.type))viewer.textContent=doc.pages[0];
    else{
      const content=el(doc.type==='mp4'?'video':'img');
      previewURL=URL.createObjectURL(doc.file);
      content.src=previewURL;content.controls=true;content.alt=doc.file.name;
      if(ms!=null)content.onloadedmetadata=()=>{content.currentTime=ms/1000};
      viewer.replaceChildren(content);
    }
  }catch(e){console.warn(e.message);if(previewJob===job)viewer.textContent=doc.pages[page-1]||'Preview unavailable.'}
}
$('preview').onclose=()=>{
  previewJob=null;
  $('viewer').replaceChildren();
  if(previewURL) URL.revokeObjectURL(previewURL);
};
const stop=new Set('a about after an and are as at be by can could did do does for from give happens how i in is it long many me of on or per please should tell that the these this to was were what when where which who why will with would you your'.split(' '));
function words(text){
  return (text.toLowerCase().match(/[\p{L}\p{N}]+/gu)||[]).filter(w=>!stop.has(w)).map(w=>w.length>4?w.replace(/s$/,''):w);
}
function retrieve(query){
  const terms=[...new Set(words(query))];
  if(!terms.length)return [];
  const rows=[];
  for(const doc of docs)doc.pages.forEach((text,i)=>{
    const sentences=text.split(/(?<=[.!?])\s+|\n+/u);
    for(const sentence of sentences){
      for(let offset=0;offset<sentence.length;offset+=540){
        const quote=sentence.slice(offset,offset+600).trim();
        const vocab=new Set(words(quote));
        const hits=terms.filter(t=>vocab.has(t)).length;
        if(hits>=Math.ceil(terms.length*.45)){
          rows.push({document:doc.file.name,page:i+1,quote,score:hits/(1+vocab.size*.002)});
        }
      }
    }
  });
  return rows.sort((a,b)=>b.score-a.score).slice(0,3);
}
async function api(path,opts){
  const headers={...opts.headers};
  if(remote.token) headers.Authorization='Bearer '+remote.token;
  let response;
  try{response=await fetch(remote.url+path,{...opts,headers,credentials:'omit',redirect:'error',signal:AbortSignal.timeout(240000)})}
  catch{throw Error('Could not reach the API. Check the server address, allowed origins and timeouts.')}
  const body=await response.json();
  if(!response.ok){
    if(response.status===404)session=null;
    throw Error(typeof body.detail==='string'?body.detail:'The API declined the request.');
  }
  return body;
}
const post=(path,body)=>api(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
async function askServer(question){
  if(!session){
    const body=new FormData();
    for(const doc of docs)body.append('files',doc.file,doc.file.name);
    const upload=await api('/api/documents',{method:'POST',body});
    if(!upload.session_id)throw Error('Unexpected API response.');
    session=upload.session_id;
  }
  return post('/api/chat',{session_id:session,question,request_id:crypto.randomUUID()});
}
function show(question,answer){
  const article=el('article');
  article.append(el('h2',question));
  if(remote)article.append(el('p',answer.answer));
  else article.append(el('h3',answer.sources.length?'Matching passages':'No matching passage. Try another search term.'));
  for(const source of answer.sources){
    const doc=docs.find(d=>d.file.name===source.document);
    if(!doc)continue;
    const quote=el('blockquote',source.quote);
    const position=source.kind==='video'?(source.timestamp_ms/1000).toFixed(2)+' s · model observation':
      source.kind==='image'?'model observation':'page '+source.page;
    const cite=el('button',source.document+' · '+position+' ↗');
    cite.onclick=()=>preview(doc,source.page,source.timestamp_ms);
    quote.append(cite);article.append(quote);
  }
  if(remote&&answer.turn_id){
    const choices=el('div',undefined,'row');
    for(const value of ['helpful','incorrect','incomplete']){
      const button=el('button',value[0].toUpperCase()+value.slice(1),'quiet');
      button.onclick=async()=>{
        try{await post('/api/feedback',{session_id:session,turn_id:answer.turn_id,rating:value});choices.textContent='Feedback recorded.'}
        catch(e){notice(e.message,true)}
      };
      choices.append(button);
    }
    article.append(choices);
  }
  $('ideas').hidden=$('hero').hidden=true;
  $('log').hidden=$('reset').hidden=false;
  $('log').append(article);
  $('log').scrollTop=article.offsetTop-$('log').firstChild.offsetTop;
}
$('ask').onsubmit=async event=>{
  event.preventDefault();
  if(pending)return;
  const q=$('question').value.trim();
  if(!docs.length){notice('Add a source or load the samples first.',true);return}
  if(!q){$('question').focus();return}
  busy(true);notice(remote?'Waiting for the server…':'Searching…');
  try{
    const result=remote?await askServer(q):{sources:retrieve(q)};
    if(!Array.isArray(result.sources))throw Error('Unexpected answer format.');
    show(q,result);$('question').value='';notice();
  }catch(e){notice(e.message,true)}
  finally{busy(false);$('question').focus()}
};
$('question').onkeydown=e=>{
  if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();$('ask').requestSubmit()}
};
for(const b of $('ideas').children)if(b.tagName==='BUTTON')b.onclick=()=>{
  $('question').value=b.textContent;$('ask').requestSubmit();
};
$('clear').onclick=()=>{docs.length=0;refresh()};
$('reset').onclick=()=>{reset();$('question').focus()};
$('samples').onclick=loadSamples;
$('add').onclick=$('attach').onclick=()=>$('files').click();
$('files').onchange=()=>{add([...$('files').files]);$('files').value=''};
$('add').ondragover=e=>{e.preventDefault();$('add').classList.add('over')};
$('add').ondragleave=()=>$('add').classList.remove('over');
$('add').ondrop=e=>{e.preventDefault();$('add').classList.remove('over');add([...e.dataTransfer.files])};
$('results').onclick=()=>$('evaluation').showModal();
$('mode').onclick=$('connect').onclick=()=>{$('config-error').textContent='';$('settings').showModal()};
for(const btn of document.querySelectorAll('.close'))btn.onclick=()=>btn.closest('dialog').close();
function setMode(next){
  reset();remote=next;
  const allowed=remote?remoteTypes:localTypes;
  const removed=docs.some(doc=>!allowed.includes(doc.type));
  if(removed)docs.splice(0,docs.length,...docs.filter(d=>allowed.includes(d.type)));
  $('files').accept=allowed.map(t=>'.'+t).join(',');
  $('formats').textContent=remote?'PDF, JPEG, PNG, WebP or MP4':'Drop PDFs or text files here';
  $('mode').querySelector('span').textContent=remote?'Groundwork API':'Browser search';
  $('intro').textContent=remote?'Ask a question and inspect the evidence behind the answer.':'Find the passages behind an answer, right down to the page.';
  $('policy').textContent=remote?'Files go to your API when you ask.':'Files stay in this tab.';
  if(remote)$('explain').textContent='Questions and selected files go to '+remote.url+'. Verify generated answers against the source.';
  else $('explain').replaceChildren('Search returns matching text. ',connect,' for generated answers, images and video.');
  $('secret').value='';
  $('settings').close();refresh();
  if(removed)notice('Files incompatible with this mode have been removed.');
}
const connect=$('connect');
$('local').onclick=()=>setMode(null);
$('configure').onsubmit=e=>{
  e.preventDefault();
  const url=new URL($('endpoint').value);
  if((url.protocol!=='https:'&&!(url.protocol==='http:'&&['localhost','127.0.0.1'].includes(url.hostname)))||url.username||url.password||url.search||url.hash){
    $('config-error').textContent='Use HTTPS or a loopback URL without credentials or parameters.';return;
  }
  setMode({url:url.href.replace(/\/+$/,''),token:$('secret').value});
};
loadSamples();
