/* QubitGuard visual client. All scientific results come from the local API. */
'use strict';
const $ = id => document.getElementById(id);
const state = {shot:null,decoder:'neural',view:'lattice',round:0,playing:false,timer:null,rows:[],pairs:[],version:null,busy:false};
const SVG_NS='http://www.w3.org/2000/svg';
const palette={neural:'#bd943e',correlated:'#468cc5',standard:'#738d70'};
const labels={neural:'Neural hybrid',correlated:'Correlated matching',standard:'Standard matching',mlp:'Flat MLP',temporal_ablation:'Temporal ablation'};
function element(tag,attrs={},text){const n=document.createElementNS(SVG_NS,tag);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,String(v)));if(text!==undefined)n.textContent=text;return n;}
function safeText(value){return value===null||value===undefined?'—':String(value);}
function percentage(x,d=2){return Number.isFinite(Number(x))?(Number(x)*100).toFixed(d)+'%':'—';}
function decoderName(k){if(labels[k])return labels[k];const m=String(k).match(/^d[357]_(residual|direct|no_time|no_correlation)_s(\d+)(_single)?$/);if(m){const names={residual:'FrameNet',direct:'Direct neural',no_time:'No neural time order',no_correlation:'No correlated context'};return names[m[1]]+(m[3]?' · single-p training':' · seed '+m[2]);}return String(k).replaceAll('_',' ');}
function logical(value){return value===null||value===undefined?'—':Number(value)+' '+(Number(value)?'(flipped)':'(unchanged)');}
function stopPlayback(){state.playing=false;clearInterval(state.timer);state.timer=null;$('play').textContent='▶';$('play').setAttribute('aria-label','Play syndrome history');}
function timelineBounds(shot){return Math.max(0,...(shot.detectors||[]).map(d=>Number(d.t)||0));}
async function jsonRequest(url,options){const r=await fetch(url,options);if(!r.ok){let msg=`Request failed (${r.status}).`;try{const x=await r.json();msg=typeof x.detail==='string'?x.detail:JSON.stringify(x.detail||x);}catch{}throw new Error(msg);}return r.json();}
function controlsPayload(){return {distance:Number($('distance').value),noise:Number($('noise').value),seed:Number($('seed').value),profile:$('profile').value,basis:$('basis').value};}
const replayButtons = [...document.querySelectorAll('[data-seed]')];
function setDistance(distance) {
  $('distance').value = distance;
  updateDownload();
  document.querySelectorAll('[data-distance]').forEach(button => {
    const selected = Number(button.dataset.distance) === Number(distance);
    button.classList.toggle('active', selected);
    button.setAttribute('aria-pressed', selected);
  });
}
function loadReplay(button) {
  if (state.busy) return;
  setDistance(3);
  $('noise').value = button.dataset.noise;
  $('noise').dispatchEvent(new Event('input'));
  $('profile').value = 'uniform';
  $('basis').value = 'x';
  $('seed').value = button.dataset.seed;
  simulate();
}
function renderComparison(shot, params) {
  $('replay-status').textContent = `Seed ${shot.seed} · d${params.distance} ${params.profile} ${params.basis.toUpperCase()} · p = ${params.noise} · Simulated truth ${safeText(shot.predictions?.actual)}`;
  document.querySelectorAll('[data-result]').forEach(row => {
    const decoder = row.dataset.result;
    const parity = shot.certificate?.[decoder];
    const success = shot.success?.[decoder];
    row.cells[1].textContent = parity === true ? 'Valid' : parity === false ? 'Invalid' : '—';
    row.cells[2].textContent = safeText(shot.predictions?.[decoder]);
    row.cells[3].textContent = success === true ? 'Matches' : success === false ? 'Wrong' : 'Unavailable';
    row.cells[3].classList.toggle('wrong-result', success === false);
  });
  replayButtons.forEach(button => {
    const selected = params.distance === 3 && params.profile === 'uniform' && params.basis === 'x'
      && params.noise === Number(button.dataset.noise) && params.seed === Number(button.dataset.seed);
    button.setAttribute('aria-pressed', selected);
  });
}
replayButtons.forEach(button => button.addEventListener('click', () => loadReplay(button)));
function updateDownload() {
  const shot = state.shot;
  const save = $('save-shot');
  save.disabled = state.busy || !shot || !state.version;
  save.textContent = shot ? `Save shot · seed ${shot.seed}` : 'Save displayed shot';
  if (state.busy || !shot) return;
  const params = controlsPayload();
  const changed = Object.keys(params).some(key => params[key] !== shot[key]) || !$('seed').value;
  $('save-note').textContent = !state.version ? 'Reload to identify the local software before saving.'
    : changed ? 'Settings changed. Saving keeps the displayed shot. Simulate to apply your edits.'
    : 'JSON includes the full detector history, corrections and recorded model identity.';
}

function saveShot() {
  if (!state.shot || state.busy || !state.version) return;
  const record = {schema:'qubitguard.shot/v1', software_version:state.version, shot:state.shot};
  const blob = new Blob([JSON.stringify(record, null, 2) + '\n'], {type:'application/json'});
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = `qubitguard-d${record.shot.distance}-${record.shot.basis}-seed${record.shot.seed}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// Validate every collection used by the graph, table and download before changing
// the last displayed result. A successful HTTP status can still carry a partial body.
function checkDisplayShot(shot) {
  const requirePart = (part, ok) => {
    if (!ok) throw new Error(`Incomplete simulator response (${part}). Try simulating again.`);
  };
  const point = q => q && Number.isSafeInteger(q.id) && Number.isFinite(q.x) && Number.isFinite(q.y);
  const {distance:d, qubits, detectors, injected_errors:faults, predictions, model, provenance} = shot;
  requirePart('qubits', shot.rounds === d && Array.isArray(qubits) && qubits.length === 2*d*d-1
    && qubits.every(q => point(q) && ['data','ancilla'].includes(q.role)));
  requirePart('detectors', Array.isArray(detectors) && detectors.length === d*(d*d-1)
    && detectors.every((q,i) => point(q) && q.id === i && typeof q.event === 'boolean'
      && Number.isInteger(q.t) && q.t >= 0 && q.t <= d));
  requirePart('mechanisms', Array.isArray(faults) && faults.every(f => f && Array.isArray(f.qubits)
    && Array.isArray(f.detectors) && [0,1].includes(f.logical)));
  requirePart('provenance', provenance?.stim_version && provenance.circuit_sha256 && shot.trace_note);
  requirePart('model', model?.supported === (shot.basis === 'x') && [0,1].includes(predictions?.actual));
  if (model.supported) {
    requirePart('residual decision', Number.isSafeInteger(model.seed) && Number.isFinite(model.threshold)
      && Number.isFinite(predictions.neural_probability) && [0,1].includes(predictions.logical_toggle));
  }
  const names = ['standard','correlated','neural'];
  requirePart('corrections', shot.corrections && Object.keys(shot.corrections).length === names.length);
  const detector = id => Number.isInteger(id) && id >= 0 && id < detectors.length;
  for (const name of names) {
    const edges = shot.corrections[name];
    const active = name !== 'neural' || model.supported;
    requirePart(name, Array.isArray(edges) && edges.every(e => e && detector(e.a)
      && (e.b === null || detector(e.b)) && [0,1].includes(e.logical)));
    requirePart(name, active
      ? [0,1].includes(predictions[name]) && typeof shot.success?.[name] === 'boolean'
        && typeof shot.certificate?.[name] === 'boolean'
      : !edges.length && predictions[name] === null && shot.success?.[name] === null
        && shot.certificate?.[name] === null);
  }
}

function showShot(shot) {
  checkDisplayShot(shot);
  state.shot = shot;
  renderComparison(shot, shot);
  state.round = timelineBounds(shot);
  $('round').max = state.round;
  $('round').value = state.round;
  for (const id of ['round','play','step']) $(id).disabled = false;
  $('graph-empty').hidden = true;
  $('qubit-count').textContent = shot.qubits.filter(q => q.role === 'data').length;
  $('round-count').textContent = shot.rounds;
  $('shot-label').textContent = `SEED / ${shot.seed}`;
  $('graph-dimensions').textContent = `d = ${shot.distance} · r = ${shot.rounds}`;
  $('round-ticks').replaceChildren(...Array.from({length:state.round+1}, (_,i) => {
    const tick = document.createElement('span');
    tick.textContent = i;
    return tick;
  }));
  $('connection').className = 'connection ready';
  $('connection').textContent = '● STIM SIMULATOR CONNECTED';
  $('trace-note').textContent = shot.trace_note;
  const faults = shot.injected_errors;
  $('fault-details').textContent = faults.length ? faults.map((f,i) =>
    `${i+1}. ${f.gate} ${JSON.stringify(f.paulis)}\n   qubits: ${JSON.stringify(f.qubits)} · tick: ${safeText(f.tick)} · instruction: ${f.instruction}`
  ).join('\n\n') : 'No sampled fault locations returned for this shot. An empty trace cannot establish that no physical fault occurred.';
  $('model-details').textContent = JSON.stringify({model:shot.model, certificate:shot.certificate,
    logical_toggle:shot.predictions.logical_toggle, latency_us:shot.latency_us, provenance:shot.provenance}, null, 2);
  render();
}

async function simulate() {
  if (state.busy) return;
  const params = controlsPayload();
  if (!$('seed').value || !Number.isSafeInteger(params.seed) || params.seed < 0) {
    $('shot-error').hidden = false;
    $('shot-error').textContent = 'Enter a whole-number seed between 0 and 9007199254740991.';
    return;
  }
  stopPlayback();
  state.busy = true;
  updateDownload();
  $('replay-error').hidden = true;
  replayButtons.forEach(button => button.setAttribute('aria-disabled','true'));
  $('simulate').disabled = true;
  $('simulate').textContent = 'Simulating…';
  $('shot-error').hidden = true;
  $('connection').textContent = 'RUNNING STIM + DECODERS';
  try {
    const shot = await jsonRequest('/api/simulate', {method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify(params)});
    if (Object.keys(params).some(key => params[key] !== shot[key])) {
      throw new Error('Simulator response settings differ from the requested circuit.');
    }
    showShot(shot);
  } catch (err) {
    $('shot-error').hidden = false;
    $('shot-error').textContent = err.message;
    $('connection').className = 'connection error';
    $('connection').textContent = 'SIMULATION UNAVAILABLE';
    $('replay-error').hidden = false;
    $('replay-error').textContent = state.shot ? 'Replay failed. The table and download still use the previous shot.'
      : 'Replay failed. Check the circuit settings and local simulator, then try again.';
    if (!state.shot) {
      $('graph-empty').hidden = false;
      $('graph-empty').querySelector('strong').textContent = 'Simulator not available';
      $('graph-empty').querySelector('span:last-child').textContent = 'Check the local simulator and try again.';
    }
  } finally {
    state.busy = false;
    updateDownload();
    replayButtons.forEach(button => button.removeAttribute('aria-disabled'));
    $('simulate').disabled = false;
    $('simulate').innerHTML = 'Simulate & decode <span aria-hidden="true">↗</span>';
  }
}

$('save-shot').addEventListener('click', saveShot);
for (const id of ['noise','seed','basis','profile']) $(id).addEventListener('input', updateDownload);
function render(){if(!state.shot)return;$('round-label').textContent=`Round ${state.round} / ${timelineBounds(state.shot)}`;$('round').value=state.round;renderGraph();renderOutcomes();}
function renderGraph(){const shot=state.shot;if(!shot)return;const svg=$('lattice');svg.replaceChildren();const dets=shot.detectors||[],qs=shot.qubits||[];const all=[...dets,...qs];if(!all.length)return;const maxX=Math.max(2*shot.distance,...all.map(q=>Number(q.x)||0)),maxY=Math.max(2*shot.distance,...all.map(q=>Number(q.y)||0));const minX=Math.min(0,...all.map(q=>Number(q.x)||0)),minY=Math.min(0,...all.map(q=>Number(q.y)||0));const maxT=Math.max(1,timelineBounds(shot));const isSpace=state.view==='spacetime';const dim=Math.max(maxX-minX,maxY-minY,1);const scale=(isSpace?260:320)/dim;const baseX=isSpace?165:300,baseY=isSpace?310:240;const project=(x,y,t=0)=>{const xx=(Number(x)-(minX+maxX)/2)*scale,yy=(Number(y)-(minY+maxY)/2)*scale;return isSpace?{x:baseX+xx*.86+yy*.36+Number(t)/maxT*115,y:baseY+yy*.43-xx*.10-Number(t)/maxT*185}:{x:baseX+xx,y:baseY+yy};};const def=element('defs');let glow=element('filter',{id:'event-glow',x:'-100%',y:'-100%',width:'300%',height:'300%'});glow.append(element('feGaussianBlur',{stdDeviation:4}));def.append(glow);svg.append(def);const background=element('g');if(isSpace){for(let t=0;t<=maxT;t++){const c=[[minX,minY],[maxX,minY],[maxX,maxY],[minX,maxY]].map(([x,y])=>project(x,y,t));background.append(element('polygon',{points:c.map(p=>`${p.x},${p.y}`).join(' '),fill:t===state.round?'#9fca7f0b':'none',stroke:t===state.round?'#a4c58a45':'#709a7520','stroke-width':.7}));const p=project(maxX,minY,t);background.append(element('text',{x:p.x+13,y:p.y+2,fill:t===state.round?'#c6dfaa':'#58715f','font-family':'monospace','font-size':8},`t${t}`));}}else{qs.filter(q=>q.role==='ancilla').forEach(q=>{const nearby=qs.filter(a=>a.role==='data'&&Math.abs(a.x-q.x)<=1.01&&Math.abs(a.y-q.y)<=1.01);if(nearby.length>=2){const pts=nearby.map(a=>({...project(a.x,a.y),angle:Math.atan2(a.y-q.y,a.x-q.x)})).sort((a,b)=>a.angle-b.angle);background.append(element('polygon',{points:pts.map(p=>`${p.x},${p.y}`).join(' '),fill:(Math.round(q.x/2+q.y/2)%2)?'#6d9b7a08':'#8bbd7b0b',stroke:'#74977b1a','stroke-width':.6}));}});}svg.append(background);
const detectorMap=new Map(dets.map(d=>[Number(d.id),d]));const correctionGroup=element('g');let active=shot.corrections?.[state.decoder];if(!active&&state.decoder==='neural')active=shot.corrections?.standard;active=active||[];const color=state.decoder==='correlated'?'#74b4ee':state.decoder==='neural'?'#f0cd82':'#a8c59c';active.forEach(edge=>{let a=detectorMap.get(Number(edge.a));let b=edge.b===null||edge.b===undefined?null:detectorMap.get(Number(edge.b));if(!a&&b){a=b;b=null;}if(!a)return;const at=Number(a.t)||0,bt=b?Number(b.t)||0:at;if(Math.min(at,bt)>state.round)return;const p=project(a.x,a.y,isSpace?at:0);let q;if(b)q=project(b.x,b.y,isSpace?bt:0);else{const candidates=[{x:minX-0.7,y:a.y},{x:maxX+0.7,y:a.y},{x:a.x,y:minY-0.7},{x:a.x,y:maxY+0.7}];const nearest=candidates.reduce((a1,b1)=>Math.hypot(a1.x-a.x,a1.y-a.y)<Math.hypot(b1.x-a.x,b1.y-a.y)?a1:b1);q=project(nearest.x,nearest.y,isSpace?at:0);}const same=Math.abs(p.x-q.x)+Math.abs(p.y-q.y)<1;if(same){correctionGroup.append(element('circle',{cx:p.x,cy:p.y,r:10,fill:'none',stroke:color,'stroke-width':2,'stroke-dasharray':'3 3',opacity:at===state.round?.8:.25}));}else{correctionGroup.append(element('line',{x1:p.x,y1:p.y,x2:q.x,y2:q.y,stroke:color,'stroke-width':edge.logical?3:2.2,opacity:(Math.max(at,bt)===state.round||isSpace)?.85:.2,'stroke-dasharray':at!==bt?'4 3':'none',class:'correction-edge'}));if(!b)correctionGroup.append(element('path',{d:`M${q.x-3},${q.y-3}l6,6m0,-6l-6,6`,stroke:color,'stroke-width':1,opacity:.75}));}});svg.append(correctionGroup);
if(!isSpace){const faults=(shot.injected_errors||[]).flatMap(f=>(f.qubits||[]).map(q=>typeof q==='object'?q.id??q.qubit:q));const faultSet=new Set(faults.map(Number));const qubitGroup=element('g');qs.forEach(q=>{const p=project(q.x,q.y);let n;if(q.role==='data'){n=element('circle',{cx:p.x,cy:p.y,r:shot.distance===7?3.5:4.5,fill:'#d8e6cd',stroke:'#ffffff25','stroke-width':2,class:'qubit-hover'});}else{n=element('rect',{x:p.x-3,y:p.y-3,width:6,height:6,fill:'#142b22',stroke:'#78927d','stroke-width':1,transform:`rotate(45 ${p.x} ${p.y})`,class:'qubit-hover'});}n.append(element('title',{},`${q.role==='data'?'Data':'Check'} qubit ${q.id} · (${q.x}, ${q.y})`));qubitGroup.append(n);if(faultSet.has(Number(q.id))){qubitGroup.append(element('path',{d:`M${p.x-7},${p.y-7}l14,14m0,-14l-14,14`,stroke:'#e67b69','stroke-width':2,opacity:.8}));}});svg.append(qubitGroup);}
if(state.decoder==='neural'&&shot.predictions?.logical_toggle){const tag=element('g');tag.append(element('rect',{x:395,y:18,width:184,height:25,rx:3,fill:'#f0cd8214',stroke:'#f0cd8240','stroke-width':.7}));tag.append(element('text',{x:487,y:34,'text-anchor':'middle',fill:'#e9c77f','font-family':'monospace','font-size':8,'letter-spacing':.5},'LOGICAL FRAME TOGGLE = 1'));svg.append(tag);}const eventGroup=element('g');const visible=dets.filter(d=>isSpace?(Number(d.t)||0)<=state.round:(Number(d.t)||0)===state.round);visible.forEach(d=>{const p=project(d.x,d.y,isSpace?d.t:0),event=Boolean(d.event);if(isSpace&&!event){eventGroup.append(element('circle',{cx:p.x,cy:p.y,r:1.5,fill:'#678d6a',opacity:.32}));return;}if(event){eventGroup.append(element('circle',{cx:p.x,cy:p.y,r:14,fill:'#e67b69',opacity:.15,filter:'url(#event-glow)'}));eventGroup.append(element('circle',{cx:p.x,cy:p.y,r:11,fill:'none',stroke:'#e67b69','stroke-width':1,opacity:.45,class:'event-pulse'}));const n=element('circle',{cx:p.x,cy:p.y,r:5,fill:'#e89a86',stroke:'#f8b4a1','stroke-width':1,class:'detector-event'});n.append(element('title',{},`Detector ${d.id} fired · (${d.x}, ${d.y}), t = ${d.t}`));n.addEventListener('mouseenter',()=>{const tip=$('node-tooltip');tip.textContent=`DETECTOR ${d.id} · (${d.x}, ${d.y}) · ROUND ${d.t} · EVENT = 1`;tip.hidden=false;});n.addEventListener('mouseleave',()=>{$('node-tooltip').hidden=true;});eventGroup.append(n);}else if(!isSpace){eventGroup.append(element('circle',{cx:p.x,cy:p.y,r:2.5,fill:'#56745a',opacity:.5}));}});svg.append(eventGroup);const eventCount=visible.filter(d=>d.event).length;$('graph-scale').textContent=`${isSpace?'SPACE × TIME':'TOP-DOWN / SPACE'} · ${eventCount} EVENT${eventCount===1?'':'S'}`;svg.setAttribute('aria-label',`${shot.distance} distance surface code, detector round ${state.round}, ${eventCount} visible detector events. Displaying ${decoderName(state.decoder)} correction edges.`);}
function renderOutcomes(){const s=state.shot,p=s.predictions||{},ok=s.success||{},cert=s.certificate||{};['neural','correlated','standard'].forEach(k=>{const n=$('status-'+k);n.textContent=ok[k]===true?'✓':ok[k]===false?'×':'—';n.className='decoder-status '+(ok[k]===true?'pass':ok[k]===false?'fail':'');});const supported=s.model?.supported!==false;const activeAvailable=state.decoder!=='neural'||(supported&&p.neural!==null&&p.neural!==undefined);const success=ok[state.decoder];$('outcome').className='outcome '+(!activeAvailable?'pending':success===true?'passed':success===false?'failed':'pending');$('outcome-title').textContent=!activeAvailable?'Outside trained scope':success===true?'Logical state recovered':success===false?'Logical failure':'Outcome unavailable';$('outcome-copy').textContent=!activeAvailable?'This circuit is outside the loaded checkpoint’s supported conditions. Inspect matching results or choose a supported model setting.':success===true?'The predicted observable agrees with the hidden simulator truth for this shot.':success===false?'The correction leaves the wrong logical state for this shot. Compare another decoder or inspect its history.':'The simulator has not returned a scored result.';$('actual-value').textContent=logical(p.actual);$('prediction-value').textContent=activeAvailable?logical(p[state.decoder]):'Unavailable';$('toggle-value').textContent=state.decoder==='neural'&&activeAvailable?safeText(p.logical_toggle):'—';const certificate=cert[state.decoder];$('certificate-value').textContent=certificate===true?'Consistent':certificate===false?'FAILED':'Not returned';const latency=state.decoder==='neural'?s.latency_us?.neural_total:s.latency_us?.[state.decoder];$('latency-value').textContent=latency!==null&&latency!==undefined&&Number.isFinite(Number(latency))?Number(latency).toFixed(1)+' µs':'—';const probability=Number(p.neural_probability);const hasP=p.neural_probability!==null&&p.neural_probability!==undefined&&Number.isFinite(probability);$('probability-value').textContent=hasP?percentage(probability,1):'—';$('probability-fill').style.width=hasP?Math.max(0,Math.min(100,probability*100))+'%':'0';const model=s.model||{};$('model-note').textContent=model.name?`${model.name}${model.parameters?' · '+Number(model.parameters).toLocaleString()+' parameters':''}. ${supported?'Class-weighted residual score; not a calibrated probability.'+(model.out_of_distribution?' Outside training noise conditions.':''):'No supported checkpoint for these settings.'}`:'No trained checkpoint metadata returned.';}
function rowDecoder(row){return row.decoder||row.method||'unknown';}
function normalizedRows(data){if(Array.isArray(data))return data;if(Array.isArray(data.rows))return data.rows;if(Array.isArray(data.results))return data.results;return [];}
// The joint counts distinguish the effect of switching decoders from a difference of marginal rates.
function pairedCounts(rows, comparisons, distance, profile, noise) {
  const matches = row => row.distance === distance && row.noise === noise && row.profile === profile;
  const decoder = `d${distance}_residual_s17`;
  const [pair, ...duplicates] = comparisons.filter(c => matches(c) && c.decoder === decoder && c.baseline === 'correlated');
  if (!pair || duplicates.length) return null;
  const [a, b] = [decoder, 'correlated'].map(name => {
    const relevant = rows.filter(r => matches(r) && r.decoder === name && r.n === pair.n);
    return relevant.length === 1 ? relevant[0] : null;
  });
  if (!a || !b || !a.dataset_sha256 || a.dataset_sha256 !== b.dataset_sha256) return null;
  const {n, wins, losses, delta_ci_low: low, delta_ci_high: high} = pair;
  const wrong = a.errors - losses;
  const correct = n - wins - losses - wrong;
  if (!n || ![n, wins, losses, wrong, correct, a.errors, b.errors].every(x => Number.isSafeInteger(x) && x >= 0)
      || wrong !== b.errors - wins || ![low,high,pair.delta_ler].every(Number.isFinite)
      || low > pair.delta_ler || high < pair.delta_ler || pair.delta_ler !== (losses-wins)/n) return null;
  return {n, correct, wins, losses, wrong, low, high};
}

function drawPairs() {
  const distance = Number($('benchmark-distance').value);
  const profile = $('benchmark-profile').value;
  const noise = Number($('pair-noise').value);
  const counts = pairedCounts(state.rows, state.pairs, distance, profile, noise);
  $('pair-counts').hidden = !counts;
  if (!counts) {
    $('pair-summary').textContent = 'No consistent shared-shot comparison for this setting.';
    return;
  }
  for (const key of ['correct', 'wins', 'losses', 'wrong']) {
    $('pair-' + key).textContent = counts[key].toLocaleString();
  }
  const points = rate => (100 * rate).toFixed(3);
  $('pair-summary').textContent = `${counts.n.toLocaleString()} shared test shots. Hybrid minus correlated failure rate ` +
    `${points((counts.losses-counts.wins)/counts.n)} percentage points. Conservative paired 95% interval ` +
    `${points(counts.low)} to ${points(counts.high)} points.`;
}
$('pair-noise').addEventListener('change', drawPairs);
function drawResults(){drawPairs();const distance=Number($('benchmark-distance').value),profile=$('benchmark-profile').value;const showAll=$('show-ablations')?.checked;const rows=state.rows.filter(r=>Number(r.distance)===distance&&(!r.profile||r.profile===profile)&&(showAll||['standard','correlated',`d${distance}_residual_s17`].includes(rowDecoder(r)))).sort((a,b)=>Number(a.noise)-Number(b.noise)||String(rowDecoder(a)).localeCompare(rowDecoder(b)));const body=$('results-body');body.replaceChildren();if(!rows.length){$('benchmark-empty').hidden=false;$('benchmark-empty').textContent='No measured results for this selection. Run the evaluation pipeline to populate this view.';$('benchmark-chart').hidden=true;$('benchmark-legend').replaceChildren();return;}$('benchmark-empty').hidden=true;$('benchmark-chart').hidden=false;rows.forEach(r=>{const tr=document.createElement('tr');const vals=[decoderName(rowDecoder(r)),percentage(r.noise,2),`${Number(r.errors).toLocaleString()} / ${Number(r.n||r.shots).toLocaleString()}`,percentage(r.ler,3),`${percentage(r.ci_low,3)} – ${percentage(r.ci_high,3)}`,r.latency_us!==null&&r.latency_us!==undefined&&Number.isFinite(Number(r.latency_us))?Number(r.latency_us).toFixed(2)+' µs':'See report'];vals.forEach(x=>{const td=document.createElement('td');td.textContent=x;tr.append(td);});body.append(tr);});const names=[...new Set(rows.map(rowDecoder))];const colors={...palette};const extras=['#b47768','#9d8bad','#819d9f','#b1a363'];names.forEach((name,i)=>{if(!colors[name])colors[name]=extras[i%extras.length];});const legend=$('benchmark-legend');legend.replaceChildren(...names.map(name=>{const n=document.createElement('span'),i=document.createElement('i');i.style.background=colors[name];n.append(i,document.createTextNode(decoderName(name)));return n;}));const w=1000,h=300,left=75,right=28,top=15,bottom=48;const xs=rows.map(r=>Number(r.noise));let xmin=Math.min(...xs),xmax=Math.max(...xs);if(xmin===xmax){xmin*=.8;xmax*=1.2;}const ys=rows.flatMap(r=>[Number(r.ci_low)||Number(r.ler),Number(r.ci_high)||Number(r.ler)]).filter(y=>y>0);const ymin=Math.max(1e-6,10**Math.floor(Math.log10(Math.min(...ys,.001))));const ymax=Math.min(1,Math.max(.1,10**Math.ceil(Math.log10(Math.max(...ys,.01)))));const X=x=>left+(x-xmin)/(xmax-xmin)*(w-left-right);const Y=y=>top+(Math.log10(ymax)-Math.log10(Math.max(ymin,y)))/(Math.log10(ymax)-Math.log10(ymin))*(h-top-bottom);const svg=element('svg',{viewBox:`0 0 ${w} ${h}`,role:'img','aria-label':`Logical error rates and 95 percent confidence intervals at distance ${distance}, ${profile} noise. Full numerical results appear in the table.`});for(let power=Math.log10(ymin);power<=Math.log10(ymax)+.1;power++){const value=10**power;svg.append(element('line',{x1:left,y1:Y(value),x2:w-right,y2:Y(value),stroke:'#e7ecdf','stroke-width':1}));svg.append(element('text',{x:left-12,y:Y(value)+3,'text-anchor':'end',fill:'#8c9980','font-family':'monospace','font-size':10},percentage(value,value<.01?2:1)));}const ticks=[...new Set(xs)].sort((a,b)=>a-b);ticks.forEach(value=>{svg.append(element('line',{x1:X(value),y1:top,x2:X(value),y2:h-bottom,stroke:'#f0f3eb','stroke-width':1}));svg.append(element('text',{x:X(value),y:h-bottom+22,'text-anchor':'middle',fill:'#8c9980','font-family':'monospace','font-size':10},percentage(value,2)));});svg.append(element('text',{x:(left+w-right)/2,y:h-3,'text-anchor':'middle',fill:'#8c9980','font-family':'monospace','font-size':10},'CIRCUIT NOISE PROBABILITY'));svg.append(element('text',{x:14,y:h/2,transform:`rotate(-90 14 ${h/2})`,'text-anchor':'middle',fill:'#8c9980','font-family':'monospace','font-size':10},'LOGICAL ERROR RATE · LOG SCALE'));names.forEach(name=>{const group=rows.filter(r=>rowDecoder(r)===name);svg.append(element('polyline',{points:group.filter(r=>Number(r.errors)>0).map(r=>`${X(Number(r.noise))},${Y(Number(r.ler))}`).join(' '),fill:'none',stroke:colors[name],'stroke-width':1.7}));group.forEach(r=>{const x=X(Number(r.noise));if(Number(r.errors)===0){const yy=Y(Number(r.ci_high));const marker=element('path',{d:`M${x-4},${yy-3}L${x+4},${yy-3}L${x},${yy+4}Z`,fill:colors[name]});marker.append(element('title',{},`${decoderName(name)} · zero failures in ${r.n} shots · triangle at 95% upper bound ${r.ci_high}`));svg.append(marker);return;}const lo=Y(Number(r.ci_low)||ymin),hi=Y(Number(r.ci_high)||Number(r.ler)),y=Y(Number(r.ler));svg.append(element('line',{x1:x,y1:lo,x2:x,y2:hi,stroke:colors[name],'stroke-width':1}));svg.append(element('line',{x1:x-3,y1:lo,x2:x+3,y2:lo,stroke:colors[name],'stroke-width':1}));svg.append(element('line',{x1:x-3,y1:hi,x2:x+3,y2:hi,stroke:colors[name],'stroke-width':1}));const dot=element('circle',{cx:x,cy:y,r:3,fill:'#fff',stroke:colors[name],'stroke-width':1.5});dot.append(element('title',{},`${decoderName(name)} · p=${r.noise} · LER=${r.ler} · ${r.errors}/${r.n||r.shots}`));svg.append(dot);});});$('benchmark-chart').replaceChildren(svg);}
async function loadResults(){try{const data=await jsonRequest('/api/results');state.rows=normalizedRows(data);state.pairs=Array.isArray(data.comparisons)?data.comparisons:[];drawResults();}catch(err){$('pair-summary').textContent='Paired results unavailable.';$('pair-counts').hidden=true;$('benchmark-empty').textContent='Measured artifacts are not available yet. The live simulator remains usable. Run the benchmark command documented in the repository.';$('benchmark-empty').hidden=false;}}
$('noise').addEventListener('input',()=>{$('noise-value').textContent=percentage($('noise').value,2);});document.querySelectorAll('[data-distance]').forEach(button=>button.addEventListener('click',()=>setDistance(button.dataset.distance)));$('random-seed').addEventListener('click',()=>{$('seed').value=crypto.getRandomValues(new Uint32Array(1))[0];updateDownload();});$('simulate').addEventListener('click',simulate);$('seed').addEventListener('keydown',e=>{if(e.key==='Enter')simulate();});document.querySelectorAll('[data-decoder]').forEach(btn=>btn.addEventListener('click',()=>{state.decoder=btn.dataset.decoder;document.querySelectorAll('[data-decoder]').forEach(x=>{const a=x===btn;x.classList.toggle('active',a);x.setAttribute('aria-pressed',a);});render();}));[['lattice-view','lattice'],['spacetime-view','spacetime']].forEach(([id,view])=>$(id).addEventListener('click',()=>{state.view=view;['lattice-view','spacetime-view'].forEach(x=>{$(x).classList.toggle('active',x===id);$(x).setAttribute('aria-pressed',x===id);});renderGraph();}));$('round').addEventListener('input',()=>{stopPlayback();state.round=Number($('round').value);render();});$('step').addEventListener('click',()=>{stopPlayback();state.round=(state.round+1)%(timelineBounds(state.shot)+1);render();});$('play').addEventListener('click',()=>{if(state.playing){stopPlayback();return;}state.playing=true;$('play').textContent='Ⅱ';$('play').setAttribute('aria-label','Pause syndrome history');if(state.round>=timelineBounds(state.shot))state.round=0;render();state.timer=setInterval(()=>{state.round++;if(state.round>timelineBounds(state.shot)){stopPlayback();state.round=timelineBounds(state.shot);}render();},850);});$('details-toggle').addEventListener('click',()=>{const expanded=$('details-toggle').getAttribute('aria-expanded')==='true';$('details-toggle').setAttribute('aria-expanded',!expanded);$('trace-details').hidden=expanded;$('details-toggle').querySelector('span').textContent=expanded?'+':'−';});$('benchmark-distance').addEventListener('change',drawResults);$('benchmark-profile').addEventListener('change',drawResults);$('show-ablations')?.addEventListener('change',drawResults);document.addEventListener('visibilitychange',()=>{if(document.hidden)stopPlayback();});
(async()=>{try{const meta=await jsonRequest('/api/meta');state.version=meta.version;$('software-version').textContent=`LOCAL / ${meta.version}`;$('connection').className='connection ready';$('connection').textContent='● STIM SIMULATOR CONNECTED';}catch{}await simulate();})();loadResults();
