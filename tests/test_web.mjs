import fs from 'node:fs';
import vm from 'node:vm';
import test from 'node:test';
import assert from 'node:assert/strict';

const file = name => fs.readFileSync(new URL('../'+name,import.meta.url),'utf8');
const source = file('web/app.js').split('(async()=>{try{const meta=')[0];
const selected = JSON.parse(file('docs/presentation/selected-toggle.json'));
const study = JSON.parse(file('artifacts/benchmark.json'));

function ui() {
  const nodes = new Map(), pending = [], saved = [];
  const element = () => ({
    handlers:{}, addEventListener(name, handler) { this.handlers[name]=handler; },
    setAttribute(){}, replaceChildren(){}, click() {}
  });
  function get(id) {
    if (!nodes.has(id)) nodes.set(id,element());
    return nodes.get(id);
  }
  for (const [key,value] of Object.entries(selected.shot)) get(key).value = String(value);
  const ctx = vm.createContext({
    document:{addEventListener(){},getElementById:get,querySelectorAll:()=>[],createElement:element},
    Blob, URL:{createObjectURL:blob=>saved.push(blob),revokeObjectURL:()=>{}},
    setTimeout:fn=>fn(), clearInterval(){},
    fetch:()=>new Promise(resolve=>pending.push((data,ok=true)=>resolve({ok,json:async()=>data})))
  });
  vm.runInContext(source,ctx);
  vm.runInContext("render=()=>{}; state.version='0.1.1.dev0'",ctx);
  return {get,ctx,pending,saved};
}

test('downloads use the displayed shot even after draft changes and a failed retry',async()=>{
  const {get,pending,saved} = ui();
  const first = get('simulate').handlers.click();
  get('seed').value='99';
  pending[0](selected.shot);
  await first;
  assert.match(get('save-note').textContent,/Settings changed/);
  assert.match(get('save-shot').textContent,/75/);
  const failed = get('simulate').handlers.click();
  assert.equal(get('save-shot').disabled,true);
  get('save-shot').handlers.click();
  assert.equal(saved.length,0);
  pending[1]({detail:'checkpoint mismatch'},false);
  await failed;
  assert.equal(get('save-shot').disabled,false);
  assert.match(get('shot-error').textContent,/checkpoint mismatch/);
  get('save-shot').handlers.click();
  assert.deepEqual(JSON.parse(await saved[0].text()),selected);
  get('seed').value='';
  await get('simulate').handlers.click();
  assert.equal(pending.length,2);
  assert.match(get('shot-error').textContent,/seed/);
});

test('all 42 shared-shot tables reconcile and contradictory pairs are withheld',()=>{
  const {ctx}=ui();
  const pairs=study.comparisons.filter(c=>c.decoder===`d${c.distance}_residual_s17` && c.baseline==='correlated');
  assert.equal(pairs.length,42);
  for (const p of pairs) {
    const cells=ctx.pairedCounts(study.rows,study.comparisons,p.distance,p.profile,p.noise);
    assert.equal(cells.correct+cells.wins+cells.losses+cells.wrong,p.n);
  }
  const nominal = comparisons=>ctx.pairedCounts(study.rows,comparisons,3,'uniform',.007);
  const result = nominal(pairs);
  assert.deepEqual([result.correct,result.wins,result.losses,result.wrong],[19212,82,83,623]);
  assert.equal(nominal([]),null);
  assert.equal(nominal(pairs.map(p=>({...p,wins:p.wins+1}))),null);
  assert.equal(nominal([...pairs,...pairs]),null);
});
