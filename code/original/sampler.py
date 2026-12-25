# sampler.py — run one frozen shard of host.llm requests, resumable.
# Usage inside the python kernel (host must be available):
#   SHARD='path/to/shard.jsonl'; OUT='shard_out.jsonl'; exec(open('sampler.py').read())
import json, os, time
def _load(p):
    with open(p, encoding='utf8') as f: return [json.loads(l) for l in f if l.strip()]
reqs = _load(SHARD)
done = set()
if os.path.exists(OUT):
    for r in _load(OUT):
        if r.get('ok'): done.add(r['id'])
todo = [r for r in reqs if r['id'] not in done]
print(f'shard {SHARD}: {len(reqs)} requests, {len(done)} done, {len(todo)} to run')
CH = 48
n_ok = n_err = 0; ceiling = False
for i in range(0, len(todo), CH):
    chunk = todo[i:i+CH]
    calls = []
    for r in chunk:
        q = {k: r[k] for k in ('prompt','model','max_tokens','tools','tool_choice','thinking','temperature','system') if k in r}
        calls.append(q)
    for attempt in range(3):
        try:
            outs = host.llm(calls, max_concurrency=16); break
        except RuntimeError as e:
            msg = str(e)
            if 'ceiling' in msg.lower() or 'token' in msg.lower() and 'limit' in msg.lower():
                print('TOKEN CEILING HIT:', msg[:300]); ceiling = True; outs = None; break
            print('batch error, retrying', msg[:200]); time.sleep(20); outs = None
    if ceiling or outs is None: break
    with open(OUT, 'a', encoding='utf8') as f:
        for r, o in zip(chunk, outs):
            rec = {'id': r['id'], 'model': r['model']}
            if 'error' in o:
                rec.update(ok=False, error=o['error'][:500]); n_err += 1
            else:
                tu = o.get('tool_use')
                rec.update(ok=tu is not None or bool(o.get('text')), tool_input=(tu or {}).get('input'), text=o.get('text'),
                           stop_reason=o.get('stop_reason'), usage=o.get('usage'))
                n_ok += 1
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    print(f'  {min(i+CH, len(todo))}/{len(todo)} processed (ok {n_ok}, err {n_err})')
final = {r['id'] for r in _load(OUT) if r.get('ok')} if os.path.exists(OUT) else set()
print('SUMMARY', json.dumps({'shard': SHARD, 'n_requests': len(reqs), 'n_ok_total': len(final & {r['id'] for r in reqs}), 'ceiling_hit': ceiling}))
