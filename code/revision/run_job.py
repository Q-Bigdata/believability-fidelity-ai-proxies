#!/usr/bin/env python3
"""Cross-family re-judging of the original Study 2 survey batches.

Sends each of the 680 frozen judging batches that Claude Opus 5 rated (data/frozen_requests/jd_0*.jsonl, model
claude-opus-5) unchanged to two judges from other developers: OpenAI GPT-6 Astra and Google Gemini 4 Carbon.
The prompt text and the forced tool (record_judgments: one integer 0-100 per profile) are translated to each
provider's function-calling format; reasoning is set to its lowest level (the Claude judges ran with thinking off).
Keys are read from OPENAI_API_KEY and GEMINI_API_KEY. Output: one JSONL line per request and model, appended, so an
interrupted run resumes where it stopped.
Usage: python3 run_job.py [--limit N] [--models gpt,gemini] [--workers 8]
"""
import os, sys, json, time, glob, argparse, threading, urllib.request, urllib.error, random
from concurrent.futures import ThreadPoolExecutor, as_completed
HERE=os.path.dirname(os.path.abspath(__file__))
REQ=os.environ.get('JD_DIR',os.path.join(HERE,'..','..','data','frozen_requests'))
OUT=os.path.join(HERE,'outputs'); os.makedirs(OUT,exist_ok=True)
MODELS={'gpt':'gpt-6-astra','gemini':'gemini-4-carbon'}
ap=argparse.ArgumentParser(); ap.add_argument('--limit',type=int,default=0); ap.add_argument('--models',default='gpt,gemini'); ap.add_argument('--workers',type=int,default=8)
a=ap.parse_args()
reqs=[json.loads(l) for f in sorted(glob.glob(os.path.join(REQ,'jd_0*.jsonl'))) for l in open(f) if '"claude-opus-5"' in l]
reqs=[r for r in reqs if r['model']=='claude-opus-5']
if a.limit: reqs=reqs[:a.limit]
def post(url,headers,body):
    data=json.dumps(body).encode()
    for k in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,data=data,headers={**headers,'Content-Type':'application/json'}),timeout=300) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            txt=e.read().decode()[:1000]
            if e.code in (429,500,502,503,504) and k<5: time.sleep(2**k*3+random.random()); continue
            return e.code, {'error':txt}
        except Exception as e:
            if k<5: time.sleep(2**k*3); continue
            return -1, {'error':repr(e)}
def schema(r):
    return r['tools'][0]['input_schema']
def call_gpt(r):
    t=r['tools'][0]
    body={'model':MODELS['gpt'],'input':[{'role':'user','content':r['prompt']}],
          'tools':[{'type':'function','name':t['name'],'description':t['description'],'parameters':schema(r),'strict':False}],
          'tool_choice':{'type':'function','name':t['name']},'reasoning':{'effort':'low'},'max_output_tokens':4000}
    s,j=post('https://api.openai.com/v1/responses',{'Authorization':'Bearer '+os.environ['OPENAI_API_KEY']},body)
    probs=None
    if s==200:
        for it in j.get('output',[]):
            if it.get('type')=='function_call':
                try: probs=json.loads(it['arguments']).get('probabilities')
                except Exception: pass
    return s,j,probs,(j.get('usage') if s==200 else None)
def gem_schema(sc):
    sc=json.loads(json.dumps(sc))
    def walk(o):
        if isinstance(o,dict):
            if o.get('type')=='integer':
                o.pop('minimum',None); o.pop('maximum',None)
            if o.get('type')=='array':
                for k in ('minItems','maxItems'):
                    if k in o: o[k]=str(o[k])
            for v in o.values(): walk(v)
    walk(sc); return sc
def call_gemini(r):
    t=r['tools'][0]
    body={'contents':[{'role':'user','parts':[{'text':r['prompt']}]}],
          'tools':[{'functionDeclarations':[{'name':t['name'],'description':t['description'],'parameters':gem_schema(schema(r))}]}],
          'toolConfig':{'functionCallingConfig':{'mode':'ANY','allowedFunctionNames':[t['name']]}},
          'generationConfig':{'maxOutputTokens':4000,'thinkingConfig':{'thinkingLevel':'low'}}}
    s,j=post(f"https://generativelanguage.googleapis.com/v1beta/models/{MODELS['gemini']}:generateContent",{'x-goog-api-key':os.environ['GEMINI_API_KEY']},body)
    probs=None
    if s==200:
        for c in j.get('candidates',[]):
            for p in c.get('content',{}).get('parts',[]):
                if 'functionCall' in p: probs=p['functionCall'].get('args',{}).get('probabilities')
    return s,j,probs,(j.get('usageMetadata') if s==200 else None)
FN={'gpt':call_gpt,'gemini':call_gemini}
lock=threading.Lock()
for key in a.models.split(','):
    path=os.path.join(OUT,f'jd_{MODELS[key]}.jsonl')
    done=set()
    if os.path.exists(path):
        for l in open(path):
            d=json.loads(l)
            if d.get('probabilities') is not None: done.add(d['id'])
    todo=[r for r in reqs if r['id'] not in done]
    print(f'{MODELS[key]}: {len(done)} done, {len(todo)} to send', flush=True)
    n_ok=n_bad=0
    def work(r):
        s,j,probs,usage=FN[key](r)
        n=r['prompt'].count('\nProfile ')
        valid=isinstance(probs,list) and len(probs)==n and all(isinstance(x,(int,float)) and 0<=x<=100 for x in probs)
        return dict(id=r['id'],judge=MODELS[key],status=s,probabilities=probs if valid else None,raw_probabilities=probs,usage=usage,
                    error=None if s==200 else j.get('error'),finish=(j.get('candidates',[{}])[0].get('finishReason') if key=='gemini' and s==200 else (j.get('status') if s==200 else None)))
    with ThreadPoolExecutor(a.workers) as ex, open(path,'a') as fo:
        for f in as_completed([ex.submit(work,r) for r in todo]):
            d=f.result()
            with lock: fo.write(json.dumps(d)+'\n'); fo.flush()
            if d['probabilities'] is not None: n_ok+=1
            else: n_bad+=1
            if (n_ok+n_bad)%50==0: print(f'  {MODELS[key]}: {n_ok} ok, {n_bad} failed', flush=True)
    print(f'{MODELS[key]} finished: {n_ok} ok, {n_bad} failed', flush=True)
