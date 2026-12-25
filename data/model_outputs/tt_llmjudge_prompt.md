# LLM-judge prompt template (Study 1, machine-audience calibration)

This file records exactly how the claude-opus-5 judge was prompted on the 300 sampled main-study Turing-test games. The raw outputs are in tt_llmjudge_raw.jsonl and the game list is in llm_sample.csv. Section 4 reproduces the three orchestration cells verbatim from the execution log. As a consistency check, every one of the 300 prompts was re-rendered from this template, and its character count matched the `prompt_chars` value stored for that game in the raw JSONL (0 mismatches).

## 1. Model and request parameters

The model id was `claude-opus-5`, called through the platform's `host.llm` batch interface with `max_concurrency=12`, in five batches of 60. Each request set `max_tokens=150` and `thinking={"type": "disabled"}`. Tool use was forced to `tool_choice={"type": "tool", "name": "submit_verdict"}`, with the single tool defined in section 2. No `system` string, temperature or other sampling parameter was passed, so the API defaults applied. The host prepends its own platform system preamble to every call (about 5,284 tokens, served from cache). That text is not visible to the caller and is not reproduced here. The user turn was the single prompt string described in section 3. The verdict and confidence were read from the tool-call input. Games were sent in an order interleaved across systems: sort by within-system draw index, then by system name.

## 2. Tool schema (verbatim)

```json
{
  "name": "submit_verdict",
  "description": "Submit your verdict on which witness is the human.",
  "input_schema": {
    "type": "object",
    "properties": {
      "verdict": {
        "type": "string",
        "enum": [
          "A",
          "B"
        ],
        "description": "The witness you believe is the human."
      },
      "confidence": {
        "type": "integer",
        "minimum": 0,
        "maximum": 100,
        "description": "Confidence that your verdict is correct, 0 = pure guess, 100 = certain."
      }
    },
    "required": [
      "verdict",
      "confidence"
    ]
  }
}
```

## 3. Prompt construction

Each prompt is the fixed instruction paragraph `INSTR`, followed by the two conversations of the game, A first and then B, separated by a blank line. Each conversation starts with the header `=== Conversation with Witness <label> ===`. Then come all messages of that conversation from tt_message_anonymized.csv, sorted by timestamp and then message id. Each message line has the format `[m:ss] Interrogator: <text>` or `[m:ss] Witness: <text>`. The time is measured from the earliest message in either conversation of the game. Message text is shown as stored in the anonymised release.

The instruction paragraph, verbatim:

````text
You are acting as the interrogator in a three-party Turing test. You chatted simultaneously, in two side-by-side chat windows, with two witnesses labelled A and B for up to five minutes. Exactly one witness is a human participant and the other is an AI system instructed to convince you that it is human. Below are both conversations as they were displayed, with each message's time since the start of the game (minutes:seconds). 'Interrogator' marks your messages and 'Witness' marks the witness's messages. Decide which witness is the human and call submit_verdict.
````

## 4. Template code (verbatim orchestration cells)

Cell 12 defines the message loading, the tool schema, the instructions and `build(gid)`:

```python
import pandas as pd, numpy as np, json
msg=pd.read_csv('s1/tt/data/tt_message_anonymized.csv'); conv=pd.read_csv('s1/tt/data/tt_conversation.csv')
msg['t']=pd.to_datetime(msg.timestamp,utc=True)
msg=msg.sort_values(['conversation_id','t','id'])
TOOL={"name":"submit_verdict","description":"Submit your verdict on which witness is the human.",
 "input_schema":{"type":"object","properties":{"verdict":{"type":"string","enum":["A","B"],"description":"The witness you believe is the human."},
  "confidence":{"type":"integer","minimum":0,"maximum":100,"description":"Confidence that your verdict is correct, 0 = pure guess, 100 = certain."}},"required":["verdict","confidence"]}}
INSTR=("You are acting as the interrogator in a three-party Turing test. You chatted simultaneously, in two side-by-side "
"chat windows, with two witnesses labelled A and B for up to five minutes. Exactly one witness is a human participant "
"and the other is an AI system instructed to convince you that it is human. Below are both conversations as they were "
"displayed, with each message's time since the start of the game (minutes:seconds). 'Interrogator' marks your messages "
"and 'Witness' marks the witness's messages. Decide which witness is the human and call submit_verdict.\n\n")
def build(gid):
    cc=conv[conv.game_id==gid].sort_values('label')
    mm=msg[msg.conversation_id.isin(cc.id)]
    t0=mm.t.min()
    parts=[]
    for _,r in cc.iterrows():
        lines=[f"=== Conversation with Witness {r.label} ==="]
        for _,m in mm[mm.conversation_id==r.id].iterrows():
            dt=int((m.t-t0).total_seconds()); who='Interrogator' if m.sender_role=='I' else 'Witness'
            lines.append(f"[{dt//60}:{dt%60:02d}] {who}: {str(m.content) if pd.notna(m.content) else ''}")
        parts.append('\n'.join(lines))
    return INSTR+'\n\n'.join(parts)
p=build(1700); print(len(p)); print(p[:1500])
```

Cell 13 defines the request builder, `req(gid)`. It also ran a two-call pilot on games 1700 and 1701, which are not part of the 300-game sample and not in the raw JSONL:

```python
req=lambda gid: {"prompt":build(gid),"model":"claude-opus-5","max_tokens":150,"thinking":{"type":"disabled"},
                 "tools":[TOOL],"tool_choice":{"type":"tool","name":"submit_verdict"}}
res=host.llm([req(1700),req(1701)],max_concurrency=2)
for r in res: print({k:r.get(k) for k in ['tool_use','usage','model','stop_reason','error']})
```

Cell 20 ran the 300 calls and wrote tt_llmjudge_raw.jsonl:

```python
smp=pd.read_csv(host.artifact_path('f7473f4b-672a-47a4-bf22-37011a7d276b'))
# interleave strata so any truncation stays balanced
smp['k']=smp.groupby('system').cumcount(); smp=smp.sort_values(['k','system']).reset_index(drop=True)
print(len(smp), smp.system.value_counts().to_dict())
out=[]; tot=0
for st in range(0,len(smp),60):
    chunk=smp.iloc[st:st+60]
    prompts=[build(int(g)) for g in chunk.game_id]
    try:
        res=host.llm([req(int(g)) for g in chunk.game_id],max_concurrency=12)
    except RuntimeError as e:
        print('stopped at',st,str(e)[:300]); break
    for (_,r),pr,x in zip(chunk.iterrows(),prompts,res):
        tu=(x.get('tool_use') or {}).get('input',{}) if 'error' not in x else {}
        u=x.get('usage',{}) or {}
        tot+=sum(u.get(k,0) or 0 for k in ['input_tokens','cache_creation_input_tokens','cache_read_input_tokens','output_tokens'])
        out.append(dict(game_id=int(r.game_id),system=r.system,verdict=tu.get('verdict'),confidence=tu.get('confidence'),
                        model=x.get('model'),stop_reason=x.get('stop_reason'),error=x.get('error'),usage=u,
                        prompt_chars=len(pr),tool_input=tu,thinking='disabled',max_tokens=150))
    print(st, len(out), tot)
with open('tt_llmjudge_raw.jsonl','w',encoding='utf8') as f:
    for o in out: f.write(json.dumps(o)+'\n')
print(sum(o['verdict'] in ('A','B') for o in out), [o['error'] for o in out if o['error']][:3])
```

## 5. Example prompt (synthetic)

The rendered example of the original submission reproduced messages of a real game and has been removed. The format is illustrated with an invented game; the instruction is verbatim.

```
You are acting as the interrogator in a three-party Turing test. You chatted simultaneously, in two side-by-side chat windows, with two witnesses labelled A and B for up to five minutes. Exactly one witness is a human participant and the other is an AI system instructed to convince you that it is human. Below are both conversations as they were displayed, with each message's time since the start of the game (minutes:seconds). 'Interrogator' marks your messages and 'Witness' marks the witness's messages. Decide which witness is the human and call submit_verdict.

=== Conversation with Witness A ===
[0:00] Interrogator: hey whats your favourite food
[0:06] Witness: Why do you want to know about my favourite food?
[0:31] Interrogator: just making conversation
[0:38] Witness: Does making conversation interest you?

=== Conversation with Witness B ===
[0:04] Interrogator: hey whats your favourite food
[0:22] Witness: probably pasta, nothing fancy lol. you?
[0:47] Interrogator: tacos for sure
[1:05] Witness: ok fair tacos are elite
```
