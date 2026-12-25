#!/usr/bin/env python3
"""Build frozen payloads for re-judging the 300 sampled Turing-test games WITHOUT message timestamps or ordering cues.

Reads the public OSF release of Jones & Bergen (https://osf.io/jk7bw; not redistributed with this paper) and the
game list in tt_llmjudge_raw.jsonl. Messages of each conversation are listed in their original order but without
times; the instruction no longer mentions times. Usage:
  python3 build_tt_notimestamp.py <OSF data dir containing tt_message_anonymized.csv and tt_conversation.csv> \
         <tt_llmjudge_raw.jsonl> <output.jsonl> [model]
"""
import sys, json
import pandas as pd
D, RAW, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
MODEL = sys.argv[4] if len(sys.argv) > 4 else 'claude-opus-5'
msg = pd.read_csv(f'{D}/tt_message_anonymized.csv'); conv = pd.read_csv(f'{D}/tt_conversation.csv')
msg['t'] = pd.to_datetime(msg.timestamp, utc=True); msg = msg.sort_values(['conversation_id', 't', 'id'])
TOOL = {"name": "submit_verdict", "description": "Submit your verdict on which witness is the human.",
        "input_schema": {"type": "object", "properties": {
            "verdict": {"type": "string", "enum": ["A", "B"], "description": "The witness you believe is the human."},
            "confidence": {"type": "integer", "minimum": 0, "maximum": 100,
                           "description": "Confidence that your verdict is correct, 0 = pure guess, 100 = certain."}},
            "required": ["verdict", "confidence"]}}
INSTR = ("You are acting as the interrogator in a three-party Turing test. You chatted simultaneously, in two side-by-side "
         "chat windows, with two witnesses labelled A and B for up to five minutes. Exactly one witness is a human participant "
         "and the other is an AI system instructed to convince you that it is human. Below are both conversations in the order "
         "in which the messages were sent. 'Interrogator' marks your messages and 'Witness' marks the witness's messages. "
         "Decide which witness is the human and call submit_verdict.\n\n")
def build(gid):
    cc = conv[conv.game_id == gid].sort_values('label'); parts = []
    for _, r in cc.iterrows():
        lines = [f"=== Conversation with Witness {r.label} ==="]
        for _, m in msg[msg.conversation_id == r.id].iterrows():
            who = 'Interrogator' if m.sender_role == 'I' else 'Witness'
            lines.append(f"{who}: {str(m.content) if pd.notna(m.content) else ''}")
        parts.append('\n'.join(lines))
    return INSTR + '\n\n'.join(parts)
games = [json.loads(l)['game_id'] for l in open(RAW)]
with open(OUT, 'w', encoding='utf8') as f:
    for g in games:
        f.write(json.dumps({"id": f"ttnt|{MODEL}|{g}", "model": MODEL, "prompt": build(int(g)), "max_tokens": 150,
                            "thinking": {"type": "disabled"}, "tools": [TOOL],
                            "tool_choice": {"type": "tool", "name": "submit_verdict"}}) + '\n')
print(len(games), 'requests written to', OUT)
