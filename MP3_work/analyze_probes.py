import json
from pathlib import Path
root=Path(__file__).resolve().parent/'outputs'
def read(name): return json.loads((root/name).read_text(encoding='utf-8'))
base=read('A2-validation-score.json')['per_question']
summary=[]
for name in ['A2','P1','P2']:
    score=read(f'{name}-validation-score.json')
    doc=read(f'{name}-validation.json')
    wins=sum(not a['passed'] and b['passed'] for a,b in zip(base,score['per_question']))
    losses=sum(a['passed'] and not b['passed'] for a,b in zip(base,score['per_question']))
    calls=sorted(p['tool_calls'] for p in doc['predictions'])
    summary.append(dict(name=name,correct=score['correct'],gains=wins,losses=losses,
        mean_calls=score['mean_tool_calls'],p95_calls=calls[113],max_calls=max(calls),
        seconds=doc['prediction_seconds']+score['scoring_seconds']))
(root/'probe_comparison.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
