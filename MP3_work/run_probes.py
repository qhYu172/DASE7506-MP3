import json, os, subprocess, sys, time
from pathlib import Path
root = Path(__file__).resolve().parent
env = dict(os.environ, PYTHONUTF8='1', PYTHONPATH=str(root/'submission'))
results = []
for name, selection, split in [('P1','first','validation'), ('P2','consensus','train'), ('P2','consensus','validation')]:
    config=root/'submission'/f'{name}.json'
    config.write_text(json.dumps({'selection':selection}))
    prefix=root/'outputs'/f'{name}-{split}'
    cmds=[['predict','--split',split,'--method',str(root/'submission/probe.py'),'--checkpoint',str(config),'--output',str(prefix)+'.json'],
          ['score','--split',split,'--predictions',str(prefix)+'.json','--output',str(prefix)+'-score.json']]
    for cmd in cmds:
        p=subprocess.run([sys.executable,'-m','mp3_sql.'+cmd[0],*cmd[1:]],cwd=root/'official/MP3_SQL_student_package',env=env,capture_output=True,text=True,encoding='utf-8')
        with open(str(prefix)+'.log','a',encoding='utf-8') as f: f.write(json.dumps(cmd)+'\n'+p.stdout+p.stderr)
        if p.returncode: raise RuntimeError(p.stderr)
    score=json.loads(Path(str(prefix)+'-score.json').read_text())
    row={k:score[k] for k in ['correct','n','accuracy','mean_tool_calls','scoring_seconds']}
    row.update(name=name,split=split)
    results.append(row)
    (root/'outputs/probe_summary.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(row),flush=True)
