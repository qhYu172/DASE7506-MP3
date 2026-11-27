"""Run unchanged official entry points; keep aggregate and exact artifacts."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
OFFICIAL = ROOT / 'official/MP3_SQL_student_package'
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)
variants = {'B1': {'repairs': False, 'adaptive': False},
            'H': {'repairs': True, 'adaptive': True},
            'A1': {'repairs': False, 'adaptive': True},
            'A2': {'repairs': True, 'adaptive': False}}
records = []
for name, config in variants.items():
    path = ROOT / 'submission' / (name + '.json')
    path.write_text(json.dumps(config), encoding='utf-8')
    for split in (['train', 'validation'] if name == 'H' else ['validation']):
        prefix = OUT / f'{name}-{split}'
        start = time.perf_counter()
        commands = [
            [sys.executable, '-m', 'mp3_sql.predict', '--split', split, '--method',
             str(ROOT / 'submission/submission.py'), '--checkpoint', str(path),
             '--output', str(prefix)+'.json'],
            [sys.executable, '-m', 'mp3_sql.score', '--split', split, '--predictions',
             str(prefix)+'.json', '--output', str(prefix)+'-score.json']]
        for command in commands:
            result = subprocess.run(command, cwd=OFFICIAL, capture_output=True, text=True)
            with open(str(prefix)+'.log', 'a', encoding='utf-8') as f:
                f.write(json.dumps(command)+'\n'+result.stdout+result.stderr)
            if result.returncode:
                raise RuntimeError(result.stderr)
        score = json.loads(Path(str(prefix)+'-score.json').read_text())
        record = {k: score[k] for k in ('correct', 'n', 'accuracy', 'mean_tool_calls', 'scoring_seconds')}
        record.update(name=name, split=split, wall_seconds=time.perf_counter()-start)
        records.append(record)
        (OUT/'experiment_summary.json').write_text(json.dumps(records, indent=2))
        print(json.dumps(record), flush=True)
