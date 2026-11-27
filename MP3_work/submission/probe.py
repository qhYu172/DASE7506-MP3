"""Exploratory controller: inspect alternatives even when the draft passes."""
import json
from pathlib import Path
from collections import Counter
from submission import normalize, repairs


class Agent:
    def __init__(self, config):
        self.config = config

    def act(self, obs):
        history = obs['history']
        original = obs['issue_sql']
        if not history:
            return {'tool': 'check', 'sql': original}
        hints = [h for h in history if h['tool'] == 'repair_hint']
        if not hints and obs['remaining']:
            return {'tool': 'repair_hint'}
        raw = hints[0]['observation'] if hints else []
        votes = Counter(normalize(s) for s in raw if isinstance(s, str))
        checks = [h for h in history if h['tool'] == 'check']
        seen = {normalize(h['sql']) for h in checks}
        candidates = [s for s in votes if s and s not in seen]
        for h in checks:
            for s in repairs(h['sql'], obs['task']['question']):
                s = normalize(s)
                if s and s not in seen and s not in candidates:
                    candidates.append(s)
        if candidates and obs['remaining']:
            return {'tool': 'check', 'sql': candidates[0]}
        passed = [h for h in checks if h['observation'].get('matches_example')]
        if passed:
            if self.config.get('selection') == 'consensus':
                passed.sort(key=lambda h: votes[normalize(h['sql'])], reverse=True)
            return {'tool': 'submit', 'sql': passed[0]['sql']}
        executable = [h for h in checks if h['observation']['ok']]
        return {'tool': 'submit', 'sql': executable[0]['sql'] if executable else original}


def create_agent(checkpoint=None):
    return Agent(json.loads(Path(checkpoint).read_text(encoding='utf-8-sig')))
