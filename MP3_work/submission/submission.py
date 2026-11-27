"""CPU repair controller. Only observations and the optional config are read."""
import json
import re
from pathlib import Path
import sqlglot
from sqlglot import exp


def normalize(sql):
    try:
        trees = sqlglot.parse(sql, read='sqlite')
        if len(trees) != 1 or not isinstance(trees[0], exp.Query):
            return None
        if any(isinstance(n, (exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop))
               for n in trees[0].walk()):
            return None
        result = trees[0].sql(dialect='sqlite')
        return result if len(result.encode()) <= 16000 else None
    except Exception:
        return None


def repairs(sql, question):
    """Small schema-independent edits, never copying public result constants."""
    try:
        tree = sqlglot.parse_one(sql, read='sqlite')
    except Exception:
        return []
    if not isinstance(tree, exp.Select):
        return []
    variants = []
    q = question.lower()
    if tree.args.get('distinct') or re.search(r'\b(unique|different|distinct|each)\b', q):
        new = tree.copy()
        new.set('distinct', None if tree.args.get('distinct') else exp.Distinct())
        variants.append(new.sql(dialect='sqlite'))
    for order in tree.find_all(exp.Ordered):
        if re.search(r'\b(highest|largest|most|lowest|smallest|least|descending|ascending)\b', q):
            new = tree.copy()
            target = list(new.find_all(exp.Ordered))[list(tree.find_all(exp.Ordered)).index(order)]
            target.set('desc', not bool(target.args.get('desc')))
            variants.append(new.sql(dialect='sqlite'))
    mapping = {exp.GT: exp.GTE, exp.GTE: exp.GT, exp.LT: exp.LTE, exp.LTE: exp.LT}
    if re.search(r'\b(at least|at most|more than|less than|older|younger|over|under)\b', q):
        for index, node in enumerate(tree.walk()):
            if type(node) in mapping:
                new = tree.copy()
                old = list(new.walk())[index]
                old.replace(mapping[type(node)](this=old.this.copy(), expression=old.expression.copy()))
                variants.append(new.sql(dialect='sqlite'))
    return variants


class Agent:
    def __init__(self, config):
        self.config = config

    def act(self, observation):
        history = observation['history']
        original = observation['issue_sql']
        question = observation['task']['question']
        if not history:
            return {'tool': 'check', 'sql': original}
        checks = [h for h in history if h['tool'] == 'check']
        passed = [h for h in checks if h['observation'].get('matches_example')]
        # Preserve a passing draft; no oracle information is available.
        if passed:
            return {'tool': 'submit', 'sql': passed[0]['sql']}
        hints = [h for h in history if h['tool'] == 'repair_hint']
        if not hints and observation['remaining']:
            return {'tool': 'repair_hint'}
        candidates = []
        seen = {normalize(h['sql']) for h in checks}
        raw = hints[0]['observation'] if hints else []
        for sql in raw:
            value = normalize(sql) if isinstance(sql, str) else None
            if value and value not in seen:
                candidates.append(value)
                seen.add(value)
        if self.config.get('repairs', True):
            # Prefer edits of executable candidates whose output size is close.
            sources = list(checks)
            if self.config.get('adaptive', True):
                expected = observation['example']['row_count']
                sources.sort(key=lambda h: (not h['observation']['ok'],
                    abs(h['observation']['row_count'] - expected)))
            for event in sources:
                for sql in repairs(event['sql'], question):
                    value = normalize(sql)
                    if value and value not in seen:
                        candidates.append(value)
                        seen.add(value)
        if candidates and observation['remaining']:
            return {'tool': 'check', 'sql': candidates[0]}
        executable = [h for h in checks if h['observation']['ok']]
        best = executable[0]['sql'] if executable else original
        return {'tool': 'submit', 'sql': best}


def create_agent(checkpoint=None):
    config = json.loads(Path(checkpoint).read_text(encoding='utf-8-sig')) if checkpoint else {}
    return Agent(config)
