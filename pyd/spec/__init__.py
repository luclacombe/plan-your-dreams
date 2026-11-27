"""Hand-off formats between stages (owned by the orchestrator; see docs/CONTRACTS.md).

Every spec file carries "schema": "pyd.<name>/0.1". Extra fields are allowed everywhere, so a stage can add an
optional field without a schema change; document it in docs/CONTRACTS.md when it becomes part of the contract.
"""
import json
from functools import lru_cache
from pathlib import Path

import jsonschema

HERE = Path(__file__).parent
NAMES = ("plan", "site", "style", "furnish", "shots", "objects", "task", "run")


@lru_cache(None)
def schema(name):
    s = json.loads((HERE / f"{name}.schema.json").read_text())
    s["$defs"] = {**json.loads((HERE / "common.json").read_text())["$defs"], **s.get("$defs", {})}
    return s


def name_of(obj):
    tag = obj.get("schema", "") if isinstance(obj, dict) else ""
    if not tag.startswith("pyd.") or "/" not in tag:
        raise ValueError(f'missing or bad "schema" field: {tag!r}')
    return tag[4:].split("/")[0]


def errors(obj, name=None):
    """list of readable validation errors ([] = valid)."""
    v = jsonschema.Draft202012Validator(schema(name or name_of(obj)))
    return [f"{'/'.join(map(str, e.absolute_path)) or '(root)'}: {e.message}" for e in v.iter_errors(obj)]


def validate(obj, name=None):
    errs = errors(obj, name)
    if errs:
        raise ValueError("; ".join(errs[:10]) + (f" (+{len(errs) - 10} more)" if len(errs) > 10 else ""))
    return obj


def load(path, name=None):
    return validate(json.loads(Path(path).read_text()), name)
