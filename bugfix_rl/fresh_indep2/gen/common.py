import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCEN = os.path.join(ROOT, "scenarios")
REC = os.path.join(ROOT, "recordings")
SCENARIOS = ["statkit", "linewrap", "verkit"]


def read_tree(root):
    out = {}
    if not os.path.isdir(root):
        return out
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            path = os.path.join(dirpath, name)
            with open(path, encoding="utf-8") as fh:
                out[os.path.relpath(path, root).replace(os.sep, "/")] = fh.read()
    return dict(sorted(out.items()))


def load_scenario(name):
    base = os.path.join(SCEN, name)
    with open(os.path.join(base, "meta.json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    with open(os.path.join(base, "probe.py"), encoding="utf-8") as fh:
        probe = fh.read()
    hidden = {f"tests/{k}": v for k, v in read_tree(os.path.join(base, "hidden")).items()}
    return {
        "name": name,
        "meta": meta,
        "workspace": read_tree(os.path.join(base, "workspace")),
        "fix": read_tree(os.path.join(base, "fix")),
        "hidden": hidden,
        "probe": probe,
    }


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()
