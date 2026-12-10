"""Audit trail helpers: every evaluation/training run writes a JSON record with code version, seeds, library versions and metrics.
Intervention traces are written next to it as JSON Lines (one intervention per line)."""
import hashlib, json, os, platform, subprocess, sys, time
from importlib import metadata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRACKED = ["src/bike_env.py", "src/stl_shield.py", "mujoco_models/motorcycle.xml"]


def _git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def _sha256(rel):
    try:
        with open(os.path.join(ROOT, rel), "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]
    except OSError:
        return None


def _ver(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def run_metadata():
    status = _git("status", "--porcelain")
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": _git("rev-parse", "HEAD"), "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "python": sys.version.split()[0], "platform": platform.platform(), "argv": sys.argv,
        "packages": {p: _ver(p) for p in ("numpy", "mujoco", "gymnasium", "torch", "snntorch", "stable-baselines3")},
        "file_sha256": {f: _sha256(f) for f in TRACKED},
    }


class AuditLog:
    def __init__(self, name, config=None, out_dir="audit"):
        self.out_dir = out_dir if os.path.isabs(out_dir) else os.path.join(ROOT, out_dir)
        os.makedirs(self.out_dir, exist_ok=True)
        self.stamp = time.strftime("%Y%m%d-%H%M%S")
        self.name = name
        self.record = {"name": name, "metadata": run_metadata(), "config": config or {}, "results": [], "traces": []}

    def add_result(self, **kw):
        self.record["results"].append(kw)

    def write_trace(self, tag, events, total_interventions=None):
        """Store the shield's intervention events (instant, state, proposed/applied action, robustness, message)."""
        path = os.path.join(self.out_dir, f"{self.name}_{self.stamp}_{tag}.trace.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for ev in events:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        self.record["traces"].append({"tag": tag, "file": os.path.basename(path), "events_stored": len(events),
                                      "interventions_total": total_interventions})
        return path

    def save(self):
        path = os.path.join(self.out_dir, f"{self.name}_{self.stamp}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.record, f, indent=2, ensure_ascii=False, default=float)
        return path
