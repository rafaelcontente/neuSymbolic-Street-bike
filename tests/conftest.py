"""Requirement -> test -> result traceability. Tests carry @pytest.mark.req("R1"); existing tests are mapped by name below.
After every run, audit/traceability_latest.{json,md} is written with the outcome per requirement and the code version."""
import json, os, sys, time
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from audit import run_metadata

NAME_TO_REQ = {
    "test_mass_wheelbase_cg": "R5", "test_steering_geometry_realistic": "R5", "test_wheels_not_heavy": "R5",
    "test_no_penetration_and_spurious_contacts": "R5", "test_roll_axis": "R5",
    "test_randomization_scales_inertia_and_friction": "R5", "test_reproducible_with_seed": "R4",
    "test_unstable_at_low_speed_and_pd_damping_matters": "R5", "test_shield_unit": "R1",
    "test_shield_reduces_falls_at_3p5": "R1", "test_steering_influences_roll": "R0",
}
RESULTS = {}


def pytest_configure(config):
    config.addinivalue_line("markers", "req(id): links a test to a requirement in spec/requirements.md")


def pytest_collection_modifyitems(items):
    for it in items:
        if it.name in NAME_TO_REQ and not list(it.iter_markers("req")):
            it.add_marker(pytest.mark.req(NAME_TO_REQ[it.name]))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    rep = (yield).get_result()
    if rep.when == "call" or (rep.when == "setup" and rep.outcome != "passed"):
        for m in item.iter_markers("req"):
            RESULTS.setdefault(m.args[0], []).append((item.name, rep.outcome))


def pytest_sessionfinish(session, exitstatus):
    if not RESULTS:
        return
    out = os.path.join(ROOT, "audit"); os.makedirs(out, exist_ok=True)
    meta = run_metadata()
    summary = {r: {"status": "PASS" if all(o == "passed" for _, o in t) else "FAIL", "tests": t} for r, t in sorted(RESULTS.items())}
    with open(os.path.join(out, "traceability_latest.json"), "w") as fh:
        json.dump({"metadata": meta, "requirements": summary}, fh, indent=2)
    lines = [f"# Traceability (commit {str(meta['git_commit'])[:8]}, dirty={meta['git_dirty']}, {meta['timestamp_utc']})", "",
             "| Requirement | Status | Tests |", "|---|---|---|"]
    for r, s in summary.items():
        lines.append(f"| {r} | {s['status']} | " + ", ".join(f"`{n}` ({o})" for n, o in s["tests"]) + " |")
    with open(os.path.join(out, "traceability_latest.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
