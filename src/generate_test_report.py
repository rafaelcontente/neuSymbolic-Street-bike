#!/usr/bin/env python3
"""Generate a comprehensive, auditable test report for publication.

Aggregates:
- Requirement traceability (R0-R6)
- Falsification results (if available)
- Shield evaluation results (if available)
- Full audit metadata (commit, hashes, versions)

Output: docs/test_report.md (publication-ready)
"""
import json
import os
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from audit import run_metadata

AUDIT_DIR = os.path.join(ROOT, "audit")


def load_traceability():
    """Load the latest traceability report."""
    path = os.path.join(AUDIT_DIR, "traceability_latest.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def load_falsification_results():
    """Load falsification results if available."""
    results = []
    if not os.path.exists(AUDIT_DIR):
        return results
    for fname in sorted(os.listdir(AUDIT_DIR)):
        if fname.startswith("falsify_") and fname.endswith(".json"):
            with open(os.path.join(AUDIT_DIR, fname)) as f:
                results.append(json.load(f))
    return results


def load_shield_evaluations():
    """Load shield evaluation results if available."""
    results = []
    if not os.path.exists(AUDIT_DIR):
        return results
    for fname in sorted(os.listdir(AUDIT_DIR)):
        if fname.startswith("eval_shield_") and fname.endswith(".json"):
            with open(os.path.join(AUDIT_DIR, fname)) as f:
                results.append(json.load(f))
    return results


def generate_report():
    meta = run_metadata()
    trace = load_traceability()
    falsify = load_falsification_results()
    shield = load_shield_evaluations()
    
    lines = []
    
    # Header
    lines.append("# Test Report — NeuroSymbolic Street Bike")
    lines.append("")
    lines.append(f"**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    lines.append(f"**Commit:** `{meta['git_commit'][:12]}`")
    lines.append(f"**Branch:** {meta['git_branch']}")
    lines.append(f"**Dirty:** {meta['git_dirty']}")
    lines.append("")
    
    # Executive Summary
    lines.append("## Executive Summary")
    lines.append("")
    
    if trace:
        reqs = trace.get("requirements", {})
        passed = sum(1 for r in reqs.values() if r["status"] == "PASS")
        total = len(reqs)
        lines.append(f"**Requirement Coverage:** {passed}/{total} requirements verified")
        lines.append("")
        
        for req_id in sorted(reqs.keys()):
            req = reqs[req_id]
            status = "✅ PASS" if req["status"] == "PASS" else "❌ FAIL"
            lines.append(f"- **{req_id}:** {status} ({len(req['tests'])} tests)")
    else:
        lines.append("⚠️ No traceability report found. Run `pytest tests/` first.")
    
    lines.append("")
    
    # Detailed Results by Requirement
    lines.append("## Detailed Results by Requirement")
    lines.append("")
    
    if trace:
        reqs = trace.get("requirements", {})
        for req_id in sorted(reqs.keys()):
            req = reqs[req_id]
            lines.append(f"### {req_id}: {req['status']}")
            lines.append("")
            lines.append("| Test | Outcome |")
            lines.append("|---|---|")
            for test_name, outcome in req["tests"]:
                icon = "✅" if outcome == "passed" else "❌"
                lines.append(f"| `{test_name}` | {icon} {outcome} |")
            lines.append("")
    else:
        lines.append("No traceability data available.")
        lines.append("")
    
    # Falsification Results
    lines.append("## Falsification Results")
    lines.append("")
    
    if falsify:
        for run in falsify:
            lines.append(f"### Run: {run.get('name', 'unknown')}")
            lines.append("")
            lines.append(f"- **Budget:** {run.get('budget', 'N/A')} simulations")
            lines.append(f"- **Seed:** {run.get('seed', 'N/A')}")
            lines.append(f"- **Envelope:** `{json.dumps(run.get('envelope', {}))}`")
            lines.append("")
            
            results = run.get("results", [])
            if results:
                lines.append("| Policy | Shield | Evals | Falls Found | Min Margin (rad) |")
                lines.append("|---|---|---|---|---|")
                for r in results:
                    lines.append(f"| {r.get('policy', 'N/A')} | {'ON' if r.get('shield') else 'OFF'} | {r.get('evaluations', 0)} | {r.get('falls_found', 0)} | {r.get('min_margin_rad', 0):+.3f} |")
            lines.append("")
    else:
        lines.append("No falsification results available. Run `python src/falsify.py` to generate.")
        lines.append("")
    
    # Shield Evaluation Results
    lines.append("## Shield Evaluation Results")
    lines.append("")
    
    if shield:
        for run in shield:
            lines.append(f"### Run: {run.get('name', 'unknown')}")
            lines.append("")
            lines.append(f"- **Episodes:** {run.get('config', {}).get('episodes', 'N/A')}")
            lines.append(f"- **Speeds:** {run.get('config', {}).get('speeds', 'N/A')}")
            lines.append("")
            
            results = run.get("results", [])
            if results:
                lines.append("| Speed | Policy | Shield | Falls | CI 95% | Intervention Rate |")
                lines.append("|---|---|---|---|---|---|")
                for r in results:
                    ci = r.get("ci95", [0, 0])
                    lines.append(f"| {r.get('speed', 0):.1f} m/s | {r.get('policy', 'N/A')} | {r.get('shield', 'N/A')} | {r.get('falls', 0)}/{r.get('n', 0)} | {ci[0]:.0%}-{ci[1]:.0%} | {r.get('intervention_rate', 0):.0%} |")
            lines.append("")
    else:
        lines.append("No shield evaluation results available. Run `python src/eval_shield.py` to generate.")
        lines.append("")
    
    # Audit Metadata
    lines.append("## Audit Metadata")
    lines.append("")
    lines.append("### Code Version")
    lines.append("")
    lines.append(f"- **Git Commit:** `{meta['git_commit']}`")
    lines.append(f"- **Git Branch:** {meta['git_branch']}")
    lines.append(f"- **Git Dirty:** {meta['git_dirty']}")
    lines.append(f"- **Timestamp:** {meta['timestamp_utc']}")
    lines.append("")
    
    lines.append("### Environment")
    lines.append("")
    lines.append(f"- **Python:** {meta['python']}")
    lines.append(f"- **Platform:** {meta['platform']}")
    lines.append("")
    
    lines.append("### Dependencies")
    lines.append("")
    lines.append("| Package | Version |")
    lines.append("|---|---|")
    for pkg, ver in meta.get("packages", {}).items():
        lines.append(f"| {pkg} | {ver or 'N/A'} |")
    lines.append("")
    
    lines.append("### File Integrity (SHA-256)")
    lines.append("")
    lines.append("| File | Hash (first 16 chars) |")
    lines.append("|---|---|")
    for fname, hash_val in meta.get("file_sha256", {}).items():
        lines.append(f"| `{fname}` | `{hash_val}` |")
    lines.append("")
    
    # Conclusions
    lines.append("## Conclusions")
    lines.append("")
    
    if trace:
        reqs = trace.get("requirements", {})
        passed = sum(1 for r in reqs.values() if r["status"] == "PASS")
        total = len(reqs)
        # Check R8 specifically — it may be split into R8a (met) and R8b (not met)
        r8_status = reqs.get("R8b", reqs.get("R8", {})).get("status", "UNKNOWN")
        if passed == total and r8_status != "FAIL":
            lines.append("✅ **All requirements verified.** The system meets its safety and performance specifications within the tested envelope.")
        elif r8_status == "FAIL":
            lines.append(f"⚠️ **{total - passed} requirement(s) failed.** R8b (SNN robustness under adversarial gusts) is NOT met. The STL shield is required for SNN safety. Review the detailed results above.")
        else:
            lines.append(f"⚠️ **{total - passed} requirement(s) failed.** Review the detailed results above.")
    else:
        lines.append("⚠️ No traceability data available to draw conclusions.")
    
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("*This report was automatically generated by `src/generate_test_report.py`.")
    lines.append("For full reproducibility, use the commit hash above and re-run the test suite.*")
    lines.append("")
    
    # Write report
    report_path = os.path.join(ROOT, "docs", "test_report.md")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    
    print(f"✓ Report generated: {report_path}")
    if trace:
        print(f"  - Requirements: {passed}/{total} passed")
    else:
        print("  - No traceability data")
    print(f"  - Falsification runs: {len(falsify)}")
    print(f"  - Shield evaluations: {len(shield)}")
    
    return report_path


if __name__ == "__main__":
    generate_report()
