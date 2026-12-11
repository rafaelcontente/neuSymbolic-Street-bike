"""Verify audit results against expected_results.json.
Usage: python src/verify_audit.py
"""
import json
import sys
from pathlib import Path

def load_latest(pattern):
    files = sorted(Path('audit').glob(pattern))
    if not files: return None
    with open(files[-1]) as f: return json.load(f)

def verify_phase2(expected, actual):
    errors = []
    exp_results = expected.get('phase2_comparison', {}).get('results', {})
    
    # actual results is a list of dicts
    for item in actual.get('results', []):
        pol = item.get('controller', '').upper()
        shield = 'ON' if item.get('shield') else 'OFF'
        key = f"{pol}_{shield}"
        
        if key in exp_results:
            exp = exp_results[key]
            if item.get('falls') != exp['falls']:
                errors.append(f"{key}: expected {exp['falls']} falls, got {item.get('falls')}")
            # Allow 5% tolerance for intervention rate
            if abs(item.get('intervention_rate', 0) - exp['intervention_rate']) > 0.05:
                errors.append(f"{key}: expected {exp['intervention_rate']:.2f} intervention, got {item.get('intervention_rate', 0):.2f}")
    return errors

def verify_falsify(expected, actual):
    errors = []
    exp_results = expected.get('falsify', {}).get('results', {})
    
    # actual results is nested: results[0]['results']
    inner = actual.get('results', [])
    if inner and isinstance(inner[0], dict) and 'results' in inner[0]:
        inner = inner[0]['results']
        
    for item in inner:
        pol = item.get('policy', '').lower()
        shield = 'ON' if item.get('shield') else 'OFF'
        key = f"{pol}_{shield}"
        
        if key in exp_results:
            exp = exp_results[key]
            if item.get('falls_found') != exp['falls_found']:
                errors.append(f"{key}: expected {exp['falls_found']} falls, got {item.get('falls_found')}")
            if abs(item.get('intervention_rate', 0) - exp['intervention_rate']) > 0.05:
                errors.append(f"{key}: expected {exp['intervention_rate']:.2f} intervention, got {item.get('intervention_rate', 0):.2f}")
    return errors

def main():
    with open('audit/expected_results.json') as f:
        expected = json.load(f)
        
    p2 = load_latest('phase2_comparison_*.json')
    falsify = load_latest('falsify_*.json')
    
    all_errors = []
    if p2: all_errors.extend(verify_phase2(expected, p2))
    if falsify: all_errors.extend(verify_falsify(expected, falsify))
    
    if all_errors:
        print("❌ VERIFICATION FAILED:")
        for e in all_errors: print(f"  - {e}")
        sys.exit(1)
    else:
        print("✅ All audit results match expected values within tolerance.")
        sys.exit(0)

if __name__ == '__main__':
    main()
