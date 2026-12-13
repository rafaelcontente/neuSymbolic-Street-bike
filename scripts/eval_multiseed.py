#!/usr/bin/env python3
"""Evaluate all multi-seed SNN candidates and archive results."""
import glob
import json
import os
import subprocess
import sys

def main():
    models = sorted(glob.glob('models/snn_candidate_seed*.pt'))
    if not models:
        print("❌ No models found in models/snn_candidate_seed*.pt")
        sys.exit(1)

    os.makedirs('audit/multiseed/counterexamples', exist_ok=True)
    results = []

    for model in models:
        seed = model.split('seed')[-1].split('.pt')[0]
        print(f"\n🔍 Falsifying seed {seed}...")
        cmd = [
            sys.executable, 'src/falsify.py',
            '--policies', 'snn',
            '--budget', '100',
            '--seed', '1',
            '--vmin', '3.5',
            '--mumin', '0.7',
            '--gust', '80',
            '--snn-path', model,
            '--archive', 'audit/multiseed/counterexamples'
        ]
        
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"❌ Failed for seed {seed}:\n{proc.stderr}")
            continue
            
        for line in proc.stdout.splitlines():
            if 'shield=OFF' in line or 'shield=ON' in line:
                print(f"  {line.strip()}")
                
        results.append({
            'seed': seed,
            'model': model,
            'stdout': proc.stdout,
            'status': 'success'
        })

    with open('audit/multiseed/summary.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✅ Results archived in audit/multiseed/summary.json")

if __name__ == '__main__':
    main()
