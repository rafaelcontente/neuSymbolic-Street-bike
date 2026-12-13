# Security Policy

This repository contains a **research prototype** — a MuJoCo motorcycle simulation with learned controllers. It is **not intended for use on any real vehicle** and makes no safety guarantees for physical systems.

## Supported versions

Only the latest release (`v0.1.0` and later) receives security attention. Older tags are frozen snapshots.

## Reporting a vulnerability

If you discover a security issue — for example a malicious dependency, a supply-chain concern, accidentally committed secrets, or a model checkpoint that behaves unexpectedly — please report it **privately**:

- **Email:** rafael.contente@gmail.com
- **Subject line:** `[neuSymbolic-Street-bike security] <short description>`

We will acknowledge receipt within **48 hours** and aim to respond with a remediation plan within **7 days**.

## What is in scope

- Supply-chain integrity of `requirements.txt` and GitHub Actions workflows
- Malicious or tampered model checkpoints (`models/*.pt`)
- Secrets, tokens or credentials accidentally committed to the repository
- GitHub Pages deployment or artifact upload issues
- Vulnerabilities in the audit / replay pipeline that could hide counterexamples

## What is out of scope

- **Physical safety of real motorcycles** — this software must not be used on real vehicles, ever.
- Numerical accuracy of the physics model or controller performance (report as a [bug](https://github.com/rafaelcontente/neuSymbolic-Street-bike/issues/new?template=bug_report.yml), not a security issue).
- Limitations documented in the [Model card](https://github.com/rafaelcontente/neuSymbolic-Street-bike/wiki/Model-Card) (no suspension, no real-vehicle validation, etc.).

## Disclosure policy

We prefer coordinated disclosure. Please do not publish details of a vulnerability until we have had a reasonable chance to investigate and respond. We will credit reporters who follow this policy, unless they prefer to remain anonymous.
