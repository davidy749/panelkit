# Security Policy

## Supported versions

panelkit is pre-1.0; only the latest released version on PyPI receives fixes.

| Version | Supported |
| --- | --- |
| 0.x (latest) | ✅ |
| older | ❌ |

## Reporting a vulnerability

panelkit is a numerical library with no network or filesystem access, so the
attack surface is small. If you do find a security-relevant issue (for example a
crafted input that causes unbounded memory use), please open a
[private security advisory](https://github.com/davidy749/panelkit/security/advisories/new)
rather than a public issue.

Please include a minimal reproducer and the affected version. I aim to
acknowledge reports within a week.
