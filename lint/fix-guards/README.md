# Fix guards

Deterministic ast-grep slop ratchets for Tokenfold (`app/`, `client/`, `migrate/`, `scripts/`, `static/next/js/`), excluding vendored third-party files (`static/next/vendor/`, `static/chart.umd.min.js`).

The check command comes from the `fix-guards` package (`uv tool install -e ~/dev/fix-guards`). This folder keeps the repository configuration and baseline:

- `fixguard.toml`: the 13 `fixguard` rules and excluded paths for this repository.
- `baseline.json`: the recorded site counts per rule and file. After you remove old sites, run `fixguard --update` to lock the lower count.

Old sites stay in the baseline. A new site, a changed rule, or a changed exclude list fails `app/tests/test_fix_guards.py`.
