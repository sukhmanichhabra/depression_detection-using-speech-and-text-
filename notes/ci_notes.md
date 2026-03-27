# CI/CD Notes

## GitHub Actions Workflow
- Trigger: push to main, PR
- Job: lint with flake8
- Config: .flake8 with per-file-ignores

## Future
- Add pytest unit tests
- Add type-checking with mypy

## Lint Fix (Mar 27)
Fixed:
- E231 missing whitespace in helper files
- E702 multiple statements
- E302/E305 blank lines
- W292 no newline at EOF
- F401 unused imports
