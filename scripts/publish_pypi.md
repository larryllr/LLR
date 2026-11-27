# PyPI & GitHub Claiming Runbook (2-Minute Checklist)

Follow these exact steps to lock in the **`LLR`** GitHub repository and **`llr-spec` + `llr`** PyPI package names right away.

## 1. Replace Your Author / GitHub Placeholder
Before pushing or uploading, update `YOUR_GITHUB_USERNAME` and `LLR Authors` in:
- `pyproject.toml`
- `pypi_reserve/llr/pyproject.toml`
- `CITATION.cff`
- `README.md`

## 2. Claim GitHub Repository (`LLR`)
1. Create a new public (or private until arXiv drops) repository named **`LLR`** at https://github.com/new (do **not** initialize with README/License, since this folder already has them).
2. Run inside `C:\Users\宽宽\.gemini\antigravity\scratch\LLR`:
```bash
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/LLR.git
git branch -M main
git push -u origin main
```

## 3. Claim PyPI Names (`llr-spec` + `llr`)
1. Register/sign in at https://pypi.org/account/register/ and enable 2FA.
2. Create an API token at https://pypi.org/manage/account/token/ (scope: entire account for initial upload).
3. Build and upload **`llr-spec`** (main package):
```bash
python -m pip install --upgrade build twine
python -m build
twine upload dist/*
```
4. Immediately upload **`llr`** (meta-package that depends on `llr-spec>=0.1.0`, so `pip install llr` works cleanly too!):
```bash
cd pypi_reserve/llr
python -m build
twine upload dist/*
```
5. Verify in a fresh environment:
```bash
pip install llr-spec
python -c "import llr; print(llr.__version__)"
```
