# Publish the IDS evaluation repository

1. Create an empty GitHub repository called `ids-evaluation-generalization-cicids2017` under your account. Leave **Add README** unchecked.
2. Extract the provided ZIP into one folder. Open a PowerShell terminal in the folder containing `README.md`.
3. Check that raw CIC-IDS2017 CSV files and model binaries are not present.
4. Run:

```powershell
git init
git branch -M main
git add -A
git status
git commit -m "Add CIC-IDS2017 evaluation study"
git remote add origin https://github.com/Muhammad-Ali-Murad10/ids-evaluation-generalization-cicids2017.git
git push -u origin main
```

If you already have a Git clone, **do not** initialize another repository or add a second remote. Copy the project contents into that clone and use `git add -A`, `git commit`, `git push origin main`.

**Suggested GitHub description:** An IDS evaluation study on CIC-IDS2017, comparing random splits, cross-day traffic, unseen attacks, and class-wise results.
