# GitHub Setup Guide — smart-agri-decision-system

## 1. Create the Repository (PowerShell)

```powershell
mkdir smart-agri-decision-system
Set-Location smart-agri-decision-system

git init

gh repo create smart-agri-decision-system --public --source=. --remote=origin
```

## 2. Create Folder Structure (PowerShell)

```powershell
New-Item -ItemType Directory -Path src, data, models, results, report | Out-Null
New-Item -ItemType File -Path main.py, requirements.txt, README.md, SETUP.md | Out-Null
New-Item -ItemType File -Path src\preprocessing.py, src\models.py, src\utils.py, src\gui.py | Out-Null
New-Item -ItemType File -Path report\report.md | Out-Null
New-Item -ItemType File -Path data\data_dictionary.md | Out-Null
```

## 3. First Commit Template

Use this exact template for the first commit:

```
feat: initial smart agriculture decision system

- add preprocessing pipeline with synthetic data fallback
- add decision tree, kmeans, and linear regression models
- add tkinter gui with three tabs
- add documentation, report, and setup guide
```

## 4. Conventional Commit Format Guide

**Format:**

```
<type>(optional scope): <short summary>

[optional body]
[optional footer]
```

**Types:**

- feat: new feature
- fix: bug fix
- docs: documentation updates
- refactor: code change that neither fixes a bug nor adds a feature
- test: adding or modifying tests
- chore: tooling, build, or dependency changes

**Examples:**

- feat(gui): add export predictions button
- fix(models): correct clustering centroid labels
- docs(readme): add troubleshooting section
- refactor(preprocessing): simplify outlier capping

## 5. Verify Public Access

1. Open the GitHub repository page in a browser.
2. Confirm the repo visibility badge reads "Public".
3. In the repository settings, verify "Repository visibility" is set to Public.

## 6. MIT License

```
MIT License

Copyright (c) 2025 Abdullah Nasir

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 7. .gitignore (Python ML Project)

Create a `.gitignore` file with the following contents:

```
# Python
__pycache__/
*.py[cod]
*.pyo
*.pyd
*.so

# Virtual environments
.venv/
venv/
ENV/

# Jupyter
.ipynb_checkpoints/

# Data artifacts
*.npy
*.npz
*.joblib

# Logs
*.log

# OS files
.DS_Store
Thumbs.db

# IDE
.vscode/
.idea/

# Build
build/
dist/
*.egg-info/

# Coverage
.coverage
htmlcov/

# Local config
.env
```

## 8. Initial Push

```powershell
git add .
git commit -m "feat: initial smart agriculture decision system"
git push -u origin main
```

## 9. Optional: Add GitHub Actions

You may later add a CI workflow to run linting or basic checks.
Keep the first release focused on reproducibility and documentation.
