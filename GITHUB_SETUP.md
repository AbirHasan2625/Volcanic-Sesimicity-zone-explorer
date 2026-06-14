# Put this project on your GitHub (AbirHasan2625)

Follow these steps **once** on your Mac to publish the repo so others can clone and run it.

## Prerequisites

- [Git](https://git-scm.com/) installed
- [GitHub CLI](https://cli.github.com/) (`gh`) — optional but easiest
- Logged into GitHub as **AbirHasan2625**

```bash
gh auth login
```

## Step 1 — Go to the project folder

```bash
cd /Users/abirhasanbhuiiyan/Documents/GMT/imo_interactive
```

## Step 2 — Initialize git (first time only)

```bash
git init
git add .
git status
```

You should see Python files, `data/sample_imo.csv`, `README.md`, etc.  
You should **not** see `.venv/`, `exports/`, or `benchmark_output/*.png` (they are in `.gitignore`).

## Step 3 — First commit

```bash
git commit -m "$(cat <<'EOF'
Add IMO interactive zone explorer web app.

PyGMT maps, ZB clustering, c-slider histogram/RT plots, and CSV export.
Includes sample catalog and conda environment.yml for reproducible setup.
EOF
)"
```

## Step 4 — Create GitHub repo and push

### Option A — using GitHub CLI (recommended)

```bash
gh repo create imo-zone-explorer --public --source=. --remote=origin --push
```

Your repo will be: **https://github.com/AbirHasan2625/imo-zone-explorer**

### Option B — using the GitHub website

1. Open https://github.com/new
2. Repository name: `imo-zone-explorer`
3. Public, **do not** add README (you already have one)
4. Create repository
5. In terminal:

```bash
git branch -M main
git remote add origin https://github.com/AbirHasan2625/imo-zone-explorer.git
git push -u origin main
```

## Step 5 — Share with collaborators

Send them:

```
https://github.com/AbirHasan2625/imo-zone-explorer
```

They run locally (not via your `127.0.0.1` link):

```bash
git clone https://github.com/AbirHasan2625/imo-zone-explorer.git
cd imo-zone-explorer
conda env create -f environment.yml
conda activate imo-zone-explorer
./run.sh
```

Then open **http://127.0.0.1:8050/** on **their** machine.

## Updating the repo later

After you change code:

```bash
cd /Users/abirhasanbhuiiyan/Documents/GMT/imo_interactive
git add .
git commit -m "Describe your change"
git push
```

## Important notes

| Topic | Note |
|-------|------|
| `127.0.0.1:8050` | Only works on the computer running `./run.sh` |
| Full 665k catalog | Too large for GitHub; users set `IMO_CATALOG_PATH` |
| Sample data | `data/sample_imo.csv` included for immediate testing |
| PyGMT | Requires `conda env create -f environment.yml` (not plain pip alone) |

## Optional: make repo private

```bash
gh repo edit AbirHasan2625/imo-zone-explorer --visibility private
```

Only invited collaborators can clone a private repo.
