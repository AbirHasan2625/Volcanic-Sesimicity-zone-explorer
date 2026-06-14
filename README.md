# IMO Zone Explorer

Interactive web app for **IMO Iceland earthquake catalogs**: PyGMT spatial maps, draw a zone, run Zaliapin–Ben-Zion clustering, tune **c** on the log₁₀(TR) histogram, inspect RT density, export tabular CSV.

![Python](https://img.shields.io/badge/python-3.12-blue) ![Dash](https://img.shields.io/badge/dash-2.14+-green)

## Features

- GMT catalog map with **all events** as red dots (full catalog)
- Zone selector with legend: **captured / total events**
- log₁₀(TR) histogram + RT density plot with adjustable **c**
- Top-3 cluster GMT map + zone export (volcanic-site CSV format)

## Quick start (anyone cloning this repo)

### 1. Clone

```bash
git clone https://github.com/AbirHasan2625/imo-zone-explorer.git
cd imo-zone-explorer
```

### 2. Create conda environment

```bash
conda env create -f environment.yml
conda activate imo-zone-explorer
```

### 3. Run with bundled sample data (~5k events)

```bash
./run.sh
```

Open **http://127.0.0.1:8050/** in your browser.

### 4. (Optional) Use full IMO catalog (~665k events)

Download or copy your full `imo_iceland_1994_present.csv`, then:

```bash
export IMO_CATALOG_PATH=/path/to/imo_iceland_1994_present.csv
./run.sh
```

First GMT render of the full catalog may take several minutes.

## Usage

1. Draw a **polygon** or **rectangle** on the zone selector map (or enter a bounding box).
2. Confirm the legend shows **Zone captured: N / total events**.
3. Click **Analyze zone**.
4. Drag the **c** slider to update histogram, RT plot, and clusters.
5. **Save zone CSV** exports clustered events.

**Tip:** Tighter zones (few thousand events) analyze in seconds. Large zones (40k+) can take ~30 s+ for clustering.

## Benchmark

```bash
python benchmark_zone_plots.py --max-zone-events 5000
```

See `benchmark_output/README.md` for timing notes.

## Project layout

```
app.py                 # Dash web UI
cluster_core.py        # Zone analysis API
zb_clustering.py       # Zaliapin–Ben-Zion algorithm
catalog_io.py          # CSV loader
gmt_maps.py            # PyGMT map rendering
benchmark_zone_plots.py
run.sh
data/sample_imo.csv    # Small test catalog
environment.yml
```

## Requirements

- macOS / Linux (PyGMT needs GMT C library via conda-forge)
- conda-forge: `pygmt`, `pandas`, `numpy`, `matplotlib`, `numba`, `dash`, `plotly`

## License

Research / educational use. ZB algorithm after Zaliapin & Ben-Zion (2013).
