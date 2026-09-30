# Relief Vectorizer

A desktop Python tool for converting raster relief-line drawings into georeferenced vector lines. It removes likely text labels and short hachures (bergstriches), skeletonizes the remaining linework, joins compatible gaps, and writes the result to an ESRI Shapefile.

The interface and log messages are in Russian. The processing pipeline is usable programmatically through `process_relief` as well.

## What it does

1. Reads a grayscale raster and treats dark pixels (value `<= 127`) as foreground linework.
2. Removes connected components whose compactness and aspect ratio match the configured label heuristic.
3. Skeletonizes the remaining pixels to one-pixel-wide lines.
4. Iteratively removes short endpoint branches, intended to remove bergstriches.
5. Connects nearby endpoints when their local tangents are aligned with the gap.
6. Cleans junctions, transforms pixel coordinates using a world file, simplifies the resulting lines, and writes an ESRI Shapefile.

## Requirements

* Python 3.9 or newer.
* A raster supported by OpenCV, such as PNG, JPEG, TIFF, or BMP.
* A six-line world file (`.tfw`) for georeferenced output.
* The Python packages below:

```text
numpy
opencv-python
scipy
scikit-image
networkx
shapely
geopandas
fiona
PyQt5
```

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate             # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy opencv-python scipy scikit-image networkx shapely geopandas fiona PyQt5
```

> **Note:** GeoPandas, Fiona, and their geospatial native dependencies can be easier to install with Conda on some platforms. See the [GeoPandas installation guide](https://geopandas.org/en/stable/getting_started/install.html) if `pip` cannot supply a compatible wheel.

## Desktop application

Run the application from the implementation directory, because its modules use local imports:

```bash
cd relief_vectorizer
python app.py
```

In the application:

1. Select the input raster. The app proposes an output `.shp` path beside it and looks for a same-named lowercase `.tfw` file.
2. Confirm or enter the world-file and output Shapefile paths.
3. Adjust the processing parameters if needed.
4. Select **«Запустить векторизацию»**. The operation log and progress bar report the pipeline stages.

The Shapefile is a group of files. Keep the generated `.shp`, `.shx`, `.dbf`, `.prj`, and any other sidecar files together when moving or sharing the output.

## Building the desktop application

The repository includes a PyInstaller specification at `relief_vectorizer/Vectorizer.spec`. It builds a windowed **one-folder** application named `Vectorizer`; the executable and every file beside it in the distribution directory must be shipped together.

Build from the implementation directory after creating an environment and installing the runtime dependencies:

```bash
cd relief_vectorizer
python -m pip install PyInstaller
pyinstaller --clean --noconfirm Vectorizer.spec
```

PyInstaller creates these directories relative to `relief_vectorizer/`:

```text
build/Vectorizer/          # temporary/intermediate build files
dist/Vectorizer/           # distributable application directory
  ├── Vectorizer           # executable on Linux/macOS
  └── Vectorizer.exe       # executable on Windows
```

Smoke-test the assembled application on the target platform:

```bash
# Linux/macOS
./dist/Vectorizer/Vectorizer

# Windows PowerShell
.\dist\Vectorizer\Vectorizer.exe
```

Build on the same operating system and CPU architecture that you plan to support: PyInstaller packages the current platform and does not produce a Windows executable from Linux or macOS. Before distributing, test the application from `dist/Vectorizer/` on a clean target environment with a raster and `.tfw` file; do not distribute `build/`.

## Programmatic use

Run this example from the repository root. It adds the implementation directory to Python's import path, matching the project's current module layout:

```bash
python - <<'PY'
from pathlib import Path
import sys

sys.path.insert(0, str(Path("relief_vectorizer").resolve()))
from vectorizer import process_relief

lines = process_relief(
    image_path="data/relief.png",
    tfw_path="data/relief.tfw",
    output_path="output/relief.shp",
)
print(f"Wrote {len(lines)} line features")
PY
```

If `tfw_path` is omitted, `process_relief` searches for a `.tfw` or `.TFW` file with the same base name as the image.

## Input and coordinate reference system

A world file contains six numbers in this order:

```text
A  # pixel width
D  # row rotation
B  # column rotation
E  # pixel height (usually negative for north-up images)
C  # x coordinate of the upper-left pixel centre
F  # y coordinate of the upper-left pixel centre
```

The default output CRS is `EPSG:3857`. The tool uses the world-file affine transform to create coordinates, but it does **not** derive or reproject a CRS from the world file. Set the CRS in the UI (or pass `VectorizerConfig(crs="...")`) to the CRS that actually describes your raster/world-file coordinates.

## Parameters

| Group | Parameter | Default | Effect |
| --- | --- | ---: | --- |
| Labels | `max_aspect` | 7 | Largest accepted long/short side ratio for a component removed as a label. |
| Labels | `min_ff` / `max_ff` | 0.15 / 0.60 | Inclusive range of contour form factors considered label-like. |
| Bergstriches | `min_len` | 10 | Reserved configuration value; the current removal routine uses `max_len` as its threshold. |
| Bergstriches | `max_len` | 30 px | Removes endpoint paths at or below this length. |
| Gaps | `max_gap` | 90 px | Maximum distance between endpoint candidates. |
| Gaps | `angle_tol_deg` | 45° | Maximum tangent-to-gap angular difference at each endpoint. |
| Vectorization | `simplify_tolerance` | 0.5 | Shapely line simplification tolerance in output coordinate units. |

## Practical notes and limitations

* The fixed grayscale threshold assumes dark contours on a light background. Invert or preprocess rasters with the opposite polarity before processing.
* Label and bergstrich removal are heuristics. Inspect the preview/log output and tune parameters for each map style and scan quality.
* `result.png` is written to the current working directory by the programmatic pipeline as an intermediate gap-filled raster.
* A missing or unreadable input image is not currently checked in `process_relief`; use the desktop application or validate paths before calling it programmatically.
* The application exposes a Shapefile driver field, but the exporter currently writes with the ESRI Shapefile driver.

## Repository layout

```text
relief_vectorizer/
├── app.py                # PyQt5 desktop UI and worker thread
├── vectorizer.py         # End-to-end pipeline and Shapefile export
├── garbage_collector.py  # Label and bergstrich removal
├── fill_gaps.py          # Endpoint tangent estimation and gap connection
├── utils.py              # World-file parsing and skeleton graph tracing
├── config.py             # Processing defaults
└── Vectorizer.spec       # PyInstaller build specification
```
