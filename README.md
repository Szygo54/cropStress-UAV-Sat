<div align="center">

# Application of machine learning and UAV multispectral data for calibrating satellite vegetation indices in sugar beet stress assessment

*Zastosowanie uczenia maszynowego i danych multispektralnych UAV do kalibracji satelitarnych wskaźników roślinnych w ocenie stresu buraka cukrowego*

Engineering thesis · Szymon Piecuch · AGH University of Krakow · 2027

![Python](https://img.shields.io/badge/Python-3.11%2B-21918C?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Ridge%20%7C%20RF%20%7C%20GB-3B528B?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-5EC962?logo=jupyter&logoColor=white)
![AGH](https://img.shields.io/badge/AGH%20Krakow-engineering%20thesis-440154)

<img src="results/wersja_NIR_PS/ryciny/plansze_A4/plansza_A4_Ridge_NDVI_01W_2026-10-01.png" width="720" alt="NDVI from PlanetScope, from the drone and after Ridge calibration, Węgrzce, 1 October 2026">

<sub>NDVI on 1 October 2026: raw PlanetScope (A), drone reference (B), calibrated with Ridge (C, D), errors (E, F) and value distributions (G).</sub>

</div>

## About

PlanetScope sees a field almost every day, but with 3 m pixels, and its vegetation indices sit at a different level than those from a drone. A drone delivers centimetre-scale images, but only flies a few times per season. This project combines the two: a model learns the **difference between drone and satellite**, then corrects the satellite on its own.

The calibrated data are then used to map crop vigour zones, including areas of potential plant stress.

- **Fields:** Węgrzce (calibration, 7 flights, 17,448 cells of 3 × 3 m) and Dziekanowice (independent test, 1,543 cells), near Kraków, Poland, 2026 season
- **Indices:** NDVI, SAVI, EVI, RENDVI, CI<sub>re</sub>
- **Models:** Ridge, Random Forest, Gradient Boosting, plus two simple baselines
- **Validation:** spatial blocks (30 × 30 m), leave-one-date-out (LODO) and spatio-temporal (ST-CV)

## Key results

**NDVI in the hardest test (ST-CV: unseen date and unseen part of the field)**

| Method | R² | RMSE |
|---|---:|---:|
| Raw PlanetScope | −3.95 | 0.234 |
| Constant offset | 0.30 | 0.088 |
| Single-variable linear regression | 0.38 | 0.083 |
| Random Forest | 0.49 | 0.075 |
| **Ridge** | **0.53** | **0.072** |

- On dates the model has seen, Random Forest is the best (NDVI, block validation: R² = 0.74). On new dates the simpler Ridge does better.
- The model trained in Węgrzce also worked on the second field: Ridge reached R² between 0.42 and 0.56 in Dziekanowice.
- For RENDVI and CI<sub>re</sub> the simple baselines beat machine learning in ST-CV. Not every index needs a complex model.
- With zone boundaries taken from the drone, agreement of the vigour maps rose from 20% to 63–67% after calibration.

<div align="center">
<img src="results/wersja_NIR_PS/ryciny/plansze_A4/Fig_5_13_strefy_wigoru_2026-10-01.png" width="680" alt="Vigour zones from the drone, raw PlanetScope and calibrated data, 1 October 2026">
<br><sub>Vigour zones on 1 October 2026: drone, raw PlanetScope and calibrated data (red: low, yellow: medium, green: high). Top row: zone boundaries from the drone. Bottom row: each source uses its own boundaries.</sub>
</div>

## How it works

```mermaid
flowchart LR
    U["Drone<br>orthomosaics, 2–3 cm pixel"] --> A["Vegetation mask<br>and aggregation to 3 × 3 m"]
    P["PlanetScope<br>8 bands, 3 m pixel"] --> B["Indices and<br>neighbourhood features"]
    A --> D["Difference<br>drone − satellite"]
    B --> D
    D --> M["Ridge / RF / GB<br>3 validation schemes"]
    M --> K["Calibrated<br>indices"]
    K --> Z["k-means<br>vigour zones"]
    K --> T["Test on a second field<br>Dziekanowice"]
```

## Notebooks

Main path, in this order:

| Notebook | What it does |
|---|---|
| `01_planetscope_download` | downloads PlanetScope scenes through the Planet API |
| `02b_upscaling_NIR_PlanetScope` | masks soil, computes indices and aggregates drone data to the 3 × 3 m grid |
| `04b_kalibracja_NIR_PlanetScope` | feature ablation, models and the three validation schemes |
| `05b_test_dziekanowice_NIR_PlanetScope` | test on the independent field |
| `09b_ryciny_NIR_PlanetScope` | figures: correlations, errors and vigour zones |
| `10_ryciny_A4`, `11_mapa_polozenia` | final thesis figures |

The letter **b** marks the current version, in which the drone NIR band is scaled to the PlanetScope level. Comments and figure labels are in Polish.

<details>
<summary>Other notebooks</summary>

- `02`, `04`, `05`, `09`: the version before NIR normalisation. The final comparison in `02b` uses tables from `02`.
- `03_indices_correlation`: detailed correlation analysis, based on tables from `02`.
- `07_kmeans_ridge_strefy`: vigour zone variants and the choice of the number of zones, based on tables from `04`.
- `06`, `kmeans`, `wskazniki`: early experiments.

</details>

## Repository structure

```text
├── notebooks/                  computations and figures
├── scripts/                    helper scripts (clipping, outlines, mosaic diagnostics)
├── results/
│   ├── geojson/                flight extents and administrative boundaries
│   └── wersja_NIR_PS/          current results
│       ├── models/             saved models (.joblib)
│       ├── tables/             validation results
│       └── ryciny/plansze_A4/  final figures
├── Wegrzce_tify/               drone orthomosaics (not in the repository)
└── requirements.txt
```

## Getting started

```bash
git clone --depth 1 https://github.com/Szygo54/cropStress-UAV-Sat.git
cd cropStress-UAV-Sat
python -m venv .venv
.venv\Scripts\activate          # Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Downloading satellite scenes requires your own Planet API key. Save it in a `.env` file in the main folder:

```text
PLANET_API_KEY=your_key
```

The notebooks use relative paths, so run them from the `notebooks/` folder.

## Data

The source data are not included:

- **Drone orthomosaics** (DJI Matrice 350 RTK with a FigSpec FS-50/30 camera) take up several GB each.
- **PlanetScope scenes** were obtained through the Planet Education and Research Program and are not shared because of the licence. The same applies to tables with pixel values.

The repository does include the models, result tables and figures.

## Limitations

- The drone mosaics contain raw sensor signal, not reflectance, so the drone serves as a relative reference.
- The data cover one season, and the external test covers one field on one day.
- Low vigour does not mean confirmed stress, because no ground measurements were taken.

## Streszczenie po polsku

Repozytorium zawiera kod do pracy inżynierskiej z geoinformatyki. Modele uczą się różnicy między wskaźnikami z drona i z PlanetScope, a następnie korygują dane satelitarne. W walidacji blokowo-czasowej Ridge zmniejszył RMSE dla NDVI z 0,234 do 0,072. Skalibrowane dane posłużyły do wyznaczenia stref wigoru metodą k-średnich.

## Author

**Szymon Piecuch**, Geoinformatics, AGH University of Krakow
<br>Supervisor: dr inż. Michał Lupa

<sub>Satellite imagery: © Planet Labs PBC. Administrative boundaries: National Register of Boundaries (PRG), GUGiK.</sub>
