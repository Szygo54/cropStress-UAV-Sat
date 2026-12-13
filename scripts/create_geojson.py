import os
import json

# 1. Czyszczenie globalnych zmiennych po PostGIS zanim załadują się biblioteki GIS
os.environ.pop("PROJ_LIB", None)
os.environ.pop("PROJ_DATA", None)

import pyproj
proj_dir = pyproj.datadir.get_data_dir()
os.environ["PROJ_DATA"] = proj_dir
os.environ["PROJ_LIB"] = proj_dir

import rasterio
from rasterio.warp import transform_geom

tif_path = "Wegrzce_tify/01W1008s_clip.tif"
geojson_path = "results/geojson/wegrzce-10-08s.geojson"

with rasterio.open(tif_path) as src:
    b = src.bounds
    
    geom_orig = {
        "type": "Polygon",
        "coordinates": [[
            [b.left, b.bottom],
            [b.left, b.top],
            [b.right, b.top],
            [b.right, b.bottom],
            [b.left, b.bottom]
        ]]
    }
    
    # Jeśli plik jest już w WGS84 (EPSG:4326), nie trzeba go nawet transformować,
    # ale z naprawionym PROJ transform_geom zadziała uniwersalnie dla dowolnego CRS
    geom_wgs84 = transform_geom(src.crs, "EPSG:4326", geom_orig)

geojson_data = {
    "type": "FeatureCollection",
    "features": [{
        "type": "Feature",
        "properties": {"name": "Pole_Wegrzce"},
        "geometry": geom_wgs84
    }]
}

os.makedirs(os.path.dirname(geojson_path), exist_ok=True)
with open(geojson_path, "w", encoding="utf-8") as f:
    json.dump(geojson_data, f, indent=2)

print(f"Gotowe! Zapisano zasięg do pliku: {geojson_path}")