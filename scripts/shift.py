import os
os.environ.pop("PROJ_LIB", None)
os.environ.pop("PROJ_DATA", None)

import pyproj
proj_dir = pyproj.datadir.get_data_dir()
os.environ["PROJ_DATA"] = proj_dir
os.environ["PROJ_LIB"] = proj_dir

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from affine import Affine
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

UAV_ORIG = "Wegrzce_tify/01W1008.tif"
UAV_SHIFT = "Wegrzce_tify/01W1008s.tif"
UAV_SEP = "Wegrzce_tify/01W2710.tif"  # <-- popraw nazwę pliku z września
PS_TIF = "results/planet/planet_2026-10-27.tif"


def get_uav_mask_on_ps(uav_path, ps_meta):
    with rasterio.open(uav_path) as src:
        band_idx = min(15, src.count)
        scale = max(1, max(src.height, src.width) // 1000)
        out_h, out_w = src.height // scale, src.width // scale

        data = src.read(band_idx, out_shape=(out_h, out_w))
        valid = np.isfinite(data) & (data != 0)
        if src.nodata is not None and not np.isnan(src.nodata):
            valid &= (data != src.nodata)

        print(f"\n=== {os.path.basename(uav_path)} ===")
        print(f"CRS: {src.crs} | dtype: {src.dtypes[0]} | nodata: {src.nodata}")
        print(f"Bounds: {src.bounds}")
        if valid.any():
            print(f"Kanał {band_idx}: min={data[valid].min():.4f}, max={data[valid].max():.4f}, valid={valid.mean()*100:.1f}%")
        else:
            print(f"UWAGA: Kanał {band_idx} nie ma żadnych poprawnych pikseli!")

        src_transform = src.transform * Affine.scale(src.width / out_w, src.height / out_h)
        dst_mask = np.zeros((ps_meta["height"], ps_meta["width"]), dtype=np.uint8)

        reproject(
            source=valid.astype(np.uint8),
            destination=dst_mask,
            src_transform=src_transform,
            src_crs=src.crs,
            dst_transform=ps_meta["transform"],
            dst_crs=ps_meta["crs"],
            resampling=Resampling.nearest,
        )
        return dst_mask


with rasterio.open(PS_TIF) as ps:
    ps_meta = ps.meta.copy()
    print(f"=== {os.path.basename(PS_TIF)} ===")
    print(f"CRS: {ps.crs} | shape: {ps.shape} | count: {ps.count} | bounds: {ps.bounds}")

    if ps.count >= 8:
        red = ps.read(6).astype("float32")
        nir = ps.read(8).astype("float32")
        ps_img = (nir - red) / (nir + red + 1e-6)
        cmap, vmin, vmax = "RdYlGn", 0.3, 0.85
    else:
        ps_img = ps.read(ps.count).astype("float32")
        cmap, vmin, vmax = "gray", None, None

mask_orig = get_uav_mask_on_ps(UAV_ORIG, ps_meta)
mask_shift = get_uav_mask_on_ps(UAV_SHIFT, ps_meta)
mask_sep = get_uav_mask_on_ps(UAV_SEP, ps_meta)

fig, ax = plt.subplots(figsize=(9, 9))
ax.imshow(ps_img, cmap=cmap, vmin=vmin, vmax=vmax)

if mask_orig.any():
    ax.contour(mask_orig, levels=[0.5], colors="cyan", linewidths=2)
if mask_shift.any():
    ax.contour(mask_shift, levels=[0.5], colors="magenta", linewidths=2, linestyles="--")
if mask_sep.any():
    ax.contour(mask_sep, levels=[0.5], colors="black", linewidths=2, linestyles=":")

legend_handles = [
    Line2D([0], [0], color="cyan", lw=2, label="10.08 oryginał (01W1008)"),
    Line2D([0], [0], color="magenta", lw=2, ls="--", label="10.08 przesunięty (01W1008s)"),
    Line2D([0], [0], color="black", lw=2, ls=":", label=f"Wrzesień ({os.path.basename(UAV_SEP)})"),
]
ax.legend(handles=legend_handles, loc="upper right", framealpha=0.9)
ax.set_title("Porównanie zasięgów UAV na tle PlanetScope NDVI (2026-08-09)")
plt.tight_layout()
plt.show()
