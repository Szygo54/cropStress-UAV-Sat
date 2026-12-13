import os

# Naprawa konfliktu PROJ z PostgreSQL/PostGIS przed importem rasterio
os.environ.pop("PROJ_LIB", None)
os.environ.pop("PROJ_DATA", None)

import pyproj
proj_dir = pyproj.datadir.get_data_dir()
os.environ["PROJ_DATA"] = proj_dir
os.environ["PROJ_LIB"] = proj_dir

import numpy as np
import rasterio
from rasterio.warp import reproject, transform_bounds, Resampling
from rasterio.windows import Window, from_bounds
from affine import Affine
from scipy.ndimage import binary_fill_holes

INPUT_TIF = "Wegrzce_tify/01W1008s.tif"
REF_TIF = "Wegrzce_tify/01W0209.tif"
OUTPUT_TIF = "Wegrzce_tify/01W1008s_clip.tif"


def clip_to_reference_footprint(input_path: str, ref_path: str, output_path: str) -> None:
    # 1. Wyciągnięcie maski zasięgu z nalotu wrześniowego
    with rasterio.open(ref_path) as ref:
        band_idx = min(15, ref.count)
        scale = max(1, max(ref.height, ref.width) // 2500)
        out_h, out_w = ref.height // scale, ref.width // scale

        ref_data = ref.read(band_idx, out_shape=(out_h, out_w))
        ref_valid = np.isfinite(ref_data) & (ref_data != 0)
        if ref.nodata is not None and not np.isnan(ref.nodata):
            ref_valid &= (ref_data != ref.nodata)

        # Wypełnienie izolowanych dziur wewnątrz września, żeby nie przenosić ich na sierpień
        ref_valid = binary_fill_holes(ref_valid)

        ref_crs = ref.crs
        ref_bounds = ref.bounds
        ref_transform = ref.transform * Affine.scale(ref.width / out_w, ref.height / out_h)

    # 2. Wycięcie okna i maskowanie kanał po kanale (zero zmian wartości wewnątrz pola)
    with rasterio.open(input_path) as src:
        ref_bounds_in_src = transform_bounds(ref_crs, src.crs, *ref_bounds)
        raw_win = from_bounds(*ref_bounds_in_src, transform=src.transform)

        col_off = max(0, int(np.floor(raw_win.col_off)))
        row_off = max(0, int(np.floor(raw_win.row_off)))
        col_end = min(src.width, int(np.ceil(raw_win.col_off + raw_win.width)))
        row_end = min(src.height, int(np.ceil(raw_win.row_off + raw_win.height)))

        if col_end <= col_off or row_end <= row_off:
            raise ValueError("Rastry nie pokrywają się przestrzennie.")

        win = Window(col_off, row_off, col_end - col_off, row_end - row_off)
        win_transform = src.window_transform(win)

        keep_mask = np.zeros((win.height, win.width), dtype=np.uint8)
        reproject(
            source=ref_valid.astype(np.uint8),
            destination=keep_mask,
            src_transform=ref_transform,
            src_crs=ref_crs,
            dst_transform=win_transform,
            dst_crs=src.crs,
            resampling=Resampling.nearest,
        )
        keep_mask = keep_mask.astype(bool)

        fill_val = src.nodata if src.nodata is not None else 0

        profile = src.profile.copy()
        profile.update(
            width=win.width,
            height=win.height,
            transform=win_transform,
            BIGTIFF="IF_SAFER",
        )

        with rasterio.open(output_path, "w", **profile) as dst:
            dst.update_tags(**src.tags())
            for b in range(1, src.count + 1):
                band = src.read(b, window=win)
                band[~keep_mask] = fill_val
                dst.write(band, b)
                if src.descriptions[b - 1]:
                    dst.set_band_description(b, src.descriptions[b - 1])
                dst.update_tags(b, **src.tags(b))
                if b % 5 == 0 or b == src.count:
                    print(f"Zapisano kanał {b}/{src.count}...")

    print(f"\nGotowe! Zapisano przycięty plik: {output_path}")
    print(f"Wymiary wyjściowe: {win.width} x {win.height} px")


if __name__ == "__main__":
    clip_to_reference_footprint(INPUT_TIF, REF_TIF, OUTPUT_TIF)
