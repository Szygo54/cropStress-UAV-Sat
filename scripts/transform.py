import rasterio
from affine import Affine
from pyproj import Transformer

INPUT_TIF = "C:/Inzynierka/Wegrzce_tify/01W1008.tif"
OUTPUT_TIF = "C:/Inzynierka/Wegrzce_tify/01W1008s.tif"

dE = -12.0  # metry (zachód)
dN = +12.0  # metry (północ)


def shift_transform_meters(src, dE: float, dN: float) -> Affine:
    if src.crs is None:
        raise ValueError("Raster nie ma zdefiniowanego układu współrzędnych (CRS).")

    if src.crs.is_projected:
        return Affine.translation(dE, dN) * src.transform

    lon_c = (src.bounds.left + src.bounds.right) / 2.0
    lat_c = (src.bounds.bottom + src.bounds.top) / 2.0

    utm_zone = int((lon_c + 180.0) // 6.0) + 1
    utm_epsg = (32600 if lat_c >= 0 else 32700) + utm_zone

    to_utm = Transformer.from_crs(src.crs, f"EPSG:{utm_epsg}", always_xy=True)
    to_geo = Transformer.from_crs(f"EPSG:{utm_epsg}", src.crs, always_xy=True)

    e0, n0 = to_utm.transform(lon_c, lat_c)
    lon1, lat1 = to_geo.transform(e0 + dE, n0 + dN)

    dlon = lon1 - lon_c
    dlat = lat1 - lat_c
    print(f"Przeliczono (EPSG:{utm_epsg}): dE={dE:+.1f} m, dN={dN:+.1f} m -> dlon={dlon:+.8f}°, dlat={dlat:+.8f}°")

    return Affine.translation(dlon, dlat) * src.transform


def save_shifted_geotiff(input_path: str, output_path: str, dE: float, dN: float) -> None:
    with rasterio.open(input_path) as src:
        new_transform = shift_transform_meters(src, dE, dN)

        profile = src.profile.copy()
        profile.update(transform=new_transform, BIGTIFF="IF_SAFER")

        with rasterio.open(output_path, "w", **profile) as dst:
            dst.update_tags(**src.tags())
            for band_idx in range(1, src.count + 1):
                dst.write(src.read(band_idx), band_idx)
                if src.descriptions[band_idx - 1]:
                    dst.set_band_description(band_idx, src.descriptions[band_idx - 1])
                dst.update_tags(band_idx, **src.tags(band_idx))

    print(f"Zapisano: {output_path}")


if __name__ == "__main__":
    save_shifted_geotiff(INPUT_TIF, OUTPUT_TIF, dE=dE, dN=dN)