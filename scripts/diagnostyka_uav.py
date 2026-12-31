"""Diagnostyka ortomozaik UAV. Tylko czyta TIF-y; wyniki zapisuje do results/diagnostyka_uav/.
Uruchomienie z katalogu projektu:  python scripts/diagnostyka_uav.py
"""
import os
os.environ.pop("PROJ_LIB", None)
os.environ.pop("PROJ_DATA", None)
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window

ROOT = Path.cwd()
if not (ROOT / "Wegrzce_tify").exists():
    ROOT = Path(__file__).resolve().parent.parent
TIFY = ROOT / "Wegrzce_tify"
OUT = ROOT / "results" / "diagnostyka_uav"
PLIKI = ["01W1008s_clip.tif", "01W0209.tif", "01W0909.tif", "01W1509.tif",
         "01W0110.tif", "01W0310.tif", "01W0610.tif", "01W2710.tif", "02D2710.tif"]
OCZKO_M = 0.5            # rozdzielczosc podgladu
RED, RE, B741, B802 = 15, 16, 18, 21
WARSTWY = ["NDVI", "RENDVI_741", "RENDVI_802", "CIre_741", "CIre_802", "FVC", "n_wazne"]


def suma_blokow(a, fy, fx):
    h, w = a.shape
    H, W = -(-h // fy), -(-w // fx)
    p = np.zeros((H * fy, W * fx), dtype=np.float64)
    p[:h, :w] = a
    return p.reshape(H, fy, W, fx).sum(axis=(1, 3))


def analizuj(p):
    with rasterio.open(p) as src:
        rx, ry = abs(src.transform.a), abs(src.transform.e)
        if src.crs and src.crs.is_geographic:
            lat = np.deg2rad((src.bounds.top + src.bounds.bottom) / 2)
            rx, ry = rx * 111320 * np.cos(lat), ry * 110574
        fx, fy = max(1, round(OCZKO_M / rx)), max(1, round(OCZKO_M / ry))
        meta = {"plik": p.name, "crs": str(src.crs), "dtype": src.dtypes[0], "nodata": str(src.nodata),
                "pasma": src.count, "wymiary": list(src.shape), "piksel_m": [rx, ry],
                "transform": list(src.transform)[:6], "bounds": list(src.bounds), "tagi": src.tags(),
                "opisy": [str(d) for d in src.descriptions], "tagi_pasma_21": src.tags(min(B802, src.count))}
        H, W = -(-src.height // fy), -(-src.width // fx)
        wynik = np.full((len(WARSTWY), H, W), np.nan, dtype=np.float32)
        maks = np.zeros(src.count)
        n4095 = np.zeros(src.count)
        n_all = 0
        probki = []
        krok = fy * max(1, 256 // fy)
        for r0 in range(0, src.height, krok):
            h = min(krok, src.height - r0)
            a = src.read(window=Window(0, r0, src.width, h)).astype(np.float32)
            ok = np.isfinite(a[B802 - 1]) & (a[B802 - 1] > 0)
            if src.nodata is not None and np.isfinite(src.nodata):
                ok &= a[B802 - 1] != src.nodata
            if not ok.any():
                continue
            n_all += ok.sum()
            for b in range(src.count):
                v = a[b][ok]
                maks[b] = max(maks[b], np.nanmax(v))
                n4095[b] += (v >= 4095).sum()
            red, re, n1, n2 = a[RED - 1], a[RE - 1], a[B741 - 1], a[B802 - 1]
            with np.errstate(all="ignore"):
                w = {"NDVI": (n2 - red) / (n2 + red), "RENDVI_741": (n1 - re) / (n1 + re),
                     "RENDVI_802": (n2 - re) / (n2 + re), "CIre_741": n1 / re - 1, "CIre_802": n2 / re - 1}
            ros = ok & (w["NDVI"] > 0.20)
            for x in w.values():
                ros &= np.isfinite(x)
            nr, nw = suma_blokow(ros, fy, fx), suma_blokow(ok, fy, fx)
            R = r0 // fy
            with np.errstate(all="ignore"):
                for i, x in enumerate(w.values()):
                    wynik[i, R:R + nr.shape[0]] = suma_blokow(np.where(ros, x, 0), fy, fx) / np.where(nr > 0, nr, np.nan)
                wynik[5, R:R + nr.shape[0]] = nr / np.where(nw > 0, nw, np.nan)
            wynik[6, R:R + nr.shape[0]] = nw
            idx = np.flatnonzero(ros)[::997]
            probki.append(a.reshape(src.count, -1)[:, idx])
        s = np.concatenate(probki, axis=1)
        tab = pd.DataFrame({"plik": p.name, "pasmo": range(1, src.count + 1),
                            "mediana_roslin": np.nanmedian(s, axis=1), "p05": np.nanpercentile(s, 5, axis=1),
                            "p95": np.nanpercentile(s, 95, axis=1), "maks": maks,
                            "udzial_4095_proc": 100 * n4095 / max(n_all, 1)})
        prof = dict(driver="GTiff", dtype="float32", count=len(WARSTWY), height=H, width=W, crs=src.crs,
                    transform=src.transform * Affine.scale(fx, fy), nodata=np.nan, compress="deflate")
        with rasterio.open(OUT / f"{p.stem}_05m.tif", "w", **prof) as d:
            d.write(wynik)
            for i, n in enumerate(WARSTWY, 1):
                d.set_band_description(i, n)
    return meta, tab


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    metas, taby = [], []
    for n in PLIKI:
        p = TIFY / n
        if not p.exists():
            print("brak pliku:", n)
            continue
        t = time.time()
        print("licze:", n, flush=True)
        try:
            m, tb = analizuj(p)
        except Exception as e:
            print("  BLAD:", repr(e))
            continue
        metas.append(m)
        taby.append(tb)
        json.dump(metas, open(OUT / "metadane.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
        pd.concat(taby).to_csv(OUT / "widma_pasma.csv", index=False)
        print(f"  gotowe ({time.time() - t:.0f} s)", flush=True)
    print("Koniec. Wyniki:", OUT)