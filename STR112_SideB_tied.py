#!/usr/bin/env python3
"""Vertical bands refitted with SRA error tied to VTA error (the whole cartridge tilted as one), for several
assumed stylus contact lengths. Shows how much of the VTA-against-radius trend depends on the fit freedom
and on the assumed contact line.   python STR112_SideB_tied.py side_b.wav --joint sideb_results.csv --out STR112_SideB_tied.csv
License: PolyForm Noncommercial 1.0.0 (same as the simulator app)."""
import argparse, csv, os
from multiprocessing import Pool
import numpy as np
from scipy.optimize import minimize_scalar
import STR112_SideB_batch as sb

def job(a):
    app, wav, trk, t0, t1, L, hta = a
    sb.CONTACT_L = L
    ns = sb.load_engine(app); fs, x = sb.read_wav(wav)
    b = sb.Band(ns, x, fs, trk, t0, t1)
    f = lambda v: float(b.score([v, v, hta]).mean())
    r = minimize_scalar(f, bounds=(-2.0, 8.0), method="bounded", options=dict(xatol=0.1, maxiter=14))
    sc = b.score([r.x, r.x, hta]).mean(axis=0)
    return dict(no=b.no, radius_mm=b.rad * 1e3, contact_um=L, vta_tied=round(float(r.x), 2),
                imd_L=round(float(sc[0]), 2), imd_R=round(float(sc[1]), 2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("wav"); ap.add_argument("--joint", default="sideb_results.csv")
    ap.add_argument("--app", default=None, help="the simulator file; found automatically in this folder if left out")
    ap.add_argument("--out", default="STR112_SideB_tied.csv"); ap.add_argument("--lengths", default="30,38,45")
    ap.add_argument("--jobs", type=int, default=2); a = ap.parse_args()
    a.app = a.app or sb.find_engine()
    fs, x = sb.read_wav(a.wav); bands = sb.locate_bands(x, fs)
    joint = {int(r["no"]): r for r in csv.DictReader(open(a.joint))}
    todo = [(a.app, a.wav, trk, t0, t1, float(L), float(joint[trk[0]]["hta"]))
            for L in a.lengths.split(",") for trk, t0, t1 in bands
            if trk[2] == "vertical" and trk[0] in joint]
    with open(a.out, "w", newline="") as fh, Pool(a.jobs) as pool:
        w = csv.DictWriter(fh, fieldnames=["no", "radius_mm", "contact_um", "vta_tied", "imd_L", "imd_R"]); w.writeheader()
        for row in pool.imap_unordered(job, todo):
            w.writerow(row); fh.flush()
            print("row %2d R=%3.0f mm L=%2d um: VTA error %+.2f  IMD %.2f/%.2f" % (row["no"], row["radius_mm"], row["contact_um"], row["vta_tied"], row["imd_L"], row["imd_R"]), flush=True)
