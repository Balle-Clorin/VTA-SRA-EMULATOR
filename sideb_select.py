#!/usr/bin/env python3
"""CBS STR-112 side B selector and plotter.

Reads sideb_results.csv from sideb_batch.py, drops the tracks that should not be trusted and plots the
fitted HTA and VTA against groove radius, with the tonearm tracking error for comparison.

    python sideb_select.py sideb_results.csv --out sideb_angles.png [--max-lat-db 12] [--max-vert-db 9]
                           [--max-spread 0.25] [--min-gain 40] [--diagnostics]

Default output: only the formula angles (the main result). --diagnostics adds the engine fits and the SRA panel.

Selection rules (all can be changed on the command line):
  * the highest bands are left out: lateral above --max-lat-db (default 12, so +15 and +18 go), vertical above
    --max-vert-db (default 12, so +15 and up would go; the record has none);
  * a band is left out when the IMD of its two excerpts differs by more than --max-spread (relative std), or
    when the correction removes less than --min-gain percent of the input IMD (the model does not describe it);
  * lateral bands inform HTA, vertical bands inform VTA. Each angle is plotted from its own band type only.

License: PolyForm Noncommercial 1.0.0 (same as app.py).
"""
import argparse
import csv

import numpy as np


def load(path):
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            for k in ("no", "band_db"):
                r[k] = int(r[k])
            for k in ("formula", "formula_L", "formula_R"):
                r[k] = float(r[k]) if r.get(k) not in (None, "") else None
            for k in ("radius_mm", "peak_vel_cms", "amp_fs", "cal_cms", "sra_err", "vta_err", "hta", "arm_err",
                      "imd_in_L", "imd_in_R", "imd_out_L", "imd_out_R", "imd_m05", "imd_p05", "exc_spread"):
                r[k] = float(r[k])
            rows.append(r)
    return sorted(rows, key=lambda r: r["no"])


def load_channels(path):
    import os
    out = {}
    base = os.path.splitext(path)[0] + "_channels.csv"
    if os.path.exists(base):
        with open(base, newline="") as fh:
            for r in csv.DictReader(fh):
                out[int(r["no"])] = dict(L=float(r["L"]), R=float(r["R"]), L_imd=float(r["L_imd"]),
                                         R_imd=float(r["R_imd"]), L_edge=int(r["L_edge"]), R_edge=int(r["R_edge"]))
    return out


def verdict(r, a):
    lim = a.max_lat_db if r["modulation"] == "lateral" else a.max_vert_db
    if r["band_db"] > lim:
        return "omitted: level +%d dB (mistracking risk)" % r["band_db"]
    if r["exc_spread"] > a.max_spread:
        return "omitted: excerpts disagree (%.0f %%)" % (100 * r["exc_spread"])
    if r["modulation"] == "vertical" and (r["sra_err"] >= 13.9 or r["vta_err"] >= 7.9) or abs(r["hta"]) >= 2.9:
        return "omitted: a fitted angle sits at the edge of the search range"
    i_in = 0.5 * (r["imd_in_L"] + r["imd_in_R"])
    i_out = 0.5 * (r["imd_out_L"] + r["imd_out_R"])
    gain = 100.0 * (1.0 - i_out / max(i_in, 1e-9))
    if gain < a.min_gain:
        return "omitted: correction removes only %.0f %%" % gain
    return ""


def weighted_fit(x, y, w):
    """Weighted straight line y = a + b x (w = 1/IMD after correction). Returns a, b."""
    A = np.vstack([np.ones_like(x), x]).T * np.sqrt(w)[:, None]
    sol, *_ = np.linalg.lstsq(A, y * np.sqrt(w), rcond=None)
    return float(sol[0]), float(sol[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--out", default="sideb_angles.png")
    ap.add_argument("--max-lat-db", type=int, default=12)
    ap.add_argument("--max-vert-db", type=int, default=12)
    ap.add_argument("--max-spread", type=float, default=0.25)
    ap.add_argument("--min-gain", type=float, default=40.0)
    ap.add_argument("--cut-vta", type=float, default=16.5, help="reference VTA (the record cut), deg; plotted VTA = this + deviation")
    ap.add_argument("--cut-hta", type=float, default=0.0, help="reference HTA, deg; plotted HTA = this + deviation")
    ap.add_argument("--diagnostics", action="store_true",
                    help="also draw the engine fits (joint, left, right, average), the omitted bands and the SRA panel")
    a = ap.parse_args()
    rows = load(a.csv)
    chan = load_channels(a.csv)
    for r in rows:
        r["why"] = verdict(r, a)
        r["top"] = r["band_db"] > (a.max_lat_db if r["modulation"] == "lateral" else a.max_vert_db)
        if r["formula"] is not None:
            sg = -1.0 if (r["modulation"] == "lateral" and r["arm_err"] < 0) else 1.0   # lateral: sign from arm theory
            r["f_all"], r["f_L"], r["f_R"] = sg * r["formula"], sg * r["formula_L"], sg * r["formula_R"]
        c = chan.get(r["no"])
        key0 = "hta" if r["modulation"] == "lateral" else "vta_err"
        r["main_joint"] = r[key0]
        if c:
            r["main_L"], r["main_R"] = c["L"], c["R"]
            r["main_avg"] = 0.5 * (c["L"] + c["R"])
    print(" row  tones      mod       dB  R[mm]   main angle [deg]: joint   left  right  avg    arm   formula (L, R)     IMD in -> out [%]  note")
    for r in rows:
        lr = ("%+6.2f %+6.2f %+6.2f" % (r["main_L"], r["main_R"], r["main_avg"])) if "main_L" in r else "     -      -      -"
        fm = ("%+5.2f (%+5.2f, %+5.2f)" % (r["f_all"], r["f_L"], r["f_R"])) if "f_all" in r else "         -          "
        print("%4d  %-9s %-9s %+3d  %5.0f   %-9s       %+6.2f  %s  %+5.2f  %s  %5.2f -> %5.2f   %s" % (
            r["no"], r["tones"], r["modulation"], r["band_db"], r["radius_mm"],
            "HTA" if r["modulation"] == "lateral" else "VTA err", r["main_joint"], lr, r["arm_err"], fm,
            0.5 * (r["imd_in_L"] + r["imd_in_R"]), 0.5 * (r["imd_out_L"] + r["imd_out_R"]), r["why"]))
    lat = [r for r in rows if r["modulation"] == "lateral"]
    ver = [r for r in rows if r["modulation"] == "vertical"]
    ok_lat = [r for r in lat if not r["why"]]
    ok_ver = [r for r in ver if not r["why"]]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ---------------- main result: formula angles ----------------
    main_rows = [r for r in rows if "f_all" in r and not r["top"]]
    fl = [r for r in main_rows if r["modulation"] == "lateral"]
    fv = [r for r in main_rows if r["modulation"] == "vertical"]
    print("\nMAIN RESULT (formula from raw IMD; upper bound; lateral sign from arm theory)")
    if fv:
        v = np.array([r["f_all"] for r in fv])
        print("  VTA deviation (playback - reference), %d vertical bands: mean %+.2f deg, range %+.2f .. %+.2f, std %.2f"
              % (len(v), v.mean(), v.min(), v.max(), v.std()))
        print("  -> VTA = %.1f + %.2f = %.2f deg (reference %.1f)" % (a.cut_vta, v.mean(), a.cut_vta + v.mean(), a.cut_vta))
        for tone in ("400+4000", "200+4000"):
            vv = [r["f_all"] for r in fv if r["tones"] == tone]
            if vv:
                print("     %s: mean %+.2f (%d bands)" % (tone, np.mean(vv), len(vv)))
    if fl:
        print("  HTA (right channel leads positive), %d lateral bands:" % len(fl))
        for r in fl:
            print("     row %2d  %s +%d dB  %5.1f mm  HTA %+5.2f (L %+5.2f, R %+5.2f)   arm theory %+5.2f" % (
                r["no"], r["tones"], r["band_db"], r["radius_mm"], a.cut_hta + r["f_all"], a.cut_hta + r["f_L"],
                a.cut_hta + r["f_R"], a.cut_hta + r["arm_err"]))
        d = np.array([abs(r["f_all"]) - abs(r["arm_err"]) for r in fl])
        print("  size of HTA minus size of arm error: mean %+.2f deg, rms %.2f deg" % (d.mean(), np.sqrt((d ** 2).mean())))

    # result table: one line per band, written next to the plot as CSV
    import os
    tab = os.path.splitext(a.out)[0] + "_table.csv"
    with open(tab, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "tones", "modulation", "level_dB", "radius_mm", "angle", "deviation_deg", "deviation_left_deg",
                    "deviation_right_deg", "arm_theory_HTA_deg", "absolute_angle_deg", "absolute_left_deg", "absolute_right_deg"])
        for r in sorted(fl + fv, key=lambda r: (r["modulation"], r["no"])):
            lat_ = r["modulation"] == "lateral"
            o = a.cut_hta if lat_ else a.cut_vta
            w.writerow([r["no"], r["tones"], r["modulation"], r["band_db"], "%.0f" % r["radius_mm"],
                        "HTA" if lat_ else "VTA", "%.2f" % r["f_all"], "%.2f" % r["f_L"], "%.2f" % r["f_R"],
                        "%.2f" % (a.cut_hta + r["arm_err"]) if lat_ else "",
                        "%.2f" % (o + r["f_all"]), "%.2f" % (o + r["f_L"]), "%.2f" % (o + r["f_R"])])
    print("  table written to", tab)

    npan = 3 if a.diagnostics else 2
    fig, ax = plt.subplots(1, npan, figsize=(17 if a.diagnostics else 11.5, 4.8))
    rr = np.linspace(60, 146, 200)
    l_eff, d_piv, off = 233.15, 215.35, 23.64
    arm = np.degrees(np.arcsin((rr * rr + l_eff ** 2 - d_piv ** 2) / (2 * rr * l_eff))) - off
    G = "tab:green"
    for k, (rows_all, rows_ok, key, title, ylab, fm_rows) in enumerate((
            (lat, ok_lat, "hta", "HTA from lateral bands", "HTA [deg]  (+ = right channel leads)", fl),
            (ver, ok_ver, "vta_err", "VTA from vertical bands", "VTA [deg]  (reference + deviation)", fv))):
        a_ = ax[k]
        o = a.cut_hta if key == "hta" else a.cut_vta
        if key == "hta":
            a_.plot(rr, o + arm, color="0.6", lw=1.5, label="tonearm tracking error (SME V)")
        a_.axhline(o, color="0.8", lw=0.8)
        if a.diagnostics:
            for r in rows_all:
                kept = not r["why"]
                col = ("tab:blue" if r["tones"].startswith("400") else "tab:red") if kept else "0.55"
                if "main_L" in r:
                    a_.plot([r["radius_mm"]] * 2, [o + r["main_L"], o + r["main_R"]], "-", color=col, lw=0.8, alpha=0.6)
                    a_.plot(r["radius_mm"], o + r["main_L"], "<", color=col, ms=6, mfc=col if kept else "none")
                    a_.plot(r["radius_mm"], o + r["main_R"], ">", color=col, ms=6, mfc=col if kept else "none")
                    a_.plot(r["radius_mm"], o + r["main_avg"], "s", color=col, ms=6, mfc=col if kept else "none")
                a_.plot(r["radius_mm"], o + r["main_joint"], "o", color=col, ms=9, mfc=col if kept else "none",
                        mec="k" if kept else col, mew=1.2)
            if len(rows_ok) >= 3:
                x = np.array([r["radius_mm"] for r in rows_ok])
                y = o + np.array([r["main_joint"] for r in rows_ok])
                w = 1.0 / np.maximum([0.5 * (r["imd_out_L"] + r["imd_out_R"]) for r in rows_ok], 0.3)
                c0, c1 = weighted_fit(x, y, np.array(w))
                xs = np.array([x.min() - 5, x.max() + 5])
                a_.plot(xs, c0 + c1 * xs, "k--", lw=1, label="engine fit: weighted line (kept bands)")
        for r in fm_rows:       # formula result: left-right spread as a thin bar, joint value as the diamond
            a_.plot([r["radius_mm"]] * 2, [o + r["f_L"], o + r["f_R"]], "-", color=G, lw=1.2, alpha=0.7, zorder=3)
            a_.plot(r["radius_mm"], o + r["f_all"], "D", color=G, ms=9, mec="k", mew=0.8, zorder=4)
            a_.annotate("+%d" % r["band_db"], (r["radius_mm"], o + r["f_all"]), textcoords="offset points",
                        xytext=(7, 4), fontsize=7)
        a_.plot([], [], "D", color=G, mec="k", label="formula from raw IMD" + (" (size; sign from arm)" if k == 0 else ""))
        a_.plot([], [], "-", color=G, lw=1.2, label="formula, left to right channel")
        if a.diagnostics:
            a_.plot([], [], "o", color="0.3", mec="k", ms=9, label="engine joint fit")
            a_.plot([], [], "<", color="0.3", label="engine, left channel")
            a_.plot([], [], ">", color="0.3", label="engine, right channel")
            a_.plot([], [], "s", color="0.3", label="engine, average of L and R")
            a_.plot([], [], "o", color="tab:blue", label="400+4000 (kept)")
            a_.plot([], [], "o", color="tab:red", label="200+4000 (kept)")
            a_.plot([], [], "o", mfc="none", color="0.55", label="omitted by the engine rules")
        if key == "vta_err" and fv:
            m = np.mean([r["f_all"] for r in fv])
            a_.axhline(o + m, color=G, lw=1, ls=":")
            a_.text(0.02, 0.04, "mean VTA %.2f deg  (= %.1f + %.2f)" % (o + m, o, m),
                    transform=a_.transAxes, fontsize=8, color="darkgreen")
            a_.set_ylim(o - 0.5, o + max(5.0, max(r["f_all"] for r in fv) + 0.8))
        a_.set_xlabel("groove radius [mm]")
        a_.set_ylabel(ylab)
        a_.set_title(title)
        a_.grid(alpha=0.25)
        a_.legend(fontsize=7, loc="lower right" if key == "hta" else "upper right")
    if a.diagnostics:
        a3 = ax[2]
        for tone, col in (("400+4000", "tab:blue"), ("200+4000", "tab:red")):
            pts = sorted((r["band_db"], r["sra_err"]) for r in ver if r["tones"] == tone)
            if pts:
                a3.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=col, label=tone)
        a3.set_xlabel("band level [dB]")
        a3.set_ylabel("fitted SRA error [deg]")
        a3.set_title("Engine SRA error against level (diagnostic: a real SRA error would not change with level)", fontsize=8)
        a3.set_xticks([6, 9, 12])
        a3.grid(alpha=0.25)
        a3.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print("\nplot written to", a.out)


if __name__ == "__main__":
    main()
