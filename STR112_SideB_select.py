#!/usr/bin/env python3
"""CBS STR-112 side B selector and plotter.

Reads sideb_results.csv from STR112_SideB_batch.py, drops the tracks that should not be trusted and plots the
fitted HTA and VTA against groove radius, with the tonearm tracking error for comparison.

    python STR112_SideB_select.py sideb_results.csv --out sideb_angles.png [--max-lat-db 15] [--max-vert-db 9]
                           [--max-spread 0.25] [--min-gain 40] [--diagnostics]

Default output: only the formula angles (the main result). --diagnostics adds the engine fits and the SRA panel.

Selection rules (all can be changed on the command line):
  * the highest bands are left out: lateral above --max-lat-db (default 15, so only +18 goes), vertical above
    --max-vert-db (default 12, so +15 and up would go; the record has none);
  * a band is left out when the IMD of its two excerpts differs by more than --max-spread (relative std), or
    when the correction removes less than --min-gain percent of the input IMD (the model does not describe it);
  * lateral bands inform HTA, vertical bands inform VTA. Each angle is plotted from its own band type only.

License: PolyForm Noncommercial 1.0.0 (same as the simulator app).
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
            for k in ("radius_mm", "peak_vel_cms", "amp_fs", "cal_cms", "arm_err", "imd_in_L", "imd_in_R", "exc_spread"):
                r[k] = float(r[k])
            for k in ("sra_err", "vta_err", "hta", "imd_out_L", "imd_out_R", "imd_m05", "imd_p05"):   # engine fit: optional
                r[k] = float(r[k]) if r.get(k) not in (None, "") else None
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
    if r["sra_err"] is None:                       # no engine fit in this results file: only the level and spread rules
        return ""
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


def hta_group_signs(outer, inner, terr_outer, terr_inner):
    """Signs of the lateral HTA sizes. The outer bands (400 Hz, 128 to 138 mm) always have a numerically larger HTA than
    the inner bands (200 Hz, 89 to 100 mm), whatever the signs: 4/2, 2/0, 1/-1 and -1/-3 are all possible. Each group
    has one sign, and the signed values must satisfy min(outer) > max(inner). Of the combinations that do, the one whose
    outer-minus-inner difference is closest to the arm geometry's is taken (the arm only enters through that difference,
    never through the sign of a band). Returns (sign outer, sign inner, other valid combinations)."""
    o, i = np.asarray(outer, float), np.asarray(inner, float)
    want = float(np.mean(terr_outer) - np.mean(terr_inner))
    ok = []
    for so, si in ((1.0, -1.0), (1.0, 1.0), (-1.0, -1.0)):
        if (so * o).min() > (si * i).max():
            ok.append((abs(float(np.mean(so * o) - np.mean(si * i)) - want), so, si))
    ok.sort()
    return ok[0][1], ok[0][2], [(so, si) for _, so, si in ok[1:]]


def fit_yaw_offset(sizes, terr):
    """Cartridge yaw offset c [deg] such that the HTA at each radius is c + (arm tracking error there).

    The formula gives only the size |HTA| of each lateral band. The tracking error of the arm falls from the outer to
    the inner groove (about +1.2 deg at 138 mm to -1.0 deg at 100 mm for the SME V), and a yaw offset moves the whole
    curve up or down, so the HTA is always larger at the outer radius than at the inner one: 4/2, 2/0, 1/-1 or -1/-3
    are all possible. One number c is fitted to the measured sizes (least squares over a fine grid, so the global
    minimum is found). Returns (c, rms of |c + terr| - size, alternative c or None)."""
    sizes, terr = np.asarray(sizes, float), np.asarray(terr, float)
    cs = np.arange(-12.0, 12.0 + 1e-9, 0.005)
    cost = ((np.abs(cs[:, None] + terr[None, :]) - sizes[None, :]) ** 2).sum(axis=1)
    i = int(np.argmin(cost))
    far = np.abs(cs - cs[i]) > 0.5
    j = int(np.argmin(np.where(far, cost, np.inf)))
    alt = float(cs[j]) if cost[j] < 2.0 * cost[i] + 0.02 * len(sizes) else None      # a second fit about as good
    return float(cs[i]), float(np.sqrt(cost[i] / len(sizes))), alt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--out", default="sideb_angles.png")
    ap.add_argument("--max-lat-db", type=int, default=15)
    ap.add_argument("--max-vert-db", type=int, default=12)
    ap.add_argument("--max-spread", type=float, default=0.25)
    ap.add_argument("--min-gain", type=float, default=40.0)
    ap.add_argument("--cut-vta", type=float, default=16.5, help="reference VTA (the record cut), deg; plotted VTA = this + deviation")
    ap.add_argument("--cut-hta", type=float, default=0.0, help="reference HTA, deg; plotted HTA = this + deviation")
    ap.add_argument("--yaw-offset", default="fit",
                    help="what-if: turn the cartridge by this many degrees. A number is added to every lateral HTA value and "
                         "to the fitted curve (0 or 'fit' = as measured). The signs themselves follow from the rule that "
                         "the outer (400 Hz) bands are always numerically larger than the inner (200 Hz) bands")
    ap.add_argument("--method", choices=("gust", "groove"), default="gust",
                    help="gust: angles from the FM formula of White and Gust (fast, the default). groove: angles from the "
                         "groove-model fit (needs a results file made with the engine fit)")
    ap.add_argument("--diagnostics", action="store_true",
                    help="also draw the engine fits (joint, left, right, average), the omitted bands and the SRA panel")
    ap.add_argument("--arm", default="233.15,215.35,23.64",
                    help="tonearm for the tracking-error curve: effective length, pivot-spindle distance [mm], offset angle [deg]")
    a = ap.parse_args(argv)
    rows = load(a.csv)
    chan = load_channels(a.csv)
    has_fit = all(r["sra_err"] is not None for r in rows)
    if a.method == "groove" and not has_fit:
        print("(no engine fit in this results file, so the groove model result is not available: showing the Gust FM formula. "
              "Run the analysis with the groove model method.)")
        a.method = "gust"
    groove = a.method == "groove"
    if groove:
        a.diagnostics = True
    if a.diagnostics and not has_fit:
        print("(no engine fit in this results file, so no diagnostics: run the analysis with the engine fit ticked)")
        a.diagnostics = False
    for r in rows:
        r["why"] = verdict(r, a)
        r["top"] = r["band_db"] > (a.max_lat_db if r["modulation"] == "lateral" else a.max_vert_db)
        c = chan.get(r["no"])
        key0 = "hta" if r["modulation"] == "lateral" else "vta_err"
        r["main_joint"] = r[key0] if r[key0] is not None else float("nan")
        if c:
            r["main_L"], r["main_R"] = c["L"], c["R"]
            r["main_avg"] = 0.5 * (c["L"] + c["R"])
    # lateral signs: one sign per group, outer (400 Hz) always numerically larger than inner (200 Hz)
    for r in rows:
        r["model_hta"] = None
    lat_fit = [r for r in rows if r["modulation"] == "lateral" and r["formula"] is not None and not r["top"]]
    yaw, yaw_rms, yaw_alt, yaw_note = 0.0, None, None, ""
    turn = 0.0 if a.yaw_offset.strip().lower() == "fit" else float(a.yaw_offset)      # what-if shift of every lateral value
    lo_ = [r for r in lat_fit if r["tones"].startswith("400")]
    li_ = [r for r in lat_fit if not r["tones"].startswith("400")]
    gs = {}
    if lo_ and li_:
        so, si, alt_c = hta_group_signs([r["formula"] for r in lo_], [r["formula"] for r in li_],
                                        [r["arm_err"] for r in lo_], [r["arm_err"] for r in li_])
        gs = {id(r): so for r in lo_}
        gs.update({id(r): si for r in li_})
        sig = np.array([gs[id(r)] * r["formula"] for r in lat_fit])
        te = np.array([r["arm_err"] for r in lat_fit])
        yaw = float(np.mean(sig - te))
        yaw_rms = float(np.sqrt(np.mean((sig - yaw - te) ** 2)))
        if alt_c:
            yaw_alt = 1.0
    elif lat_fit:
        yaw_note = "both the 400 Hz (outer) and 200 Hz (inner) lateral bands are needed to set the signs: all shown positive"
    for r in rows:
        if r["formula"] is None:
            continue
        if r["modulation"] == "lateral":
            r["model_hta"] = yaw + turn + r["arm_err"]
            sg = gs.get(id(r), 1.0)
            sh = turn
        else:
            sg, sh = 1.0, 0.0
        r["f_all"], r["f_L"], r["f_R"] = sg * r["formula"] + sh, sg * r["formula_L"] + sh, sg * r["formula_R"] + sh
    print(" row  tones      mod       dB  R[mm]   main angle [deg]: joint   left  right  avg    arm   formula (L, R)     IMD in -> out [%]  note")
    for r in rows:
        lr = ("%+6.2f %+6.2f %+6.2f" % (r["main_L"], r["main_R"], r["main_avg"])) if "main_L" in r else "     -      -      -"
        fm = ("%+5.2f (%+5.2f, %+5.2f)" % (r["f_all"], r["f_L"], r["f_R"])) if "f_all" in r else "         -          "
        i_out = ("%5.2f" % (0.5 * (r["imd_out_L"] + r["imd_out_R"]))) if r["imd_out_L"] is not None else "    -"
        print("%4d  %-9s %-9s %+3d  %5.0f   %-9s       %+6.2f  %s  %+5.2f  %s  %5.2f -> %s   %s" % (
            r["no"], r["tones"], r["modulation"], r["band_db"], r["radius_mm"],
            "HTA" if r["modulation"] == "lateral" else "VTA err", np.nan_to_num(r["main_joint"]), lr, r["arm_err"], fm,
            0.5 * (r["imd_in_L"] + r["imd_in_R"]), i_out, r["why"]))
    lat = [r for r in rows if r["modulation"] == "lateral"]
    ver = [r for r in rows if r["modulation"] == "vertical"]
    ok_lat = [r for r in lat if not r["why"]]
    ok_ver = [r for r in ver if not r["why"]]

    from matplotlib.figure import Figure          # no pyplot: no global backend, so it also works inside Spyder

    # ---------------- main result: formula angles ----------------
    main_rows = [r for r in rows if "f_all" in r and not r["top"]]
    fl = [r for r in main_rows if r["modulation"] == "lateral"]
    fv = [r for r in main_rows if r["modulation"] == "vertical"]
    yaw_plot, turn_plot = yaw, turn
    if groove:
        gl_ok = [r for r in ok_lat]
        print("\nMAIN RESULT (groove model fit: the contact model is searched for the SRA, VTA and HTA that reproduce the measured IMD)")
        if ok_ver:
            v = np.array([r["main_joint"] for r in ok_ver])
            print("  VTA deviation (playback - reference), %d vertical bands: mean %+.2f deg, range %+.2f .. %+.2f, std %.2f"
                  % (len(v), v.mean(), v.min(), v.max(), v.std()))
            print("  -> VTA = %.1f + %.2f = %.2f deg (reference %.1f)" % (a.cut_vta, v.mean(), a.cut_vta + v.mean(), a.cut_vta))
            for tone in ("400+4000", "200+4000"):
                vv = [r["main_joint"] for r in ok_ver if r["tones"] == tone]
                if vv:
                    print("     %s: mean %+.2f (%d bands)" % (tone, np.mean(vv), len(vv)))
            print("  SRA error (diagnostic, should not change with level): mean %+.2f deg" % np.mean([r["sra_err"] for r in ok_ver]))
        if gl_ok:
            print("  HTA (right channel leads positive), %d lateral bands:" % len(gl_ok))
            te_ = np.array([r["arm_err"] for r in gl_ok])
            hs_ = np.array([r["main_joint"] for r in gl_ok])
            yaw_g = float(np.mean(hs_ - te_))
            rms_g = float(np.sqrt(np.mean((hs_ - yaw_g - te_) ** 2)))
            for r in gl_ok:
                print("     row %2d  %s +%d dB  %5.1f mm  HTA %+5.2f   model %+5.2f  (arm only %+5.2f)" % (
                    r["no"], r["tones"], r["band_db"], r["radius_mm"], a.cut_hta + r["main_joint"],
                    a.cut_hta + yaw_g + r["arm_err"], a.cut_hta + r["arm_err"]))
            print("  cartridge yaw offset c = %+.2f deg (curve: c + arm tracking error), misfit rms %.2f deg" % (yaw_g, rms_g))
            yaw_plot, turn_plot = yaw_g, 0.0
        print("\nFor comparison, the Gust FM formula:")
    print("\n%s (formula from raw IMD; upper bound; lateral signs: outer larger than inner)" % ("GUST FM FORMULA" if groove else "MAIN RESULT"))
    if fv:
        v = np.array([r["f_all"] for r in fv])
        print("  VTA deviation (playback - reference), %d vertical bands: mean %+.2f deg, range %+.2f .. %+.2f, std %.2f"
              % (len(v), v.mean(), v.min(), v.max(), v.std()))
        print("  %s VTA = %.1f + %.2f = %.2f deg (reference %.1f)" % ("Gust:" if groove else "->", a.cut_vta, v.mean(), a.cut_vta + v.mean(), a.cut_vta))
        for tone in ("400+4000", "200+4000"):
            vv = [r["f_all"] for r in fv if r["tones"] == tone]
            if vv:
                print("     %s: mean %+.2f (%d bands)" % (tone, np.mean(vv), len(vv)))
    if fl:
        print("  HTA (right channel leads positive), %d lateral bands:" % len(fl))
        for r in fl:
            print("     row %2d  %s +%d dB  %5.1f mm  HTA %+5.2f (L %+5.2f, R %+5.2f)   model %+5.2f  (arm only %+5.2f)" % (
                r["no"], r["tones"], r["band_db"], r["radius_mm"], a.cut_hta + r["f_all"], a.cut_hta + r["f_L"],
                a.cut_hta + r["f_R"], a.cut_hta + r["model_hta"], a.cut_hta + r["arm_err"]))
        print("  %s = %+.2f deg (curve: c + arm tracking error; outer larger than inner)%s" % (
            "Gust: yaw offset" if groove else "cartridge yaw offset c", yaw + turn,
            "" if yaw_rms is None else ", size misfit rms %.2f deg" % yaw_rms))
        if yaw_alt is not None:
            print("  note: the sizes also allow another sign combination (same sign in both groups); the one closest to the arm geometry is shown")
        if yaw_note:
            print("  note: " + yaw_note)

    if groove:                      # the table and the markers follow the groove model: kept bands, engine values
        fl = [r for r in ok_lat]
        fv = [r for r in ok_ver]
        for r in fl + fv:
            r["f_all"] = r["main_joint"]
            r["f_L"] = r.get("main_L", r["main_joint"])
            r["f_R"] = r.get("main_R", r["main_joint"])
            if r["modulation"] == "lateral":
                r["model_hta"] = yaw_plot + r["arm_err"]
    # result table: one line per band, written next to the plot as CSV
    import os
    tab = os.path.splitext(a.out)[0] + "_table.csv"
    with open(tab, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "tones", "modulation", "level_dB", "radius_mm", "angle", "deviation_deg", "deviation_left_deg",
                    "deviation_right_deg", "arm_theory_HTA_deg", "model_HTA_deg", "absolute_angle_deg", "absolute_left_deg", "absolute_right_deg"])
        for r in sorted(fl + fv, key=lambda r: (r["modulation"], r["no"])):
            lat_ = r["modulation"] == "lateral"
            o = a.cut_hta if lat_ else a.cut_vta
            w.writerow([r["no"], r["tones"], r["modulation"], r["band_db"], "%.0f" % r["radius_mm"],
                        "HTA" if lat_ else "VTA", "%.2f" % r["f_all"], "%.2f" % r["f_L"], "%.2f" % r["f_R"],
                        "%.2f" % (a.cut_hta + r["arm_err"]) if lat_ else "",
                        "%.2f" % (a.cut_hta + r["model_hta"]) if lat_ else "",
                        "%.2f" % (o + r["f_all"]), "%.2f" % (o + r["f_L"]), "%.2f" % (o + r["f_R"])])
    print("  table written to", tab)

    npan = 3 if a.diagnostics else 2
    fig = Figure(figsize=(17 if a.diagnostics else 11.5, 4.8))
    ax = fig.subplots(1, npan)
    rr = np.linspace(60, 146, 200)
    l_eff, d_piv, off = [float(v) for v in a.arm.split(",")]
    arm = np.degrees(np.arcsin((rr * rr + l_eff ** 2 - d_piv ** 2) / (2 * rr * l_eff))) - off
    G = "tab:green"
    for k, (rows_all, rows_ok, key, title, ylab, fm_rows) in enumerate((
            (lat, ok_lat, "hta", "HTA from lateral bands", "HTA [deg]  (+ = right channel leads)", fl),
            (ver, ok_ver, "vta_err", "VTA from vertical bands", "VTA [deg]  (reference + deviation)", fv))):
        a_ = ax[k]
        o = a.cut_hta if key == "hta" else a.cut_vta
        if key == "hta":
            a_.plot(rr, o + arm, color="0.6", lw=1.5, label="tonearm tracking error (SME V)")
            if abs(yaw_plot + turn_plot) > 0.005:
                a_.plot(rr, o + yaw_plot + turn_plot + arm, color=G, lw=1.2, ls="--",
                        label="fitted: yaw offset %+.2f + tracking error" % (yaw_plot + turn_plot))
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
        for r in ([] if groove else fm_rows):       # formula result: left-right spread as a thin bar, joint value as the diamond
            a_.plot([r["radius_mm"]] * 2, [o + r["f_L"], o + r["f_R"]], "-", color=G, lw=1.2, alpha=0.7, zorder=3)
            a_.plot(r["radius_mm"], o + r["f_all"], "D", color=G, ms=9, mec="k", mew=0.8, zorder=4)
            a_.annotate("+%d" % r["band_db"], (r["radius_mm"], o + r["f_all"]), textcoords="offset points",
                        xytext=(7, 4), fontsize=7)
        if not groove:
            a_.plot([], [], "D", color=G, mec="k", label="formula from raw IMD" + (" (size; outer larger than inner)" if k == 0 else ""))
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
            m = np.mean([r["f_all"] for r in fv])             # groove mode: engine values of the kept bands
            a_.axhline(o + m, color=G, lw=1, ls=":")
            a_.text(0.02, 0.10, "mean VTA %.2f deg  (= %.1f + %.2f)" % (o + m, o, m),
                    transform=a_.transAxes, fontsize=11, color="darkgreen")
            a_.set_ylim(o - 0.5, o + max(5.0, max(r["f_all"] for r in fv) + 0.8))
        a_.set_xlabel("groove radius [mm]")
        a_.set_ylabel(ylab)
        a_.set_title(title + (" (groove model fit)" if groove else " (Gust FM formula)"))
        a_.grid(alpha=0.25)
        a_.legend(fontsize=7, loc="upper left" if key == "hta" else ("lower right" if a.diagnostics else "upper right"))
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
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    import os as _os
    _name = _os.path.basename(a.csv)
    for _suf in ("_results.csv", ".csv"):
        if _name.endswith(_suf):
            _name = _name[:-len(_suf)]
            break
    fig.text(0.5, 0.012, _name, ha="center", va="bottom", fontsize=9)
    fig.savefig(a.out, dpi=150)
    print("\nplot written to", a.out)


if __name__ == "__main__":
    main()
