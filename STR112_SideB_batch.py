#!/usr/bin/env python3
"""CBS STR-112 side B batch analyser (core script, REV31 engine).

Splits a recording of side B into its 16 intermodulation bands (rows 2-17 of the table; the 4 kHz
reference tone, row 1, is skipped and the bands are identified by their tones and level steps), calibrates each band from the
White and Gust peak velocity, fits the tip angles that leave the lowest f2 +- f1 sidebands after
correction, and writes one row per band to a CSV file. STR112_SideB_select.py then selects and plots.

    Input: stereo WAV, 8/16/24/32-bit integer or float, any sample rate (tested: 16/48k, 24/48k, 24/96k).

    python STR112_SideB_batch.py side_b.wav --out sideb_results.csv [--tracks 2,3,6] [--jobs 2]

Lateral bands: HTA is fitted (SRA error held at 0, it is almost undetermined in a lateral band).
Vertical bands: VTA, then SRA, then HTA are fitted one after the other, two sweeps.
Results are appended per band, so an interrupted run can be resumed (finished bands are skipped).

License: PolyForm Noncommercial 1.0.0 (same as the simulator app).
"""
import argparse
import csv
import os
import re
import sys
import wave
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import firwin, resample_poly
from scipy.signal.windows import flattop

# ----------------------------------------------------------------------------- track table
# (table row, tone pair f1, modulation, band dB, peak velocity [m/s], groove radius [m])  White and Gust Table 2
TRACKS = [
    (2, 400, "lateral", 6, 0.0563, 0.138), (3, 400, "lateral", 9, 0.0796, 0.135),
    (4, 400, "lateral", 12, 0.1126, 0.132), (5, 400, "lateral", 15, 0.1592, 0.128),
    (6, 400, "lateral", 18, 0.225, 0.123),                      # +18 dB: from Table 2 of the paper
    (7, 400, "vertical", 6, 0.0563, 0.114), (8, 400, "vertical", 9, 0.0796, 0.110),
    (9, 400, "vertical", 12, 0.1126, 0.105),
    (10, 200, "lateral", 6, 0.02815, 0.100), (11, 200, "lateral", 9, 0.03980, 0.097),
    (12, 200, "lateral", 12, 0.05630, 0.094), (13, 200, "lateral", 15, 0.07960, 0.089),
    (14, 200, "lateral", 18, 0.11260, 0.085),                    # +18 dB: velocity computed, radius extrapolated
    (15, 200, "vertical", 6, 0.02815, 0.077), (16, 200, "vertical", 9, 0.03980, 0.072),
    (17, 200, "vertical", 12, 0.05630, 0.067),
]
F2_NOMINAL = 4000.0
SRA_MAX = 14.0                                                 # upper search limit of the SRA error [deg], vertical bands
ARM = dict(l_eff=233.15, d_piv=215.35, offset=23.64)           # SME V, mm and degrees
CUT_SRA, CUT_VTA = 92.0, 16.5                                  # STR-112 cut angles
CONTACT_L, RIDGE_R = 38.0, 2.5                                 # um
RPM = 100.0 / 3.0
REV_S = 60.0 / RPM                                             # 1.8 s


def arm_error(r_mm, l_eff=None, d_piv=None, off=None):
    l_eff = ARM["l_eff"] if l_eff is None else l_eff            # read at call time so that the window can change the arm
    d_piv = ARM["d_piv"] if d_piv is None else d_piv
    off = ARM["offset"] if off is None else off
    q = (r_mm * r_mm + l_eff * l_eff - d_piv * d_piv) / (2.0 * r_mm * l_eff)
    return float(np.degrees(np.arcsin(q)) - off)


# ----------------------------------------------------------------------------- engine from the simulator file
# The simulator file (the Streamlit app). Exact names only, tried in this order in the folder of this script.
ENGINE_FILES = ("112B_VTA_Emulator_search_app.py", "app.py")


def find_engine(folder=None):
    """Full path of the simulator file: the first of ENGINE_FILES that exists next to this script."""
    folder = folder or os.path.dirname(os.path.abspath(__file__))
    for name in ENGINE_FILES:
        p = os.path.join(folder, name)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError("The simulator file was not found. Put %s in the same folder as STR112_SideB_batch.py (%s)."
                            % (" or ".join(ENGINE_FILES), folder))


def load_engine(app_path=None):
    app_path = app_path or find_engine()
    src = open(app_path, encoding="utf-8").read()
    ns = {"np": np, "C45": np.cos(np.radians(45)), "CM": 1e4, "resample_poly": resample_poly, "firwin": firwin,
          "flattop": flattop, "SCRIPT_NAME": "app.py", "REV": 0}

    def cut(a, b):
        return src[src.index(a):src.index(b)]
    exec(cut("def pow2ceil", "def out_weight"), ns)
    exec(cut("def tip_terms", "def solve"), ns)
    exec(cut("# ----------------------------------------------------------------------------- WAV distortion generator",
             "def imd_first_order"), ns)
    exec(cut("def imd_first_order", "def thd_lines"), ns)
    exec(cut("def locate_peak", "def modulation_type"), ns)
    return ns


# ----------------------------------------------------------------------------- segmentation
def read_wav(path):
    """Stereo WAV of any common type: 8/16/24/32-bit integer or 32/64-bit float, any sample rate.
    Returns (fs, x) with x float32, shape (n, 2), full scale = 1.0."""
    from scipy.io import wavfile
    fs, d = wavfile.read(path)
    if d.ndim != 2 or d.shape[1] < 2:
        raise SystemExit("the recording must be a stereo WAV file (found %s)" % (d.shape,))
    d = d[:, :2]
    if d.dtype == np.uint8:
        x = (d.astype(np.float32) - 128.0) / 128.0
    elif d.dtype == np.int16:
        x = d.astype(np.float32) / 32768.0
    elif d.dtype == np.int32:          # 24-bit files arrive left-justified in int32, so the scale is the same
        x = (d.astype(np.float64) / 2147483648.0).astype(np.float32)
    elif d.dtype in (np.float32, np.float64):
        x = d.astype(np.float32)
    else:
        raise SystemExit("unsupported WAV sample type %s" % d.dtype)
    return fs, np.ascontiguousarray(x)


def find_bands(x, fs, thr=0.03, min_len=8.0, step=0.25):
    """Runs of at least min_len seconds in which a 200 or 400 Hz tone is present in the sum or difference."""
    m, d = 0.5 * (x[:, 0] + x[:, 1]), 0.5 * (x[:, 0] - x[:, 1])
    win = int(step * fs)
    nw = len(m) // win
    h = np.hanning(win)
    nfft = 1 << 15
    fr = np.fft.rfftfreq(nfft, 1 / fs)
    act = np.zeros(nw, bool)
    for i in range(nw):
        a = 0.0
        for sig in (m, d):
            sp = np.abs(np.fft.rfft(sig[i * win:(i + 1) * win] * h, nfft)) / h.sum() * 2
            for lo, hi in ((180, 220), (380, 420)):
                a = max(a, float(sp[(fr > lo) & (fr < hi)].max()))
        act[i] = a > thr
    runs, i = [], 0
    while i < nw:
        if act[i]:
            j = i
            while j < nw and act[j]:
                j += 1
            if (j - i) * step > min_len:
                runs.append((i * step, j * step))
            i = j
        else:
            i += 1
    return runs


def classify_runs(x, fs, runs):
    """Tone pair (f1 = 200 or 400 Hz) and modulation (lateral = sum signal, vertical = difference signal) of each run,
    measured in a 4 s excerpt from the middle of the run, plus the f1 amplitude (full scale = 1)."""
    from scipy.signal.windows import flattop as _ft
    info = []
    for t0, t1 in runs:
        dur = t1 - t0
        n = int(min(4.0, max(dur - 1.0, 1.0)) * fs)
        a0 = int((0.5 * (t0 + t1)) * fs) - n // 2
        seg = x[a0:a0 + n]
        w = _ft(len(seg))
        fr = np.fft.rfftfreq(len(seg), 1.0 / fs)
        best = None
        for sig_name, sig in (("lateral", 0.5 * (seg[:, 0] + seg[:, 1])), ("vertical", 0.5 * (seg[:, 0] - seg[:, 1]))):
            S = np.abs(np.fft.rfft(sig * w)) * 2.0 / w.sum()
            for f1, lo, hi in ((400, 380.0, 420.0), (200, 180.0, 220.0)):
                a = float(S[(fr > lo) & (fr < hi)].max())
                if best is None or a > best[0]:
                    best = (a, f1, sig_name)
        info.append(dict(t0=t0, t1=t1, amp=best[0], f1=best[1], mod=best[2]))
    return info


def assign_tracks(info, log=print):
    """Table row of each run. The record holds four groups in this order: lateral 400 Hz (+6..+18 dB), vertical 400 Hz
    (+6..+12), lateral 200 Hz (+6..+18), vertical 200 Hz (+6..+12). Runs are grouped by tone pair and modulation and
    the levels rise with time inside a group. A missing band (the +18 dB bands are often missing because the
    cartridge mistracked there) is recognised by the step in the f1 amplitude, 3 dB per band. Returns a list of
    (TRACKS entry, t0, t1) and writes notes with log()."""
    by_key = {(t[1], t[2], t[3]): t for t in TRACKS}
    groups, cur = [], None
    for r in info:
        key = (r["f1"], r["mod"])
        if cur is None or cur[0] != key:
            cur = (key, [])
            groups.append(cur)
        cur[1].append(r)
    out, seen = [], set()
    for key, runs in groups:
        top = 18 if key[1] == "lateral" else 12
        n_max = (top - 6) // 3 + 1
        if key in seen:
            log("note: a second %d Hz %s group was found; its bands are left out" % key)
            continue
        seen.add(key)
        if len(runs) > n_max:
            raise RuntimeError("found %d %d Hz %s bands but the record has at most %d. Check the recording."
                               % (len(runs), key[0], key[1], n_max))
        a0 = runs[0]["amp"]
        prev = -1
        for i, r in enumerate(runs):
            k = int(round(20.0 * np.log10(max(r["amp"], 1e-9) / max(a0, 1e-9)) / 3.0)) if i else 0
            if k <= prev or 6 + 3 * k > top:
                k = prev + 1                                           # keep the time order whatever the amplitudes say
            if i and abs(20.0 * np.log10(max(r["amp"], 1e-9) / max(a0, 1e-9)) - 3.0 * k) > 1.5:
                log("note: %d Hz %s band at %.0f s: level step is not a multiple of 3 dB, labelled +%d dB" % (key[0], key[1], r["t0"], 6 + 3 * k))
            if k != i:
                log("note: %d Hz %s: a band is missing below +%d dB (level step of %d dB)" % (key[0], key[1], 6 + 3 * k, 3 * (k - prev)))
            prev = k
            trk = by_key.get((key[0], key[1], 6 + 3 * k))
            if trk is None:
                raise RuntimeError("no table row for %d Hz %s +%d dB" % (key[0], key[1], 6 + 3 * k))
            out.append((trk, r["t0"], r["t1"]))
    return out


def locate_bands(x, fs, log=print):
    """Find, classify and label the bands of a recording of side B, whatever bands are missing.
    Returns [(TRACKS entry, t0, t1), ...] in time order."""
    runs = find_bands(x, fs)
    log("found %d bands" % len(runs))
    if not runs:
        raise RuntimeError("no two-tone bands found. Check that the file is side B of the CBS STR-112, not RIAA-equalised.")
    bands = assign_tracks(classify_runs(x, fs, runs), log)
    log("bands identified: " + ", ".join("row %d" % b[0][0] for b in bands))
    return bands


# ----------------------------------------------------------------------------- per-band analysis
class Band:
    def __init__(self, ns, x, fs, trk, t0, t1):
        self.ns, self.fs = ns, fs
        self.no, self.f1, self.mod, self.db, self.pv, self.rad = trk
        self.x = x[int(t0 * fs):int(t1 * fs)]
        self.t0, self.t1 = t0, t1
        self.vrec = 2 * np.pi * self.rad * 1e6 * RPM / 60.0           # um/s
        m, d = 0.5 * (self.x[:, 0] + self.x[:, 1]), 0.5 * (self.x[:, 0] - self.x[:, 1])
        ref = m if self.mod == "lateral" else d
        dur = len(self.x) / fs
        need = REV_S + 0.4
        if dur >= 27.0:                                              # a full band: windows and excerpts at fixed times
            wins = [3.0 + 6.0 * k for k in range(4)]
            self.starts = [6.0, 18.0]                                # excerpt starts inside the band [s]
        else:                                                        # a shortened band (edited recording)
            nwin = max(1, int((dur - 2.0) // 4.0))
            wins = [1.0 + (dur - 3.0) * k / max(nwin - 1, 1) for k in range(nwin)] if nwin > 1 else [max(dur / 2 - 0.5, 0.0)]
            s1 = max(0.5, 0.2 * dur)
            s2 = min(max(s1 + need, 0.6 * dur), dur - 0.3 - need)
            self.starts = [s1, s2]
        amps = []
        for w0 in wins:                                              # 1 s windows through the band
            s = ref[int(w0 * fs):int((w0 + 1.0) * fs)]
            _, a = ns["locate_peak"](s, fs, float(self.f1))
            amps.append(a)
        self.amp = float(np.median(amps))
        self.cal = self.pv / np.sqrt(2.0) * 100.0 / self.amp          # cm/s per wall at 0 dBFS (table value is the source velocity)
        self.xs = [self.x[int(t * fs):int((t + REV_S + 0.4) * fs)].copy() for t in self.starts]
        m0 = int(0.2 * fs)
        self.win = slice(m0, m0 + int(REV_S * fs))

    def tone_freqs(self):
        """Measured frequencies of f1 and f2 (median over the excerpts), from the modulated-axis signal."""
        f1s, f2s = [], []
        for x in self.xs:
            ref = 0.5 * (x[:, 0] + x[:, 1]) if self.mod == "lateral" else 0.5 * (x[:, 0] - x[:, 1])
            f1s.append(self.ns["locate_peak"](ref, self.fs, float(self.f1))[0])
            f2s.append(self.ns["locate_peak"](ref, self.fs, F2_NOMINAL)[0])
        return float(np.median(f1s)), float(np.median(f2s))

    def imd_each(self, y, ch):
        a2, lo, up = self.ns["imd_first_order"](y[self.win, ch], self.fs, float(self.f1), F2_NOMINAL)
        return 100.0 * (lo + up) / a2

    def imd_raw(self):
        v = [[self.imd_each(x, c) for c in (0, 1)] for x in self.xs]
        return np.array(v)                                           # excerpt x channel

    def corrected(self, x, sra_err, vta_err, hta, zen=0.0, passes=3):
        ns = self.ns

        def ex(err, tilt):
            return float(np.degrees(np.arctan(np.tan(np.radians(tilt + err)) - np.tan(np.radians(tilt)))))
        d_eff, e_eff = ex(sra_err, CUT_SRA - 90.0), ex(vta_err, CUT_VTA)
        z = x
        for _ in range(passes):
            o, _ = ns["generate_distortion"](z, self.fs, d_eff, e_eff, CONTACT_L, RIDGE_R, self.vrec, self.cal,
                                             False, "Fast", True, None, hta, zen, 1.0)
            z = x - o
        return z

    def score(self, p):
        """p = (sra_err, vta_err, hta). Mean over excerpts and channels of the sideband sum [%]."""
        v = []
        for x in self.xs:
            z = self.corrected(x, *p)
            v.append([self.imd_each(z, 0), self.imd_each(z, 1)])
        return np.array(v)

    def fit(self):
        p = [0.0, 0.0, 0.0]
        cache = {}

        def f(idx, val):
            q = list(p)
            q[idx] = float(val)
            key = tuple(round(u, 3) for u in q)
            if key not in cache:
                cache[key] = self.score(q)
            return float(cache[key].mean())
        if self.mod == "lateral":
            order, sweeps = [2], 1
            ranges = {2: (-3.0, 3.0)}
        else:
            order, sweeps = [1, 0, 2], 2
            ranges = {0: (-4.0, SRA_MAX), 1: (-2.0, 8.0), 2: (-3.0, 3.0)}
        for _ in range(sweeps):
            for idx in order:
                lo, hi = ranges[idx]
                r = minimize_scalar(lambda v: f(idx, v), bounds=(lo, hi), method="bounded",
                                    options=dict(xatol=0.1, maxiter=14))
                p[idx] = float(r.x)
        sc = self.score(p)
        # sensitivity: sum change for +-0.5 deg in the main angle of this band type
        main = 2 if self.mod == "lateral" else 1
        sens = []
        for dv in (-0.5, 0.5):
            q = list(p)
            q[main] += dv
            sens.append(float(self.score(q).mean()))
        return p, sc, sens


def formula_angles(r):
    """Analytic estimate of the main angle from the raw IMD (phase modulation of f2 by f1):
    sideband sum / f2 = (f2/f1) * dtan * U1 / v,  dtan = tan(playback tilt) - tan(cut tilt) for vertical bands,
    tan(HTA) for lateral bands. U1 is the velocity of the f1 tone along the modulated axis: the source velocity of
    Table 2 of White and Gust (1979), times cos(cut VTA) for the vertical bands (their Table 1: F = (f2/c) dtan cos(cut)
    Vsv for vertical, F = (f2/c) HTA Vsh for lateral). v is the groove speed. It assumes that all the IMD comes from that one angle, so it is an upper
    bound. Lateral bands give the size of HTA only; the sign comes from the fit or from the arm geometry."""
    f1 = float(str(r["tones"])[:3])
    f2 = F2_NOMINAL
    if r.get("f1_meas") not in (None, "") and r.get("f2_meas") not in (None, ""):
        f1, f2 = float(r["f1_meas"]), float(r["f2_meas"])              # measured tone frequencies
    R = float(r["radius_mm"]) * 1e-3
    pv = float(r["peak_vel_cms"]) * 1e-2
    v = 2 * np.pi * R * RPM / 60.0
    fac = np.cos(np.radians(CUT_VTA)) if r["modulation"] == "vertical" else 1.0
    k = (f2 / f1) * (fac * pv) / v                                  # IMD fraction per unit of tan difference
    out = {}
    for tag, key in (("", None), ("_L", "imd_in_L"), ("_R", "imd_in_R")):
        imd = (0.5 * (float(r["imd_in_L"]) + float(r["imd_in_R"])) if key is None else float(r[key])) / 100.0
        d = imd / k
        if r["modulation"] == "vertical":
            ang = np.degrees(np.arctan(np.tan(np.radians(CUT_VTA)) + d)) - CUT_VTA
        else:
            ang = np.degrees(np.arctan(d))
        out["formula" + tag] = round(float(ang), 2)
    return out


def analyse_band(ns, x, fs, trk, t0, t1, fit=True):
    """One band: raw IMD, measured tone frequencies, formula angles, and (if fit) the engine fit."""
    b = Band(ns, x, fs, trk, t0, t1)
    raw = b.imd_raw()
    spread = float(np.std(raw.mean(axis=1)) / max(raw.mean(), 1e-9))
    f1m, f2m = b.tone_freqs()
    row = dict(no=b.no, tones="%d+4000" % b.f1, modulation=b.mod, band_db=b.db, radius_mm=b.rad * 1e3,
               peak_vel_cms=b.pv * 100, amp_fs=round(b.amp, 4), cal_cms=round(b.cal, 2),
               arm_err=round(arm_error(b.rad * 1e3), 2),
               imd_in_L=round(float(raw[:, 0].mean()), 2), imd_in_R=round(float(raw[:, 1].mean()), 2),
               exc_spread=round(spread, 3), t0=t0, t1=t1, f1_meas=round(f1m, 2), f2_meas=round(f2m, 2))
    if fit:
        p, sc, sens = b.fit()
        row.update(sra_err=round(p[0], 2), vta_err=round(p[1], 2), hta=round(p[2], 2),
                   imd_out_L=round(float(sc[:, 0].mean()), 2), imd_out_R=round(float(sc[:, 1].mean()), 2),
                   imd_m05=round(sens[0], 2), imd_p05=round(sens[1], 2))
    row.update(formula_angles(row))
    return row


def process(args):
    """Pool worker: reads the recording itself (one process per band)."""
    app, wav, trk, t0, t1 = args[:5]
    fit = args[5] if len(args) > 5 else True
    if len(args) > 6 and args[6]:
        ARM.update(args[6])
    ns = load_engine(app)
    fs, x = read_wav(wav)
    return analyse_band(ns, x, fs, trk, t0, t1, fit)


def _write_rows(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, restval="")
        w.writeheader()
        for k in sorted(rows):
            w.writerow(rows[k])


def analyse(wav, app, out, jobs=2, include_18=False, fit=True, tracks=None, arm=None, log=print, progress=None,
            stop=None):
    """Analyse the bands of a side B recording and write the results file.

    fit=False gives the formula angles only (fast, about a minute for a whole side). fit=True also runs the engine fit
    (slow). An existing results file is resumed: bands that are already complete are skipped.
    progress(done, total, text) and stop() are optional hooks for a window. Returns the list of result rows."""
    if arm:
        ARM.update(arm)
    app = app or find_engine()
    log("simulator file: %s" % os.path.basename(app))
    log("reading %s" % os.path.basename(wav))
    fs, x = read_wav(wav)
    log("sample rate %d Hz, %.1f min" % (fs, len(x) / fs / 60.0))
    bands = locate_bands(x, fs, log)
    want = {int(v) for v in tracks} if tracks else {t[0] for t in TRACKS}
    if not include_18:
        want -= {t[0] for t in TRACKS if t[3] >= 18}
    rows = {}
    if os.path.exists(out):
        with open(out, newline="") as fh:
            rows = {int(r["no"]): r for r in csv.DictReader(fh)}

    def complete(r):
        return bool(r) and r.get("formula") not in (None, "") and r.get("f1_meas") not in (None, "") and \
            (not fit or r.get("sra_err") not in (None, ""))
    todo = [(trk, t0, t1) for trk, t0, t1 in bands
            if trk[0] in want and not complete(rows.get(trk[0]))]
    total = len(todo)
    log("%d band(s) to analyse%s" % (total, "" if fit else " (formula only)"))

    def done_row(row, n):
        rows[int(row["no"])] = row
        _write_rows(out, rows)
        msg = "row %2d  %s %s +%d dB  %3.0f mm:  IMD L/R %.2f/%.2f %%" % (
            row["no"], row["tones"], row["modulation"], row["band_db"], row["radius_mm"], row["imd_in_L"],
            row["imd_in_R"])
        msg += "  ->  deviation %+.2f deg" % row["formula"] if row.get("formula") not in (None, "") else ""
        if fit:
            msg += "   (engine fit: SRA %+.2f VTA %+.2f HTA %+.2f)" % (row["sra_err"], row["vta_err"], row["hta"])
        log(msg)
        if progress:
            progress(n, total, msg)

    n = 0
    if fit and jobs > 1 and total > 1:
        from multiprocessing import Pool
        work = [(app, wav, trk, t0, t1, True, dict(ARM)) for trk, t0, t1 in todo]
        with Pool(jobs) as pool:
            for row in pool.imap_unordered(process, work):
                n += 1
                done_row(row, n)
                if stop and stop():
                    pool.terminate()
                    break
    else:
        ns = load_engine(app)
        for trk, t0, t1 in todo:
            if stop and stop():
                break
            row = analyse_band(ns, x, fs, trk, t0, t1, fit)
            n += 1
            done_row(row, n)
    if not todo:
        _write_rows(out, rows)
    return [rows[k] for k in sorted(rows)]


def parabola_min(xs, ys):
    """Position of the minimum of a sampled curve, refined by a parabola through the lowest point and its neighbours."""
    i = int(np.argmin(ys))
    if i == 0 or i == len(xs) - 1:
        return float(xs[i]), True
    x0, x1, x2 = xs[i - 1], xs[i], xs[i + 1]
    y0, y1, y2 = ys[i - 1], ys[i], ys[i + 1]
    den = (y0 - 2 * y1 + y2)
    if den <= 0:
        return float(x1), False
    return float(x1 + 0.5 * (x2 - x1) * (y0 - y2) / den), False


def process_channels(args):
    """Separate left and right optimum of the main angle (HTA for lateral, VTA for vertical bands) on a grid,
    with the other angles held at the joint fit from the results file."""
    app, wav, trk, t0, t1, joint = args
    ns = load_engine(app)
    fs, x = read_wav(wav)
    b = Band(ns, x, fs, trk, t0, t1)
    if b.mod == "lateral":
        grid, key = np.arange(-3.0, 3.01, 0.25), "hta"
    else:
        grid, key = np.arange(-1.0, 6.01, 0.5), "vta"
    cols = []
    for g in grid:
        p = [joint["sra_err"], joint["vta_err"], joint["hta"]]
        p[{"hta": 2, "vta": 1}[key]] = float(g)
        cols.append(b.score(p).mean(axis=0))                      # mean over excerpts: (L, R)
    cols = np.array(cols)
    out = dict(no=b.no, key=key)
    for c, name in ((0, "L"), (1, "R")):
        pos, edge = parabola_min(grid, cols[:, c])
        out[name] = round(pos, 2)
        out[name + "_imd"] = round(float(cols[:, c].min()), 2)
        out[name + "_edge"] = int(edge)
    out["avg_imd"] = round(float(cols.mean(axis=1).min()), 2)
    out["grid_at_min_avg"] = round(float(grid[int(np.argmin(cols.mean(axis=1)))]), 2)
    return out


FIELDS = ["no", "tones", "modulation", "band_db", "radius_mm", "peak_vel_cms", "amp_fs", "cal_cms", "sra_err",
          "vta_err", "hta", "arm_err", "imd_in_L", "imd_in_R", "imd_out_L", "imd_out_R", "imd_m05", "imd_p05",
          "exc_spread", "t0", "t1", "f1_meas", "f2_meas", "formula", "formula_L", "formula_R"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav", nargs="?", default="")
    ap.add_argument("--app", default=None, help="the simulator file (the Streamlit app); if left out, the exact name 112B_VTA_Emulator_search_app.py (or app.py) in this folder is used")
    ap.add_argument("--out", default="sideb_results.csv")
    ap.add_argument("--tracks", default="", help="comma list of table rows 2-17 (default all)")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--include-18", action="store_true",
                    help="also analyse the +18 dB bands (skipped by default: not usable, mistracking risk)")
    ap.add_argument("--segments-only", action="store_true")
    ap.add_argument("--no-fit", action="store_true",
                    help="formula angles only: skip the slow engine fit (about a minute for the whole side)")
    ap.add_argument("--formula-only", action="store_true",
                    help="add or recompute the analytic formula columns in an existing results file. Give the recording "
                         "as well to measure the actual tone frequencies f1 and f2 (no refit); without it nominal "
                         "frequencies are used")
    ap.add_argument("--channels", action="store_true",
                    help="after the joint fits in --out exist: fit the main angle of every band for the left and the "
                         "right channel separately and write <out>_channels.csv")
    a = ap.parse_args()
    a.app = a.app or find_engine()
    if a.formula_only:
        rows = list(csv.DictReader(open(a.out, newline="")))
        if a.wav:                                   # measure the tone frequencies in the recording (no fits)
            ns = load_engine(a.app)
            fs, x = read_wav(a.wav)
            try:
                bands = {b[0][0]: b for b in locate_bands(x, fs)}
            except RuntimeError as err:
                sys.exit(str(err))
            for r in rows:
                b = bands.get(int(r["no"]))
                if b is None:
                    print("row %s is not in this recording: nominal tone frequencies kept" % r["no"])
                    continue
                r["f1_meas"], r["f2_meas"] = ["%.2f" % v for v in Band(ns, x, fs, *b).tone_freqs()]
        else:
            print("no recording given: the nominal tone frequencies are used unless the file already has f1_meas and f2_meas")
        for r in rows:
            r.update(formula_angles(r))
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        print("formula columns written to", a.out)
        return
    fs, x = read_wav(a.wav)
    try:
        bands = locate_bands(x, fs)
    except RuntimeError as err:
        sys.exit(str(err))
    for trk, t0, t1 in bands:
        print("  row %2d  %d+4000 %-8s +%2d dB  %7.2f - %7.2f s" % (trk[0], trk[1], trk[2], trk[3], t0, t1))
    if a.segments_only:
        return
    if a.channels:
        joint = {int(r["no"]): {k: float(r[k]) for k in ("sra_err", "vta_err", "hta")}
                 for r in csv.DictReader(open(a.out, newline=""))}
        sel = {int(v) for v in a.tracks.split(",") if v} or set(joint)
        todo = [(a.app, a.wav, trk, t0, t1, joint[trk[0]]) for trk, t0, t1 in bands
                if trk[0] in joint and trk[0] in sel]
        outc = os.path.splitext(a.out)[0] + "_channels.csv"
        cf = ["no", "key", "L", "R", "L_imd", "R_imd", "L_edge", "R_edge", "avg_imd", "grid_at_min_avg"]
        with open(outc, "w", newline="") as fh, Pool(a.jobs) as pool:
            w = csv.DictWriter(fh, fieldnames=cf)
            w.writeheader()
            for row in pool.imap_unordered(process_channels, todo):
                w.writerow(row)
                fh.flush()
                print("row %2d %s: left %+.2f (IMD %.2f %%)  right %+.2f (IMD %.2f %%)" % (
                    row["no"], row["key"], row["L"], row["L_imd"], row["R"], row["R_imd"]), flush=True)
        return
    analyse(a.wav, a.app, a.out, jobs=a.jobs, include_18=a.include_18, fit=not a.no_fit,
            tracks=[int(v) for v in a.tracks.split(",") if v])


if __name__ == "__main__":
    main()
