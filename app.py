# -*- coding: utf-8 -*-
"""
app.py  --  Stylus rake (SRA) / VTA mismatch distortion emulator & corrector   (Streamlit)

Rigid line-contact stylus (MicroRidge-like) riding a modulated 45/45 groove.
The playback SRA and VTA can be set independently of the cutting angles, and the
resulting harmonic and intermodulation distortion is computed numerically.

Model (units: micrometres, seconds)
  * Each groove wall is a plane 45 deg from vertical; its wall-normal displacement is m(x).
    The groove is assumed to be cut so that a stylus at the cut SRA and cut VTA reproduces
    it exactly, so any distortion at zero error is ordinary tracing distortion only.
  * SRA error d = SRA - cut SRA tilts the contact line (length L along the wall slope):
    a point at slope offset sigma sits at x-offset kappa*sigma, kappa = cos45*tan(d).
  * VTA error e = VTA - cut VTA tilts the stylus motion axis: a vertical excursion Uz of the
    stylus centre also moves it forward by tan(e)*Uz, Uz = +cos45*(pR + pL).  Pure lateral
    (mono) modulation has Uz = 0, so VTA error has no first-order effect there.
  * Across the ridge the stylus has radius r.  Being rigid it rides the envelope:
        p = min over (sigma, eta) [ m(xc + tan(e)*Uz + eta + kappa*sigma) + h(eta) ],
        h(eta) = r - sqrt(r^2 - eta^2).
  * Both walls are solved together (fixed-point iteration for Uz).

License: PolyForm Noncommercial License 1.0.0 -- noncommercial use only.
         https://polyformproject.org/licenses/noncommercial/1.0.0   (full text in LICENSE)
Required Notice: Copyright 2026 Erik (https://github.com/Balle-Clorin)
"""
from pathlib import Path
import io

import streamlit as st

# ----------------------------------------------------------------------------- page header first
# The header is drawn before the numerical libraries are imported, so a slow first import on a
# fresh server (e.g. matplotlib building its font cache) never leaves a blank page.
SCRIPT_NAME = Path(__file__).name
REV = 35
APP_TITLE = "Stylus SRA / VTA mismatch distortion Emulator&Corrector"
LICENSE_TEXT = ("Licensed under the [PolyForm Noncommercial License 1.0.0]"
                "(https://polyformproject.org/licenses/noncommercial/1.0.0) \u2013 noncommercial use only.  "
                "Copyright 2026 Erik ([Balle-Clorin](https://github.com/Balle-Clorin)).")
st.set_page_config(page_title=APP_TITLE, layout="wide")
st.title(APP_TITLE)
st.caption(f"{SCRIPT_NAME}  \u00b7  REV{REV}  \u00b7  rigid line-contact stylus on a 45/45 groove, "
           f"independent SRA and VTA mismatch")
_boot = st.empty()
_boot.info("Loading numerical libraries (the first start on a fresh server can take a minute)...")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter
from scipy.signal import resample_poly, firwin
from scipy.signal.windows import flattop
_boot.empty()

# ----------------------------------------------------------------------------- constants
BASE_FONT = 13
BG, FG, GRID_C = "#1e1e1e", "#e6e6e6", "#4a4a4a"
C_MATCH, C_NOW, C_SRA, C_VTA = "#8a8f98", "#ff7f50", "#5bc0eb", "#9bc53d"
C45 = float(np.cos(np.pi / 4))
CM = 10_000.0                                   # 1 cm/s in um/s
F_SHOW_MAX = 25000.0                            # products above this are not tabulated or plotted

USER_GUIDE = """
**What it does**  
Simulates a rigid line-contact stylus on a modulated 45/45 groove and computes the distortion caused by a
playback **SRA** (stylus rake angle) and **VTA** that differ from the cutting angles.

**How to use**
1. *Record and stylus*: groove radius, speed, contact line length L, ridge radius r, groove depth.
2. *Cutting angles*: the reference angles the groove was cut for (default SRA 92°, VTA 16.5°).
3. *Playback angles*: type the exact SRA and VTA (0.05° steps); the errors are playback minus cut. The cut angles are always set separately. Playback SRA and VTA are independent unless you tick *Link playback SRA to VTA*: then SRA = VTA + X, where X (the cartridge's own SRA minus VTA) is yours to set, and you type only the VTA.
4. *Signal*: mono lateral (L = R), right channel only (stereo-like) or vertical (L = -R, out of phase). Convention: the model describes each wall by its displacement along its own normal. For lateral motion the two walls move the same way sideways, which is opposite signs along their normals (no vertical stylus motion); for vertical motion the walls move opposite ways sideways at a fixed height, which is equal signs along their normals (stylus moves up and down).
5. Tabs: **Single tone** (harmonics), **Two-tone IMD** (presets, output FFT, sidebands), **Sweeps** (vs frequency, SRA x VTA map), **WAV distortion generator**, **Geometry and notes**.
6. *Resolution*: Fast for exploring, Normal or Fine for final numbers.

**Method**
- Each groove wall has a wall-normal displacement m(x). Test tones are sine waves set by peak groove velocity per wall (flat, no RIAA unless selected).
- At each instant the stylus sits at the lowest point it can reach without penetrating the wall, minimised over the whole contact line (length L) and the ridge radius r. This is a numerical geometry calculation, not a formula applied to sine waves.
- **SRA error** tilts the contact line: forward skew w = L cos45° tan(error).
- **VTA error** tilts the stylus motion axis: a vertical excursion also moves the stylus forward by (tan playback VTA - tan cut VTA) x excursion (the exact form; about tan(error) for small angles).
- The SRA skew uses the same exact form on the contact-line tilt (SRA - 90°): w = L cos45° (tan(SRA_play - 90°) - tan(SRA_cut - 90°)).
- **HTA error** (cartridge yaw) does the same sideways: a lateral excursion moves the stylus forward by tan(HTA) x excursion (a phase modulation, zero for pure vertical modulation). **Zenith error** (tip turned against the cantilever) has no phase modulation. Tip yaw = HTA + zenith skews the two walls oppositely (both look steeper) and offsets the channels in time by L cos45° sin(yaw). Positive HTA or zenith = right channel leads the left.
- Both walls are solved together. SRA and VTA act inside the same contact calculation; they are not added afterwards.
- The simulated stylus path is FFT'd to get harmonics and IM sidebands. For two tones, the interaction is (both tones) minus (each tone alone), which separates sidebands from the low tone's own harmonics.
- Error 0 / 0 is the *matched* case: only tracing distortion from the ridge radius. Compare against it.

**Reading the results**
- **SRA term**: grows with frequency, nearly independent of level.
- **VTA term**: independent of frequency, grows with level, and exists only for vertical signal content. In mono lateral mode, VTA alone has no effect; tick *Link playback SRA to VTA* (SRA = VTA + X), or vary SRA instead.
- **Units**: every result is given in dB (20 log10 of the amplitude ratio) and as a percentage of the fundamental (or of the f2 carrier): -20 dB = 10 %, -40 dB = 1 %, -60 dB = 0.1 %.
- **Even-order products** (HD2, f2 ± f1) cancel in a mono L+R sum.
- SRA and tracing add in phase; the VTA and HTA phase-modulation terms are in quadrature (adds as RMS).

**WAV distortion generator**
- Upload a WAV (or use a test signal), press *Generate*: the distortion that the sidebar SRA/VTA errors cause is added to the file. Play the original and the result in the page, download the result and a distortion-only file (optional gain, for listening to what was added).
- The file is the ideal playback signal. Its level is converted to groove velocity (RIAA recording curve if the file is RIAA-equalised, otherwise flat; *0 dBFS at 1 kHz = x cm/s peak per wall* sets the scale) and integrated to wall displacement. Left channel drives the left wall, right the right wall; a mono file gives a mono lateral groove.
- The stylus path is computed on both walls together at roughly 10 to 30 times the sample rate. The contact calculation reduces exactly to a 1-D envelope: SRA error gives the ridge a flat bottom of width w = L cos45° tan(error), VTA error shifts the position by tan(error) x vertical stylus motion. It reproduces the harmonic results of the other tabs (checked against the 2-D solver to within 0.05 dB for HD2).
- **Lateral track (HTA / zenith evaluation)**: upload the lateral band (identical or nearly identical channels). *Channel timing and phase analysis* gives the L/R delay at f1 and f2 (positive = right leads), the yaw it would imply, and where the f2 \u00b1 f1 sidebands sit: wall skew and tracing (SRA error, zenith, ridge) land in the difference signal, the HTA phase modulation in the mono sum. A yaw gives the same delay at every frequency, so a delay that differs between the tones is not yaw. For a simulation, use the test signal with the sidebar Signal set to Mono lateral and *Add*, then compare. In the correction, untick *Include the channel timing offset* if the L/R offset may be in the record and should not be re-timed. VTA has almost no effect on a lateral file.
- **Angle from the raw IMD (REV32)**: in the WAV tab, the *Angle from the raw IMD* box gives the VTA error of a vertical two-tone band, or the size of the HTA of a lateral band, directly from the measured f2 \u00b1 f1 sidebands, with no fit and no waiting: sideband sum / f2 = (f2/f1) \u00d7 (tan difference) \u00d7 \u221a2 \u00d7 f1 peak wall velocity / groove speed. It needs the radius, the cut VTA and the level (0 dBFS = X cm/s, or the known band velocity from the test record's table), so set them to the real values first. It assumes that all the IMD comes from that one angle, so it is an upper bound. A lateral file has no sign of its own: the box shows the size, the sign is your choice (default: that of the tonearm tracking error), and the cartridge yaw offset each sign would mean. On the CBS STR-112 record it gave a steady VTA error at every radius and level, and HTA sizes that follow the arm tracking error, where the free fit trades SRA against VTA.\n- **REV35**: the STR-112 table velocities are the source velocity of the groove motion (White and Gust 1979), not the velocity per wall, so the Side B formula now uses them as they are (times cos of the cut VTA for the vertical bands). The angles from the raw IMD are about 1.4 times larger than before: on the side B recording the VTA is 22.5\u00b0 instead of 20.6\u00b0. In the WAV tab, a known band velocity is still entered per wall: use the table value divided by 1.414.\n- **REV34**: the Side B tab and the Side B scripts identify each band by its tone pair (200 or 400 Hz) and its type (lateral or vertical) instead of counting 16 bands, so a recording from which the +18 dB bands (or any other band) were cut out works. A missing band is recognised from the level step; the bands used are listed above the table.\n- **Side B tab (REV33)**: upload the whole of side B (stereo WAV, not RIAA-equalised). The bands are found and identified by their tones and type (missing bands, such as a +18 dB band that mistracked, are fine) and the formula angles are shown at once, with the test record's table velocity and radius of each band, so no level calibration is needed. VTA = cut VTA + the mean deviation of the vertical bands. Lateral bands give only the size of the HTA; the sign follows from HTA = cartridge yaw offset + arm tracking error, with the yaw offset fitted to the bands, so the outer HTA is always larger than the inner one whatever the signs (4/2, 2/0, 1/-1, -1/-3). Set the arm in the sidebar. The slow engine fit is only in the desktop scripts.
- **Fit the angles to a file**: in the WAV tab, the *Fit SRA, VTA, HTA and zenith* box searches the SRA error, VTA error, HTA and optionally zenith that leave the lowest f2 \u00b1 f1 sideband sum after the correction, over whole revolutions of the record (1.8 s at 33\u2153 rpm). The radius, level, RIAA setting, contact length, ridge radius, cut angles and sidebar zenith are not changed by the fit, so set them to the real values first. The fit stays within a search range around the sidebar values and warns when it ends at the edge. The result is an effective angle: it also absorbs effects the model leaves out, SRA and yaw trade against each other, and a wrong radius or level gives a different but equally good fit. *Apply* copies the values into the sidebar.
- **Correct an SRA/VTA error**: choose *Correct* as the operation. Set the sidebar Playback angles to the angles the file was played at and the Cut angles to what you want to correct to. The distortion that the error causes is estimated and subtracted, repeated for 1 to 8 passes (each pass leaves about a fifth of the previous SRA error and about 0.4 of the previous VTA error; the estimate depends on the corrected signal). SRA and VTA errors are corrected together in the same passes. VTA error exists only for vertical or stereo content; the result page shows how much the last pass still changed. Running the generator with the opposite error does not correct anything: the distortion depends on the size of the error, not its sign, so it would add a second dose. The model has a rigid stylus and overestimates real distortion, so use the strength setting (50 to 100 %) and listen.
- **Real vertical test files (for example the CBS STR-112 400 Hz + 4 kHz band):** untick the RIAA box if the file is a raw cartridge capture (flat), and set *0 dBFS = x cm/s* so that the 400 Hz tone has the groove velocity of the record. Angle errors are always playback minus cut, taken from the sidebar (for example 20.3° played on a 16.5° cut = VTA error +3.8°).
- The stylus path difference (current angles minus matched angles, or minus an ideal stylus in *full* mode) is differentiated back to a signal and added to the original, so only the distortion is processed.
- The modulation type of the file is detected (identical channels = mono lateral, opposite channels = vertical, otherwise stereo). By default the output keeps it: a mono file stays L = R and a vertical file stays out of phase, so the even-order products (which have opposite sign in the two channels) drop out. Choose *As played by a stereo cartridge* to keep both channels' own distortion.
- Output is groove velocity (what a magnetic cartridge delivers), so HD2 is 6 dB and HD3 9.5 dB higher than the displacement figures in the Single tone tab. Even-order products have opposite sign in the two channels and cancel in a mono L+R sum.
- The SRA effect is a phase modulation of high frequencies by the slope of the low frequencies (the contact switches between the two ends of the line), so it appears as sidebands around treble content rather than as simple harmonics.
- The downloaded WAV files carry a text tag (software name and revision, and the PolyForm Noncommercial notice for the software; the audio itself is not claimed).
- Up to 60 s is processed at a time (choose start and length). *Fast/Normal/Fine* set the spatial sampling of the stylus model.

**Why SRA error matters much more than VTA error**
- An SRA error tilts the whole contact line, so its bottom end sits w = L cos45° tan(error) ahead of the top end (0.94 µm for L = 38 µm and 2°). This offset is fixed, whatever the modulation amplitude, and it is a real fraction of a groove wavelength at high frequency (about 21 µm at 10 kHz, 60 mm radius).
- A VTA error shifts the stylus only by (vertical excursion) x tan(error). At 5 cm/s and 10 kHz the excursion is about 0.8 µm, so the shift is about 0.03 µm, roughly 30 times smaller than the SRA skew.
- Example (10 kHz, 5 cm/s, L = 38 µm, 2° error): the SRA term adds about 6 % HD2 on top of 4.4 % tracing distortion; the VTA term adds about 0.3 % (right channel only) to 0.6 % (vertical), and nothing in mono lateral.
- The two scale differently: SRA is level-independent and grows with frequency; VTA is frequency-independent and grows with level. At 5 cm/s they are about equal near 0.5 kHz and SRA dominates above. At high level on vertical or single-channel modulation VTA matters more.
- On a rigid stylus a VTA change at the arm also changes SRA by the same angle, so the audible "VTA effect" is mostly the SRA effect (tick *rigid*).
- Not modelled: cutter pinch effect, crosstalk, vinyl compliance. These can make real VTA sensitivity larger than shown here.

**Limits**
Rigid stylus (no vinyl compliance), so mismatch terms are upper bounds. The groove is assumed cut so the cut angles reproduce it exactly; cutter and pinch-effect geometry, crosstalk and L/R timing are not modelled. Not checked against measurements.
"""
RES = {"Fast": dict(N=1024, S=25, E=61, spp=20),
       "Normal": dict(N=2048, S=41, E=97, spp=32),
       "Fine": dict(N=4096, S=61, E=129, spp=48)}
MODES = {"Mono lateral (L = R)": "lateral",
         "Right channel only": "right",
         "Vertical (L = -R, out of phase)": "vertical"}
PRESETS = {"400 Hz + 4 kHz, LF +12 dB (flat)": (400.0, 4000.0, 12.0, 1.0, "Flat"),
           "SMPTE 60 Hz + 7 kHz, 4:1 (flat velocity)": (60.0, 7000.0, 12.04, 1.25, "Flat"),
           "CCIF 19 kHz + 20 kHz, equal": (19000.0, 20000.0, 0.0, 2.5, "Flat"),
           "Custom": (400.0, 4000.0, 12.0, 1.0, "Flat")}

plt.rcParams.update({
    "font.size": BASE_FONT, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": FG, "axes.labelcolor": FG, "text.color": FG, "xtick.color": FG,
    "ytick.color": FG, "grid.color": GRID_C, "axes.grid": True, "grid.alpha": 0.6,
    "legend.facecolor": "#2a2a2a", "legend.edgecolor": GRID_C})


# ----------------------------------------------------------------------------- engine
def wall_fn(tones, vrec):
    """tones: tuple of (freq_Hz, peak_velocity_um_per_s) -> wall displacement function m(x)."""
    ks = [2 * np.pi * f / vrec for f, _ in tones]
    As = [v / (2 * np.pi * f) for f, v in tones]

    def m(x):
        out = np.zeros_like(x)
        for k, A in zip(ks, As):
            out += A * np.sin(k * x)
        return out
    return m


def walls(mode, m):
    zero = lambda x: np.zeros_like(x)
    return {"lateral": (m, lambda x: -m(x)), "vertical": (m, m), "right": (m, zero)}[mode]


def contact(xs, m, kappa, L, r, S, E, emax=2.4, chunk=256):
    """Stylus position along the wall normal for stylus-centre positions xs (array)."""
    S = 1 if kappa == 0 else S
    sig = np.linspace(-L / 2, L / 2, S)
    eta = np.linspace(-emax, emax, E)
    h = r - np.sqrt(r * r - eta ** 2)
    out = np.empty_like(xs)
    for i in range(0, len(xs), chunk):
        x = xs[i:i + chunk]
        v = m(x[:, None, None] + eta[None, None, :] + kappa * sig[None, :, None]) + h
        j = np.clip(np.argmin(v, axis=2), 1, E - 2)[..., None]
        v0 = np.take_along_axis(v, j, 2)[..., 0]
        vm = np.take_along_axis(v, j - 1, 2)[..., 0]
        vp = np.take_along_axis(v, j + 1, 2)[..., 0]
        den = vp + vm - 2 * v0
        ok = den > 1e-12
        vmin = np.where(ok, v0 - (vp - vm) ** 2 / (8 * np.where(ok, den, 1)), v0)
        out[i:i + chunk] = vmin.min(axis=1)
    return out


def tip_terms(d_deg, e_deg, hta, zen, L, tdl=1.0):
    """Geometry of the errors.  d: SRA error, e: VTA error, hta: cartridge yaw (horizontal tracking angle error),
    zen: zenith error (tip turned against the cantilever).  The tip is yawed by hta + zen.
    Returns kappa_R, kappa_L (contact-line skew per unit line length, per wall), half the contact-centre offset
    between the walls [um], tan(e), tan(hta)."""
    td = np.tan(np.radians(d_deg))
    sy = np.sin(np.radians(hta + zen))
    return C45 * (td + sy), C45 * (td - sy), tdl * 0.5 * L * C45 * sy, np.tan(np.radians(e_deg)), np.tan(np.radians(hta))


def solve(xc, mR, mL, d_deg, e_deg, L, r, S, E, mode, hta=0.0, zen=0.0, tdl=1.0):
    kR, kL, half, tv, th = tip_terms(d_deg, e_deg, hta, zen, L, tdl)
    pR = np.zeros_like(xc)
    pL = np.zeros_like(xc)
    iterate = (tv != 0 and mode != "lateral") or (th != 0 and mode != "vertical")
    for _ in range(3 if iterate else 1):
        # phase modulation: VTA acts on the vertical excursion Uz = C45 (pR + pL); HTA on the lateral excursion toward the
        # right wall, y = -C45 (pR - pL) (the wall normals point into the groove). Positive HTA: right contact ahead.
        shift = tv * (C45 * (pR + pL)) + th * (C45 * (pR - pL))
        pR, pL = (contact(xc + shift + half, mR, kR, L, r, S, E),
                  contact(xc + shift - half, mL, kL, L, r, S, E))
    return pR, pL


def spec(p):
    return np.abs(np.fft.rfft(p - p.mean())) / len(p) * 2


def cspec(p):
    return np.fft.rfft(p - p.mean()) / len(p) * 2


def db(x, ref):
    return 20 * np.log10(max(float(x), 1e-12) / max(float(ref), 1e-12))


def pct_of(db_val):
    """Amplitude ratio in percent for a level in dB (20 dB = 10x, so -20 dB = 10 %, -40 dB = 1 %)."""
    return 100.0 * 10.0 ** (float(db_val) / 20.0)


def round3(x):
    return float(f"{x:.3g}")


def both(db_val, nd=1):
    """'-38.3 dB (1.22 %)'"""
    return f"{db_val:.{nd}f} dB ({pct_of(db_val):.3g} %)"


def both_pct(p):
    """'1.22 % (-38.3 dB)' from a percentage."""
    return f"{p:.3g} % ({20 * np.log10(max(p, 1e-9) / 100.0):.1f} dB)"


def angle_input(label, key, cut, span_lo=None, span_hi=None):
    """Number box for an exact angle (0.05 deg steps); the value lives in session_state[key]."""
    if key not in st.session_state:
        st.session_state[key] = float(cut)
    return float(st.number_input(label, max(float(cut) - 30.0, 0.0), float(cut) + 30.0, step=0.05, format="%.2f", key=key))


def pow2ceil(n):
    return 1 << int(np.ceil(np.log2(max(n, 2))))


def riaa_cut_gain(f):
    """Groove velocity for equal electrical level (RIAA recording curve), re 1 kHz."""
    def mag(ff):
        w = 2 * np.pi * ff
        return np.sqrt(1 + (w * 75e-6) ** 2) * np.sqrt(1 + (w * 3180e-6) ** 2) / np.sqrt(1 + (w * 318e-6) ** 2)
    return mag(f) / mag(1000.0)


def out_weight(fr, F2, kind, riaa):
    """Relative output weighting vs frequency, normalised to 1 at f2.
    Velocity: magnetic cartridge output is proportional to groove velocity.
    RIAA: levels were specified electrically, so the output passes the RIAA playback curve."""
    w = np.ones_like(fr, dtype=float)
    if kind.startswith("Velocity"):
        w = w * fr / F2
    if riaa:
        w = w * riaa_cut_gain(F2) / riaa_cut_gain(np.maximum(fr, 1.0))
    return w


WAV_TAGS = {"ISFT": f"{SCRIPT_NAME} REV{REV}",
            "ICMT": "Simulated SRA/VTA distortion (model result). Software licensed under PolyForm Noncommercial "
                    "License 1.0.0, noncommercial use only. https://github.com/Balle-Clorin/vta-sra-simulation"}


# ----------------------------------------------------------------------------- WAV distortion generator
# The contact calculation collapses to one dimension.  With contact-line skew w = L cos45 tan(SRA error) and ridge
# profile h(eta), the minimum over (sigma, eta) of m(x + eta + kappa sigma) + h(eta) equals the minimum over one
# shift u of m(x + u) + H(u), where H(u) = h(max(|u| - w/2, 0)) is a ridge with a flat bottom of width w.
# So the stylus path is a grey-scale erosion of the wall, and VTA error only shifts its argument by tan(e) * Uz.
def wall_profile(w, r, dx, emax=2.4):
    kmax = int(np.floor((0.5 * abs(w) + emax) / dx))
    ks = np.arange(-kmax, kmax + 1)
    eta = np.maximum(np.abs(ks * dx) - 0.5 * abs(w), 0.0)
    return ks, r - np.sqrt(r * r - eta ** 2)


def erode(m, dx, w, r):
    """Stylus path along the wall normal for a wall sampled at spacing dx [um]."""
    ks, H = wall_profile(w, r, dx)
    kmax = int(ks[-1])
    n = len(m)
    mp = np.pad(m, kmax + 1, mode="edge")
    base = kmax + 1
    best = np.full(n, np.inf)
    bi = np.zeros(n, dtype=np.int64)
    for i, k in enumerate(ks):
        v = mp[base + k: base + k + n] + H[i]
        better = v < best
        best = np.where(better, v, best)
        bi = np.where(better, i, bi)
    bi = np.clip(bi, 1, len(ks) - 2)
    pos = np.arange(n) + base + ks[bi]
    v0 = mp[pos] + H[bi]
    vm = mp[pos - 1] + H[bi - 1]
    vp = mp[pos + 1] + H[bi + 1]
    den = vp + vm - 2 * v0
    ok = den > 1e-12
    refined = v0 - (vp - vm) ** 2 / (8 * np.where(ok, den, 1.0))
    return np.minimum(np.where(ok, refined, v0), best)


def shifted(P, t_samples):
    """P evaluated at (n + t_samples) with 4-point Lagrange interpolation."""
    n = len(P)
    pos = np.arange(n) + t_samples
    i0 = np.floor(pos).astype(np.int64)
    f = pos - i0
    g = lambda j: P[np.clip(i0 + j, 0, n - 1)]
    return (-f * (f - 1) * (f - 2) / 6 * g(-1) + (f + 1) * (f - 1) * (f - 2) / 2 * g(0)
            - (f + 1) * f * (f - 2) / 2 * g(1) + (f + 1) * f * (f - 1) / 6 * g(2))


def stylus_path(mR, mL, dx, d_deg, e_deg, L, r, hta=0.0, zen=0.0, tdl=1.0):
    """Both walls solved together.  VTA error couples them through the vertical stylus motion, HTA error through
    the lateral motion; tip yaw (HTA + zenith) gives each wall its own skew and a timing offset between the walls."""
    kR, kL, half, tv, th = tip_terms(d_deg, e_deg, hta, zen, L, tdl)
    P0R, P0L = erode(mR, dx, L * kR, r), erode(mL, dx, L * kL, r)
    pR, pL = P0R, P0L
    if tv != 0.0 or th != 0.0 or half != 0.0:
        h = half / dx
        for _ in range(2):
            t = (tv * C45 * (pR + pL) + th * C45 * (pR - pL)) / dx
            pR, pL = shifted(P0R, t + h), shifted(P0L, t - h)
    return pR, pL


def wav_parse(b):
    """Minimal RIFF/WAVE reader: returns dict(fs, ch, bits, fmt, off, nframes)."""
    import struct
    if len(b) < 44 or b[:4] != b"RIFF" or b[8:12] != b"WAVE":
        raise ValueError("Not a RIFF/WAVE file (RF64 and other containers are not supported).")
    pos, fmt = 12, None
    while pos + 8 <= len(b):
        cid, size = b[pos:pos + 4], struct.unpack("<I", b[pos + 4:pos + 8])[0]
        body = pos + 8
        if cid == b"fmt ":
            tag, ch, fs, _, _, bits = struct.unpack("<HHIIHH", b[body:body + 16])
            if tag == 0xFFFE and size >= 26:
                tag = struct.unpack("<H", b[body + 24:body + 26])[0]
            fmt = (tag, ch, fs, bits)
        elif cid == b"data":
            if fmt is None:
                raise ValueError("data chunk before fmt chunk")
            tag, ch, fs, bits = fmt
            size = min(size, len(b) - body)
            if tag not in (1, 3) or bits not in (8, 16, 24, 32, 64) or (tag == 3 and bits not in (32, 64)):
                raise ValueError(f"Unsupported WAV format (tag {tag}, {bits} bit). Use PCM or float WAV.")
            return dict(fs=fs, ch=ch, bits=bits, tag=tag, off=body, nframes=size // (ch * bits // 8))
        pos = body + size + (size & 1)
    raise ValueError("No audio data found.")


def wav_segment(b, info, start, n):
    """Frames [start, start+n) as float64 array (n, channels), full scale = 1."""
    ch, bits, tag = info["ch"], info["bits"], info["tag"]
    bps = bits // 8
    a = info["off"] + start * ch * bps
    raw = b[a:a + n * ch * bps]
    nf = len(raw) // (ch * bps)
    raw = raw[:nf * ch * bps]
    if tag == 3:
        x = np.frombuffer(raw, "<f4" if bits == 32 else "<f8").astype(np.float64)
    elif bits == 8:
        x = (np.frombuffer(raw, np.uint8).astype(np.float64) - 128.0) / 128.0
    elif bits == 16:
        x = np.frombuffer(raw, "<i2").astype(np.float64) / 32768.0
    elif bits == 24:
        u = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = u[:, 0] | (u[:, 1] << 8) | (u[:, 2] << 16)
        x = np.where(v >= 1 << 23, v - (1 << 24), v).astype(np.float64) / 8388608.0
    else:
        x = np.frombuffer(raw, "<i4").astype(np.float64) / 2147483648.0
    return x.reshape(nf, ch)


def wav_bytes(x, fs, kind="24-bit PCM", rng=None, tags=None):
    """x: (n, 2) float array, full scale = 1.  Returns a WAV file as bytes."""
    import struct
    n, ch = x.shape
    if kind == "32-bit float":
        data, bits, tag = x.astype("<f4").tobytes(), 32, 3
    elif kind == "16-bit PCM":
        rng = rng or np.random.default_rng(1)
        dith = (rng.random(x.shape) - rng.random(x.shape)) / 32768.0          # TPDF dither
        data = np.clip(np.round((x + dith) * 32767.0), -32768, 32767).astype("<i2").tobytes()
        bits, tag = 16, 1
    else:
        q = np.clip(np.round(x * 8388607.0), -8388608, 8388607).astype("<i4")
        data = q.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
        bits, tag = 24, 1
    fmt = struct.pack("<HHIIHH", tag, ch, fs, fs * ch * bits // 8, ch * bits // 8, bits)
    extra = b"fact" + struct.pack("<II", 4, n) if tag == 3 else b""
    info = b""
    for k_, v_ in (tags or {}).items():                                   # RIFF LIST/INFO text tags
        t_ = v_.encode("latin-1", "replace") + b"\0"
        info += k_.encode("ascii") + struct.pack("<I", len(t_)) + t_ + (b"\0" if len(t_) & 1 else b"")
    lst = b"LIST" + struct.pack("<I", 4 + len(info)) + b"INFO" + info if info else b""
    body = (b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt + extra + b"data" + struct.pack("<I", len(data)) + data
            + (b"\0" if len(data) & 1 else b"") + lst)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def aa_filter(K):
    """Resampling filter, flat to about 20 kHz at 44.1 kHz (the scipy default loses 1.5 dB there)."""
    return firwin(80 * K + 1, 0.985 / K, window=("kaiser", 9.0))


def generate_distortion(x, fs, d_deg, e_deg, L, r, vrec, fs_cms, riaa, quality, full, progress=None, hta=0.0, zen=0.0, tdl=1.0):
    """x: (n, 2) audio, columns L, R, full scale = 1.  Returns the added distortion signal, same shape.

    The input is taken as the ideal playback signal.  It is converted to groove velocity (RIAA recording curve
    if riaa, flat otherwise; 0 dBFS at 1 kHz = fs_cms cm/s peak per wall), integrated to wall displacement,
    run through the stylus model, and the stylus-path difference (against matched geometry, or against an
    ideal stylus if full) is converted back to the signal domain."""
    n = x.shape[0]
    nfft = pow2ceil(n + 8192)
    fr = np.fft.rfftfreq(nfft, 1.0 / fs)
    om = 2j * np.pi * fr
    G = riaa_cut_gain(fr) if riaa else np.ones_like(fr)
    scale = fs_cms * CM                                                   # um/s per unit signal at 1 kHz
    hp = 2 * np.pi * 10.0                                                  # 10 Hz subsonic filter on displacement
    Hd = om / (om + hp) ** 2
    disp = np.fft.irfft(np.fft.rfft(x, nfft, axis=0) * (scale * G * Hd)[:, None], nfft, axis=0)[:n]
    dx_target = {"Fast": 0.45, "Normal": 0.3, "Fine": 0.15}[quality]
    K = int(max(2, np.ceil(vrec / (fs * dx_target))))
    dx = vrec / (fs * K)
    hf = aa_filter(K)
    B, M = 16384, 768
    dp = np.zeros((n, 2))
    nb = int(np.ceil(n / B))
    for ib in range(nb):
        i0, i1 = ib * B, min(n, (ib + 1) * B)
        a, b2 = max(0, i0 - M), min(n, i1 + M)
        padl, padr = M - (i0 - a), M - (b2 - i1)
        seg = np.pad(disp[a:b2], ((padl, padr), (0, 0)), mode="edge")
        mR = resample_poly(seg[:, 1], K, 1, window=hf)                                # right wall   mR = +dR
        mL = -resample_poly(seg[:, 0], K, 1, window=hf)                               # left wall    mL = -dL
        pR, pL = stylus_path(mR, mL, dx, d_deg, e_deg, L, r, hta, zen, tdl)
        if full:
            qR, qL = mR, mL
        else:
            qR, qL = stylus_path(mR, mL, dx, 0.0, 0.0, L, r)
        dR = resample_poly(pR - qR, 1, K, window=hf)
        dL = -resample_poly(pL - qL, 1, K, window=hf)
        dp[i0:i1, 1] = dR[M:M + (i1 - i0)]
        dp[i0:i1, 0] = dL[M:M + (i1 - i0)]
        if progress:
            progress((ib + 1) / nb)
    out = np.fft.irfft(np.fft.rfft(dp, nfft, axis=0) * (om / (scale * G))[:, None], nfft, axis=0)[:n]
    return out, dict(K=K, dx=dx)


def imd_first_order(sig, fs, f1, f2):
    """Amplitudes of the f2 carrier and its first-order IMD sidebands f2-f1 and f2+f1 (flat-top window, so the
    amplitudes are accurate; the tone frequencies are located first, so a small speed error does not matter)."""
    n = len(sig)
    w = flattop(n)
    S = np.abs(np.fft.rfft(sig * w)) * 2.0 / w.sum()
    fr = np.fft.rfftfreq(n, 1.0 / fs)

    def pk(f0, rel):
        m = (fr > f0 * (1 - rel)) & (fr < f0 * (1 + rel))
        i = int(np.argmax(np.where(m, S, 0.0)))
        return float(S[i]), float(fr[i])

    a2, p2 = pk(f2, 0.03)
    _, p1 = pk(f1, 0.03)
    lo, _ = pk(p2 - p1, 0.005)
    up, _ = pk(p2 + p1, 0.005)
    return a2, lo, up


def thd_lines(sig, fs, f0, nmax, rel=0.03):
    """THD of the tone near f0: RSS of harmonics 2..nmax relative to the fundamental (flat-top window)."""
    n = len(sig)
    w = flattop(n)
    S = np.abs(np.fft.rfft(sig * w)) * 2.0 / w.sum()
    fr = np.fft.rfftfreq(n, 1.0 / fs)

    def pk(f_, r_):
        m = (fr > f_ * (1 - r_)) & (fr < f_ * (1 + r_))
        i = int(np.argmax(np.where(m, S, 0.0)))
        return float(S[i]), float(fr[i])

    a1, p1 = pk(f0, rel)
    if a1 < 1e-6:
        return None
    h = [pk(k * p1, 0.004)[0] for k in range(2, nmax + 1) if k * p1 < 0.45 * fs]
    return float(np.sqrt(np.sum(np.square(h))) / a1)


def locate_peak(sig, fs, f0, rel=0.03):
    """Frequency [Hz] and flat-top amplitude of the strongest line within +-rel of f0."""
    n = len(sig)
    w = flattop(n)
    S = np.abs(np.fft.rfft(sig * w)) * 2.0 / w.sum()
    fr = np.fft.rfftfreq(n, 1.0 / fs)
    m = (fr > f0 * (1 - rel)) & (fr < f0 * (1 + rel))
    i = int(np.argmax(np.where(m, S, 0.0)))
    return float(fr[i]), float(S[i])


def tone_phasor(sig, fs, f):
    """Complex amplitude of the component at frequency f (Hann window over the whole segment)."""
    n = len(sig)
    t = np.arange(n) / fs
    w = np.hanning(n)
    return 2.0 * np.sum(sig * w * np.exp(-2j * np.pi * f * t)) / np.sum(w)


def channel_analysis(x, fs, f1, f2, L, vrec):
    """L/R timing and level at both tones, and where the f2 +- f1 sidebands sit (mono sum or difference signal).
    Delay > 0 means the right channel leads the left (relative to the ideal channel relation: in phase for a
    lateral file, opposite for a vertical file)."""
    Lc, Rc = x[:, 0], x[:, 1]
    mid, side = 0.5 * (Lc + Rc), 0.5 * (Lc - Rc)
    vert = np.sqrt(np.mean(side ** 2)) > np.sqrt(np.mean(mid ** 2))
    sgn = -1.0 if vert else 1.0
    main = side if vert else mid
    out = dict(vertical=bool(vert))
    tones = []
    for f0 in (f1, f2):
        fp, a = locate_peak(main, fs, f0)
        if a < 1e-6:
            tones.append(None)
            continue
        pl, pr = tone_phasor(Lc, fs, fp), tone_phasor(Rc, fs, fp)
        dphi = float(np.angle(pr / (sgn * pl)))
        dt = dphi / (2 * np.pi * fp)
        sin_psi = dt * vrec / (L * C45) if L > 0 else float("nan")
        tones.append(dict(f=fp, level_db=float(20 * np.log10(abs(pr) / max(abs(pl), 1e-12))), phase=float(np.degrees(dphi)),
                          delay_us=dt * 1e6, yaw=(float(np.degrees(np.arcsin(sin_psi))) if abs(sin_psi) <= 1 else float("nan"))))
    out["tones"] = tones
    # sideband split
    a2m, lom, upm = imd_first_order(main, fs, f1, f2)
    ref = a2m
    rows = {}
    if ref > 1e-9:
        for nm, sg in (("Mono sum (L+R)/2", mid), ("Difference (L-R)/2", side)):
            a2, lo, up = imd_first_order(sg, fs, f1, f2)
            f1p, a1 = locate_peak(main, fs, f1)
            _, h2 = locate_peak(sg, fs, 2 * f1p, rel=0.02)
            rows[nm] = dict(lo=lo / ref, up=up / ref, hd2=h2 / max(locate_peak(main, fs, f1)[1], 1e-12))
    out["split"] = rows
    out["ref"] = ref
    return out


def imd_angle_estimate(x, fs, f1, f2, rad_mm, rpm, fs_cms, riaa, cut_vta, pv_known=None):
    """Angle that, acting alone, would produce the measured f2 +- f1 sidebands (phase modulation of f2 by f1).

    sideband sum / f2 = (f2/f1) * dtan * U1 / v,  U1 = sqrt(2) * peak wall velocity of f1 (= the source velocity of the
    test-record table) along the modulated axis, times cos(cut VTA) for vertical files (White and Gust 1979, Table 1),
    v = groove speed.  Vertical file: dtan = tan(playback VTA) - tan(cut VTA); lateral file: dtan = tan(HTA).
    It assumes that all the IMD comes from that one angle, so it is an upper bound, and a lateral file gives the
    size of the HTA only (the sign is chosen by the user, see the Side B tab).  x: (n, 2) excerpt over whole revolutions.
    pv_known: the f1 peak velocity per wall [cm/s] from the test-record table, used instead of the 0 dBFS level."""
    mid, side = 0.5 * (x[:, 0] + x[:, 1]), 0.5 * (x[:, 0] - x[:, 1])
    vert = bool(np.sqrt(np.mean(side ** 2)) > np.sqrt(np.mean(mid ** 2)))
    ref = side if vert else mid
    f1a, _ = locate_peak(ref, fs, f1)
    f2a, _ = locate_peak(ref, fs, f2)
    # f1 amplitude: median over 1 s windows (wow and eccentricity smear the peak of a longer window)
    nw = int(fs)
    amps = [locate_peak(ref[i:i + nw], fs, f1)[1] for i in range(0, max(len(ref) - nw, 0) + 1, nw // 2)]
    a1 = float(np.median(amps))
    pv = (float(pv_known) if pv_known else a1 * fs_cms * (riaa_cut_gain(f1a) if riaa else 1.0))   # cm/s peak per wall
    v = 2 * np.pi * (rad_mm / 10.0) * rpm / 60.0                          # groove speed, cm/s
    fac = float(np.cos(np.radians(cut_vta))) if vert else 1.0
    k = (f2a / f1a) * (2.0 * C45 * pv) * fac / v                          # IMD fraction per unit of tan difference
    imd = []
    for ch in (0, 1):
        t2, lo, up = imd_first_order(x[:, ch], fs, f1, f2)
        imd.append(100.0 * (lo + up) / t2 if t2 > 1e-9 else float("nan"))
    out = dict(vertical=vert, f1=f1a, f2=f2a, pv_cms=float(pv), imd_L=imd[0], imd_R=imd[1],
               imd=float(np.nanmean(imd)) if np.any(np.isfinite(imd)) else float("nan"))
    for tag, val in (("", out["imd"]), ("_L", imd[0]), ("_R", imd[1])):
        d = val / 100.0 / k if (np.isfinite(val) and k > 0) else float("nan")
        if vert:
            out["dev" + tag] = float(np.degrees(np.arctan(np.tan(np.radians(cut_vta)) + d)) - cut_vta)
        else:
            out["dev" + tag] = float(np.degrees(np.arctan(d)))
    return out


# ----------------------------------------------------------------------------- CBS STR-112 side B, formula angles
# (table row, f1 [Hz], modulation, band level [dB], peak source velocity [m/s] (= sqrt(2) x per wall), groove radius [m])
# White and Gust Table 2 (400 Hz bands; the 200 Hz bands have half the velocity at the same level)
SIDEB_TRACKS = [
    (2, 400, "lateral", 6, 0.0563, 0.138), (3, 400, "lateral", 9, 0.0796, 0.135),
    (4, 400, "lateral", 12, 0.1126, 0.132), (5, 400, "lateral", 15, 0.1592, 0.128),
    (6, 400, "lateral", 18, 0.225, 0.123),
    (7, 400, "vertical", 6, 0.0563, 0.114), (8, 400, "vertical", 9, 0.0796, 0.110),
    (9, 400, "vertical", 12, 0.1126, 0.105),
    (10, 200, "lateral", 6, 0.02815, 0.100), (11, 200, "lateral", 9, 0.03980, 0.097),
    (12, 200, "lateral", 12, 0.05630, 0.094), (13, 200, "lateral", 15, 0.07960, 0.089),
    (14, 200, "lateral", 18, 0.11260, 0.085),
    (15, 200, "vertical", 6, 0.02815, 0.077), (16, 200, "vertical", 9, 0.03980, 0.072),
    (17, 200, "vertical", 12, 0.05630, 0.067),
]
SIDEB_RPM = 100.0 / 3.0
SIDEB_REV = 60.0 / SIDEB_RPM


def _stereo(x):
    return np.repeat(x[:, :1], 2, axis=1) if x.shape[1] == 1 else x[:, :2]


def sideb_find_bands(raw, info, thr=0.03, min_len=8.0, step=0.25):
    """Runs of at least min_len seconds with a 200 or 400 Hz tone in the sum or difference signal. Reads the file in
    pieces, so a whole side needs little memory."""
    fs = info["fs"]
    win = int(step * fs)
    nw = info["nframes"] // win
    h = np.hanning(win)
    nfft = 1 << 15
    fr = np.fft.rfftfreq(nfft, 1 / fs)
    sel = [(fr > lo) & (fr < hi) for lo, hi in ((180, 220), (380, 420))]
    act = np.zeros(nw, bool)
    for c0 in range(0, nw, 60):
        n = min(60, nw - c0)
        seg = _stereo(wav_segment(raw, info, c0 * win, n * win))
        m, d = 0.5 * (seg[:, 0] + seg[:, 1]), 0.5 * (seg[:, 0] - seg[:, 1])
        for i in range(n):
            a = 0.0
            for sig in (m, d):
                sp = np.abs(np.fft.rfft(sig[i * win:(i + 1) * win] * h, nfft)) / h.sum() * 2
                for s_ in sel:
                    a = max(a, float(sp[s_].max()))
            act[c0 + i] = a > thr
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


def sideb_classify(raw, info, runs):
    """Tone pair (200 or 400 Hz) and modulation (lateral = sum signal, vertical = difference signal) of each run, from a
    4 s excerpt in the middle of it, with the f1 amplitude."""
    fs = info["fs"]
    out = []
    for t0, t1 in runs:
        n = int(min(4.0, max(t1 - t0 - 1.0, 1.0)) * fs)
        a0 = int(0.5 * (t0 + t1) * fs) - n // 2
        seg = _stereo(wav_segment(raw, info, a0, n))
        best = None
        for name, sig in (("lateral", 0.5 * (seg[:, 0] + seg[:, 1])), ("vertical", 0.5 * (seg[:, 0] - seg[:, 1]))):
            for f1 in (400, 200):
                a = locate_peak(sig, fs, float(f1))[1]
                if best is None or a > best[0]:
                    best = (a, f1, name)
        out.append(dict(t0=t0, t1=t1, amp=best[0], f1=best[1], mod=best[2]))
    return out


def sideb_assign(info_runs, notes):
    """Table row of each run. The record has four groups in this order: lateral 400 Hz (+6 to +18 dB), vertical 400 Hz
    (+6 to +12), lateral 200 Hz (+6 to +18), vertical 200 Hz (+6 to +12). Runs are grouped by tone pair and modulation, the
    levels rise with time inside a group, and a missing band (the +18 dB bands are often missing because the cartridge
    mistracked) shows up as a level step larger than 3 dB. Returns [(table row, t0, t1)]."""
    by_key = {(t[1], t[2], t[3]): t for t in SIDEB_TRACKS}
    groups, cur = [], None
    for r in info_runs:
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
            notes.append(f"A second {key[0]} Hz {key[1]} group was found and left out.")
            continue
        seen.add(key)
        if len(runs) > n_max:
            raise ValueError(f"Found {len(runs)} {key[0]} Hz {key[1]} bands but the record has at most {n_max}. Check the recording.")
        a0, prev = runs[0]["amp"], -1
        for i, r in enumerate(runs):
            step_db = 20.0 * np.log10(max(r["amp"], 1e-9) / max(a0, 1e-9))
            k = int(round(step_db / 3.0)) if i else 0
            if k <= prev or 6 + 3 * k > top:
                k = prev + 1
            if i and abs(step_db - 3.0 * k) > 1.5:
                notes.append(f"{key[0]} Hz {key[1]} band at {r['t0']:.0f} s: level step is not a multiple of 3 dB, labelled +{6 + 3 * k} dB.")
            if k != i:
                notes.append(f"{key[0]} Hz {key[1]}: a band is missing below +{6 + 3 * k} dB.")
            prev = k
            trk = by_key.get((key[0], key[1], 6 + 3 * k))
            if trk is None:
                raise ValueError(f"No table row for {key[0]} Hz {key[1]} +{6 + 3 * k} dB.")
            out.append((trk, r["t0"], r["t1"]))
    return out


def sideb_measure(raw, info, progress=None):
    """The IMD bands found in side B: IMD of each channel (f2 = 4 kHz) and the measured tone frequencies. Bands are
    identified by tone pair and modulation, so a recording with some bands missing works. Returns (rows, notes).
    Raises ValueError if no band is found."""
    fs = info["fs"]
    runs = sideb_find_bands(raw, info)
    if not runs:
        raise ValueError("No two-tone bands found. The file should be side B of the CBS STR-112, not RIAA-equalised.")
    notes = [f"{len(runs)} bands found."]
    bands = sideb_assign(sideb_classify(raw, info, runs), notes)
    rows = []
    need = SIDEB_REV + 0.4
    for k, (trk, t0, t1) in enumerate(bands):
        no, f1n, mod, db_, pv, rad = trk
        imd, f1s, f2s = [], [], []
        base = int(t0 * fs)
        dur = t1 - t0
        if dur >= 27.0:
            starts = (6.0, 18.0)                                  # two excerpts inside the band
        else:                                                      # a shortened band
            s1 = max(0.5, 0.2 * dur)
            starts = (s1, min(max(s1 + need, 0.6 * dur), dur - 0.3 - need))
        for t in starts:
            a0 = base + int(t * fs)
            ex = _stereo(wav_segment(raw, info, a0, int((t + need) * fs) - int(t * fs)))
            m0 = int(0.2 * fs)
            w_ = slice(m0, m0 + int(SIDEB_REV * fs))
            imd.append([100.0 * (lo + up) / a2 for a2, lo, up in
                        (imd_first_order(ex[w_, c], fs, float(f1n), 4000.0) for c in (0, 1))])
            ref = 0.5 * (ex[:, 0] + ex[:, 1]) if mod == "lateral" else 0.5 * (ex[:, 0] - ex[:, 1])
            f1s.append(locate_peak(ref, fs, float(f1n))[0])
            f2s.append(locate_peak(ref, fs, 4000.0)[0])
        imd = np.array(imd)
        rows.append(dict(no=no, tones=f"{f1n}+4000", mod=mod, db=db_, rad_mm=rad * 1e3, pv_cms=pv * 100.0,
                         imd_L=round(float(imd[:, 0].mean()), 2), imd_R=round(float(imd[:, 1].mean()), 2),
                         f1=round(float(np.median(f1s)), 2), f2=round(float(np.median(f2s)), 2), t0=t0, t1=t1))
        if progress:
            progress((k + 1) / len(bands))
    return rows, notes


def sideb_formula(r, cut_vta):
    """Formula angle (size for lateral bands) from the raw IMD of one band: both channels, left, right."""
    v = 2 * np.pi * (r["rad_mm"] * 1e-3) * SIDEB_RPM / 60.0
    fac = float(np.cos(np.radians(cut_vta))) if r["mod"] == "vertical" else 1.0
    k = (r["f2"] / r["f1"]) * (r["pv_cms"] * 1e-2) * fac / v          # table velocity = source velocity along the axis
    out = []
    for imd in (0.5 * (r["imd_L"] + r["imd_R"]), r["imd_L"], r["imd_R"]):
        d = imd / 100.0 / k
        ang = (np.degrees(np.arctan(np.tan(np.radians(cut_vta)) + d)) - cut_vta) if r["mod"] == "vertical" \
            else np.degrees(np.arctan(d))
        out.append(round(float(ang), 2))
    return out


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
    """Cartridge yaw offset c [deg] such that the HTA at each radius is c + (arm tracking error there). The lateral
    formula gives only the size |HTA| of each band. The arm tracking error falls from the outer to the inner groove and
    a yaw offset moves the whole curve up or down, so the HTA is always larger at the outer radius than at the inner
    one (4/2, 2/0, 1/-1 and -1/-3 are all possible). c is fitted to the sizes by least squares on a fine grid.
    Returns (c, rms misfit, a second almost-as-good c or None)."""
    sizes, terr = np.asarray(sizes, float), np.asarray(terr, float)
    cs = np.arange(-12.0, 12.0 + 1e-9, 0.005)
    cost = ((np.abs(cs[:, None] + terr[None, :]) - sizes[None, :]) ** 2).sum(axis=1)
    i = int(np.argmin(cost))
    j = int(np.argmin(np.where(np.abs(cs - cs[i]) > 0.5, cost, np.inf)))
    alt = float(cs[j]) if cost[j] < 2.0 * cost[i] + 0.02 * len(sizes) else None
    return float(cs[i]), float(np.sqrt(cost[i] / len(sizes))), alt


def modulation_type(x):
    """Classify a stereo file: identical channels = mono (lateral), opposite channels = vertical, else stereo."""
    m, sd = 0.5 * (x[:, 0] + x[:, 1]), 0.5 * (x[:, 0] - x[:, 1])
    rm, rs = float(np.sqrt(np.mean(m ** 2))), float(np.sqrt(np.mean(sd ** 2)))
    if rm < 1e-9 and rs < 1e-9:
        return "silent", 0.0
    ratio = 20 * np.log10(max(rs, 1e-12) / max(rm, 1e-12))
    return ("mono" if ratio < -40 else "vertical" if ratio > 40 else "stereo"), float(ratio)


MOD_LABEL = {"mono": "Mono (lateral)", "vertical": "Vertical (out of phase)", "stereo": "Stereo", "silent": "Silent"}


def spectrum_dbfs(x, fs, nfft=16384):
    """Averaged Hann spectrum in dBFS (a full-scale sine reads 0 dB)."""
    w = np.hanning(nfft)
    hop = nfft // 2
    acc, cnt = np.zeros(nfft // 2 + 1), 0
    for i in range(0, max(len(x) - nfft, 0) + 1, hop):
        acc += np.abs(np.fft.rfft(x[i:i + nfft] * w)) ** 2
        cnt += 1
    amp = np.sqrt(acc / max(cnt, 1)) * 2.0 / w.sum()
    return np.fft.rfftfreq(nfft, 1.0 / fs), 20 * np.log10(np.maximum(amp, 1e-12))


@st.cache_data(show_spinner=False, max_entries=256)
def run_single(f, vpk, mode, d, e, L, r, vrec, res, hta=0.0, zen=0.0):
    cfg = RES[res]
    N = cfg["N"]
    n = N // 32                                   # coherent cycles in the window
    xc = vrec * (n / f) * np.arange(N) / N
    mR, mL = walls(mode, wall_fn(((f, vpk),), vrec))
    pR, pL = solve(xc, mR, mL, d, e, L, r, cfg["S"], cfg["E"], mode, hta, zen)
    sR, sLat, sVert = spec(pR), spec(pR - pL), spec(pR + pL)
    ref_lat = max(sLat[n], sVert[n])
    return dict(fund_db=db(sR[n], vpk / (2 * np.pi * f)),
                harm=np.array([db(sR[k * n], sR[n]) for k in range(2, 7)]),
                sum_hd2=db(sLat[2 * n], ref_lat), diff_hd2=db(sVert[2 * n], ref_lat))


def fmt_product(m, n):
    terms = [(c, nm) for c, nm in ((n, "f2"), (m, "f1")) if c != 0]
    terms.sort(key=lambda t: -t[0])
    s = ""
    for i, (c, nm) in enumerate(terms):
        a = abs(c)
        body = (str(a) if a != 1 else "") + nm
        s += (("+" if c > 0 else "\u2212") if (i > 0 or c < 0) else "") + body
    return s


def label_product(f, F1, F2, tol):
    best = None
    for m in range(-6, 7):
        for n in range(-6, 7):
            if (m == 0 and n == 0) or abs(m) + abs(n) > 8:
                continue
            if abs(m * F1 + n * F2 - f) < tol:
                o = abs(m) + abs(n)
                if best is None or o < best[0]:
                    best = (o, m, n)
    return fmt_product(best[1], best[2]) if best else "?"


@st.cache_data(show_spinner=False, max_entries=64)
def run_twotone(f1, f2, v1, v2, mode, d, e, L, r, vrec, res, hta=0.0, zen=0.0):
    """Two tones f1 < f2 (snapped to coherent bins).  Interaction = both - (f1 alone) - (f2 alone),
    so products that coincide with harmonics of a single tone (e.g. 400 Hz / 4 kHz) are separated."""
    cfg = RES[res]
    cyc = int(np.clip(round(40.0 / (f2 / f1)), 1, 64))
    T = cyc / f1
    b1 = cyc
    b2 = max(int(round(f2 * T)), b1 + 1)
    F1, F2 = b1 / T, b2 / T
    N = int(np.clip(pow2ceil(cfg["spp"] * b2), 1024, 8192))
    xc = vrec * T * np.arange(N) / N
    sp = {}
    for key, tn in (("both", ((F1, v1), (F2, v2))), ("f1", ((F1, v1),)), ("f2", ((F2, v2),))):
        mR, mL = walls(mode, wall_fn(tn, vrec))
        pR, pL = solve(xc, mR, mL, d, e, L, r, cfg["S"], cfg["E"], mode, hta, zen)
        sp[key] = {"ch": cspec(pR), "mono": cspec(pR - pL)}
    out = dict(F1=F1, F2=F2, b1=b1, b2=b2, N=N, T=T, freqs=np.arange(N // 2 + 1) / T)
    for nm in ("ch", "mono"):
        inter = np.abs(sp["both"][nm] - sp["f1"][nm] - sp["f2"][nm])
        car = max(np.abs(sp["f2"][nm][b2]), 1e-12)
        out["amp_" + nm] = inter / car
        out["spec_" + nm] = np.abs(sp["both"][nm])
        out["car_" + nm] = car
        sb = []
        for k in (1, 2, 3):
            lo, hi = b2 - k * b1, b2 + k * b1
            sb.append(100 * ((inter[lo] if lo > 0 else 0) + (inter[hi] if hi < len(inter) else 0)) / car)
        out["sb_" + nm] = sb
    return out


def top_lines(res_now, res_ref, n_lines=10, floor_db=-100.0):
    amp = res_now["amp_ch"].copy()
    amp[0] = 0
    amp[res_now["freqs"] > F_SHOW_MAX] = 0
    idx = np.argsort(amp)[::-1][:n_lines]
    tol = 0.25 / res_now["T"]
    rows = []
    for i in sorted(idx, key=lambda k: -amp[k]):
        a = db(amp[i], 1.0)
        if a < floor_db:
            continue
        f = res_now["freqs"][i]
        rows.append({"Product": label_product(f, res_now["F1"], res_now["F2"], tol),
                     "Freq [Hz]": round(float(f), 1),
                     "Now (re f2)": both(a),
                     "Matched (re f2)": both(db(res_ref["amp_ch"][i], 1.0))})
    return rows


# ----------------------------------------------------------------------------- plotting helpers
def finish(fig, ax, note):
    ax.text(0.02, 0.03, note, transform=ax.transAxes, va="bottom", ha="left",
            fontsize=BASE_FONT - 3, color=FG,
            bbox=dict(boxstyle="round,pad=0.35", fc="#2a2a2a", ec=GRID_C, alpha=0.92))
    fig.text(0.995, 0.005, f"{SCRIPT_NAME}  REV{REV}", ha="right", va="bottom",
             fontsize=BASE_FONT - 4, color="#8a8a8a")
    fig.tight_layout(rect=(0, 0.02, 1, 1))


def add_pct_axis(ax, label="Amplitude ratio [%]"):
    """Right-hand axis in percent for a dB axis (decade ticks, fixed locator/formatter)."""
    lo, hi = ax.get_ylim()
    ticks = [10.0 ** k for k in range(-6, 5) if lo <= 20 * np.log10(10.0 ** k / 100.0) <= hi]
    if not ticks:
        return
    sec = ax.secondary_yaxis("right", functions=(
        lambda y: 100.0 * 10 ** (np.asarray(y, float) / 20.0),
        lambda p: 20 * np.log10(np.maximum(np.asarray(p, float), 1e-12) / 100.0)))
    sec.yaxis.set_major_locator(FixedLocator(ticks))
    sec.yaxis.set_major_formatter(FixedFormatter([f"{t:g} %" for t in ticks]))
    sec.yaxis.set_minor_locator(FixedLocator([]))
    sec.set_ylabel(label)


def show(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def csv_bytes(header, rows):
    buf = io.StringIO()
    buf.write(",".join(header) + "\n")
    for r_ in rows:
        buf.write(",".join(str(x) for x in r_) + "\n")
    return buf.getvalue().encode("utf-8")


def log_freq_axis(ax, fmin, fmax):
    ticks = [t for t in (100, 200, 500, 1000, 2000, 5000, 10000, 20000) if fmin * 0.9 <= t <= fmax * 1.1]
    ax.set_xscale("log")
    ax.set_xlim(fmin * 0.85, fmax * 1.15)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{t / 1000:g}k" if t >= 1000 else f"{t}" for t in ticks]))
    ax.xaxis.set_minor_locator(FixedLocator([]))


def arm_tracking_error(r_mm, l_eff, d_piv, off_deg):
    """Horizontal tracking angle error [deg] of a pivoted arm at groove radius r_mm (mm): the angle between the
    headshell axis and the groove tangent. Positive = headshell axis turned so that the outer (right) wall
    contact point is the more forward one, i.e. the same sign as the HTA input (right channel leads).
    Returns None when the arm cannot reach that radius."""
    q = (r_mm * r_mm + l_eff * l_eff - d_piv * d_piv) / (2.0 * r_mm * l_eff)
    if abs(q) >= 1.0:
        return None
    return float(np.degrees(np.arcsin(q)) - off_deg)


# ----------------------------------------------------------------------------- page
with st.sidebar:
    with st.expander("User guide: explanation and method", expanded=False):
        st.markdown(USER_GUIDE)
    st.header("Record and stylus")
    rad = st.number_input("Groove radius [mm]", 50.0, 150.0, 60.0, 1.0)
    rpm = st.selectbox("Speed [rpm]", [33.33, 45.0, 78.0], index=0)
    vrec = 2 * np.pi * rad * 1000.0 * rpm / 60.0               # um/s
    st.caption(f"Groove speed {vrec / 1e6:.3f} m/s")
    L = st.number_input("Contact line length L [\u00b5m]", 4.0, 60.0, 38.0, 1.0)
    r_t = st.number_input("Ridge radius r [\u00b5m]", 1.0, 3.0, 2.5, 0.1)
    depth = st.number_input("Groove depth [\u00b5m]", 10.0, 60.0, 28.0, 1.0)
    if L > depth / C45:
        st.warning(f"L is longer than the groove wall ({depth / C45:.1f} \u00b5m).")

    st.header("Cutting angles (reference)")
    cut_sra = st.number_input("Cut SRA [\u00b0]", 80.0, 100.0, 92.0, 0.1)
    cut_vta = st.number_input("Cut VTA [\u00b0]", 10.0, 30.0, 16.5, 0.1)
    cut_hta = float(st.number_input("Cut HTA [\u00b0]", -15.0, 15.0, 0.0, 0.05, format="%.2f", key="cut_hta",
                                    help="The horizontal tracking angle the record was cut with (its own lateral skew). "
                                         "The HTA error that distorts is the playback HTA minus this. Like the cut VTA and "
                                         "SRA it is the reference: 0 = the record was cut square. The Side B tab uses it as "
                                         "its reference HTA."))

    st.header("Playback angles")
    rigid = st.checkbox("Link playback SRA to VTA: SRA = VTA + X", value=False,
                        help="Off: playback SRA and VTA are set independently. On: the cartridge fixes the relation "
                             "SRA = VTA + X, so you set the VTA and X and the SRA follows. The cut angles above are always "
                             "set separately and do not affect X.")
    if "rig_x" not in st.session_state:
        st.session_state["rig_x"] = 70.0
    x_off = st.number_input("X = SRA minus VTA of the cartridge [\u00b0]", 40.0, 110.0, step=0.05, format="%.2f", key="rig_x",
                            disabled=not rigid)
    if "vta_val" not in st.session_state:
        st.session_state["vta_val"] = 20.5
    if rigid:
        st.session_state["sra_val"] = float(min(max(st.session_state["vta_val"] + x_off, cut_sra - 30.0), cut_sra + 30.0))
    if "sra_val" not in st.session_state:
        st.session_state["sra_val"] = float(cut_sra)
    sra = float(st.number_input("Playback SRA [\u00b0]", max(float(cut_sra) - 30.0, 0.0), float(cut_sra) + 30.0, step=0.05,
                                format="%.2f", key="sra_val", disabled=rigid))
    vta = angle_input("Playback VTA [\u00b0]", "vta_val", float(cut_vta))
    if rigid:
        st.caption(f"Linked: SRA = VTA + X = {vta:.2f} + {x_off:.2f} = {sra:.2f}\u00b0")
    with st.expander("Tonearm alignment (optional)", expanded=False):
        arm_l = st.number_input("Effective length [mm]", 150.0, 400.0, 233.15, 0.01, format="%.2f", key="arm_l")
        arm_d = st.number_input("Pivot to spindle [mm]", 150.0, 400.0, 215.35, 0.01, format="%.2f", key="arm_d")
        arm_o = st.number_input("Offset angle [\u00b0]", 0.0, 40.0, 23.64, 0.01, format="%.2f", key="arm_o")
        arm_e = arm_tracking_error(rad, arm_l, arm_d, arm_o)
        arm_on = st.checkbox("Add the arm tracking error to HTA", value=False, key="arm_on")
        arm_flip = st.checkbox("Flip its sign", value=False, key="arm_flip",
                               help="The sign follows from the usual layout (right-hand pivot, clockwise record, right "
                                    "channel on the outer wall). Flip it if your arm or channel order differs.")
        if arm_e is None:
            st.warning("The arm cannot reach this groove radius with these dimensions.")
            arm_e = 0.0
        arm_term = (-arm_e if arm_flip else arm_e) if arm_on else 0.0
        st.caption(f"Tracking error at {rad:g} mm: **{arm_e:+.2f}\u00b0** (positive = right channel leads). "
                   f"{'Included in HTA.' if arm_on else 'Not included: the HTA box below is the total.'}")
    hta_in = float(st.number_input("HTA error [\u00b0] (cartridge yaw)", -15.0, 15.0, 0.0, step=0.05, format="%.2f", key="hta_val",
                                help="Horizontal tracking angle error: the whole cartridge is turned in the horizontal plane, "
                                     "so the stylus moves along a line that is not the groove tangent. Gives a phase "
                                     "modulation of the lateral motion (like VTA, but sideways), and turns the tip, which "
                                     "adds skew to both walls and a timing offset between the channels. 0 = matched. "
                                     "With the arm tracking error switched on in the box above, this is the extra yaw "
                                     "of the cartridge in the headshell."))
    hta = hta_in + arm_term - cut_hta
    if arm_on or cut_hta != 0.0:
        st.caption(f"HTA error used: {hta_in:+.2f} + arm {arm_term:+.2f} - cut {cut_hta:+.2f} = **{hta:+.2f}\u00b0**")
    zen = float(st.number_input("Zenith error [\u00b0] (tip against cantilever)", -15.0, 15.0, 0.0, step=0.05, format="%.2f",
                                key="zen_val",
                                help="The tip is turned in the horizontal plane relative to the cantilever. The motion axis "
                                     "stays aligned, so there is no phase modulation, but the tip yaw is HTA + zenith, "
                                     "which sets the wall skew and the channel timing offset. 0 = matched."))

    st.header("Modulation")
    mode_label = st.radio("Signal", list(MODES.keys()), index=0)
    mode = MODES[mode_label]
    res = st.selectbox("Resolution", list(RES.keys()), index=0,
                       help="Fast is the default (about 3x quicker than Normal; the harmonic levels agree "
                            "to a few tenths of a dB). Use Normal or Fine for final numbers.")

d_err = float(sra - cut_sra)
e_err = float(vta - cut_vta)


def exact_angle(err, cut_tilt):
    """Effective error angle in the exact tangent form: tan(eff) = tan(cut_tilt + err) - tan(cut_tilt).
    cut_tilt is the tilt from the vertical of the cutting line or axis (VTA itself; SRA - 90 deg)."""
    return float(np.degrees(np.arctan(np.tan(np.radians(cut_tilt + err)) - np.tan(np.radians(cut_tilt)))))


d_eff = exact_angle(d_err, float(cut_sra) - 90.0)     # engine input for the SRA error
e_eff = exact_angle(e_err, float(cut_vta))            # engine input for the VTA error
vert_ext = L * C45
skew_w = vert_ext * np.tan(np.radians(d_eff))
tip_yaw = hta + zen
yaw_skew = vert_ext * np.sin(np.radians(tip_yaw))          # extra skew of the right wall (left wall: minus)
yaw_delay = yaw_skew                                       # contact-centre offset between the walls [um], along the groove
with st.sidebar:
    st.markdown("---")
    st.markdown(f"**SRA error** {d_err:+.1f}\u00b0  \n**VTA error** {e_err:+.1f}\u00b0  \n"
                f"**HTA error** {hta:+.2f}\u00b0  \n**Zenith error** {zen:+.2f}\u00b0  \n"
                f"Contact line vertical extent {vert_ext:.1f} \u00b5m  \n"
                f"Forward skew w = {skew_w:+.2f} \u00b5m  \n"
                f"Exact tangent form: effective SRA {d_eff:+.2f}\u00b0, VTA {e_eff:+.2f}\u00b0  \n"
                f"Tip yaw {tip_yaw:+.2f}\u00b0: wall skew {skew_w + yaw_skew:+.2f} / {skew_w - yaw_skew:+.2f} \u00b5m (R / L), "
                f"channel offset {yaw_delay:.2f} \u00b5m")
yaw_txt = f"  HTA {hta:+.2f}\u00b0  zenith {zen:+.2f}\u00b0" if (hta != 0.0 or zen != 0.0) else ""

note_now = (f"SRA {sra:.1f}\u00b0 ({d_err:+.1f}\u00b0)  VTA {vta:.1f}\u00b0 ({e_err:+.1f}\u00b0){yaw_txt}\n"
            f"L={L:g} \u00b5m  r={r_t:g} \u00b5m  {mode}  R={rad:g} mm")

tab1, tab2, tab3, tabw, tabsb, tab4 = st.tabs(["Single tone", "Two-tone IMD", "Sweeps", "WAV distortion generator",
                                               "Side B (CBS STR-112)", "Geometry and notes"])

# ----------------------------------------------------------------------------- tab 1
with tab1:
    c1, c2 = st.columns(2)
    f_s = c1.number_input("Tone frequency [Hz]", 100.0, 20000.0, 1000.0, 100.0, key="f_s")
    v_s = c2.number_input("Peak velocity per wall [cm/s]", 0.1, 15.0, 5.0, 0.5, key="v_s",
                          help="Flat groove velocity (no RIAA weighting).")
    with st.spinner("Simulating..."):
        now = run_single(f_s, v_s * CM, mode, d_eff, e_eff, L, r_t, vrec, res, hta, zen)
        ref = run_single(f_s, v_s * CM, mode, 0.0, 0.0, L, r_t, vrec, res)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"2nd harmonic ({pct_of(now['harm'][0]):.3g} %)", f"{now['harm'][0]:.1f} dB",
              f"{now['harm'][0] - ref['harm'][0]:+.1f} dB vs matched ({pct_of(ref['harm'][0]):.3g} %)",
              delta_color="inverse")
    m2.metric(f"3rd harmonic ({pct_of(now['harm'][1]):.3g} %)", f"{now['harm'][1]:.1f} dB",
              f"{now['harm'][1] - ref['harm'][1]:+.1f} dB vs matched ({pct_of(ref['harm'][1]):.3g} %)",
              delta_color="inverse")
    m3.metric(f"Fundamental ({pct_of(now['fund_db']):.4g} % of ideal)", f"{now['fund_db']:.2f} dB",
              f"{now['fund_db'] - ref['fund_db']:+.2f} dB vs matched", delta_color="off")
    m4.metric(f"2nd harm. in mono sum ({pct_of(max(now['sum_hd2'], -120)):.3g} %)",
              f"{max(now['sum_hd2'], -120):.0f} dB",
              help="Even-order products are common-mode in the two walls and cancel in a mono (L+R) sum. "
                   "Floor -120 dB.")
    fig, ax = plt.subplots(figsize=(9, 4.4))
    k = np.arange(2, 7)
    w = 0.38
    ax.bar(k - w / 2, ref["harm"], w, color=C_MATCH, label="Matched (tracing only)")
    ax.bar(k + w / 2, now["harm"], w, color=C_NOW, label="Current")
    ax.set_xticks(k)
    ax.set_xticklabels([f"H{i}" for i in k])
    ax.set_ylim(-100, 0)
    ax.set_ylabel("Level re fundamental [dB]")
    ax.set_title(f"Harmonics of a {f_s:g} Hz tone at {v_s:g} cm/s peak")
    ax.legend(loc="upper right")
    add_pct_axis(ax, "Ratio to fundamental [%]")
    finish(fig, ax, note_now)
    show(fig)

    thd_now = 10 * np.log10(np.sum(10 ** (now["harm"] / 10)))
    thd_ref = 10 * np.log10(np.sum(10 ** (ref["harm"] / 10)))
    trows = []
    for i, nm in enumerate(["H2", "H3", "H4", "H5", "H6"]):
        trows.append({"Component": nm, "Now [dB]": round(float(now["harm"][i]), 1),
                      "Now [%]": round3(pct_of(now["harm"][i])),
                      "Matched [dB]": round(float(ref["harm"][i]), 1), "Matched [%]": round3(pct_of(ref["harm"][i])),
                      "Change [dB]": round(float(now["harm"][i] - ref["harm"][i]), 1)})
    trows.append({"Component": "THD (H2-H6, rss)", "Now [dB]": round(float(thd_now), 1),
                  "Now [%]": round3(pct_of(thd_now)), "Matched [dB]": round(float(thd_ref), 1),
                  "Matched [%]": round3(pct_of(thd_ref)), "Change [dB]": round(float(thd_now - thd_ref), 1)})
    trows.append({"Component": "Fundamental (re ideal wall)", "Now [dB]": round(float(now["fund_db"]), 2),
                  "Now [%]": round3(pct_of(now["fund_db"])), "Matched [dB]": round(float(ref["fund_db"]), 2),
                  "Matched [%]": round3(pct_of(ref["fund_db"])),
                  "Change [dB]": round(float(now["fund_db"] - ref["fund_db"]), 2)})
    if now["sum_hd2"] > -120:
        trows.append({"Component": "H2 in mono L+R sum", "Now [dB]": round(float(now["sum_hd2"]), 1),
                      "Now [%]": round3(pct_of(now["sum_hd2"])),
                      "Matched [dB]": round(float(ref["sum_hd2"]), 1) if ref["sum_hd2"] > -120 else None,
                      "Matched [%]": round3(pct_of(ref["sum_hd2"])) if ref["sum_hd2"] > -120 else None,
                      "Change [dB]": None})
    st.dataframe(trows, use_container_width=True, hide_index=True)
    st.caption("dB = 20 log10(amplitude ratio); % = 100 x amplitude ratio to the fundamental "
               "(-20 dB = 10 %, -40 dB = 1 %, -60 dB = 0.1 %). Harmonics are of the stylus displacement; a magnetic "
               "cartridge outputs velocity, which raises HD2 by 6 dB and HD3 by 9.5 dB.")

    # hand estimate (small-signal) next to the simulation
    k_w = 2 * np.pi * f_s / vrec
    hd2_sra = (4 / (3 * np.pi)) * k_w * abs(skew_w) / 2
    uz = {"lateral": 0.0, "right": C45, "vertical": 2 * C45}[mode]
    hd2_vta = (v_s * CM / vrec) * uz * abs(np.tan(np.radians(e_eff))) / 2
    uy = {"lateral": 2 * C45, "right": C45, "vertical": 0.0}[mode]
    hd2_hta = (v_s * CM / vrec) * uy * abs(np.tan(np.radians(hta))) / 2
    hd2_yaw = (4 / (3 * np.pi)) * k_w * abs(yaw_skew) / 2          # skew from the tip yaw, same form as the SRA term
    hd2_tr = 10 ** (ref["harm"][0] / 20)
    est = np.hypot(hd2_tr + hd2_sra + hd2_yaw, np.hypot(hd2_vta, hd2_hta))
    st.caption(f"Small-signal hand estimate of the 2nd harmonic: {20 * np.log10(max(est, 1e-9)):.1f} dB "
               f"(tracing {20 * np.log10(max(hd2_tr, 1e-9)):.1f}, SRA term {20 * np.log10(max(hd2_sra, 1e-9)):.1f}, "
               f"VTA term {20 * np.log10(max(hd2_vta, 1e-9)):.1f}, HTA term {20 * np.log10(max(hd2_hta, 1e-9)):.1f}, "
               f"tip-yaw skew term {20 * np.log10(max(hd2_yaw, 1e-9)):.1f} dB; SRA, tip-yaw skew and tracing add in phase "
               f"(the skew terms are an upper-bound shape, the exact sign depends on the angles), "
               f"the VTA and HTA phase-modulation terms are in quadrature).")

# ----------------------------------------------------------------------------- tab 2
with tab2:
    pname = st.selectbox("Preset", list(PRESETS.keys()), index=0)
    p_f1, p_f2, p_db, p_v, p_w = PRESETS[pname]
    custom = pname == "Custom"
    a1, a2, a3, a4, a5 = st.columns(5)
    f1 = a1.number_input("Lower tone f1 [Hz]", 20.0, 20000.0, p_f1, 10.0, key=f"f1_{pname}")
    f2 = a2.number_input("Upper tone f2 [Hz]", 100.0, 22000.0, p_f2, 10.0, key=f"f2_{pname}")
    lf_db = a3.number_input("f1 level re f2 [dB]", -30.0, 30.0, p_db, 1.0, key=f"db_{pname}")
    v_ref = a4.number_input("f2 peak velocity [cm/s]", 0.1, 10.0, p_v, 0.25, key=f"v2_{pname}")
    weight = a5.selectbox("Level weighting", ["Flat", "RIAA"], index=0 if p_w == "Flat" else 1, key=f"w_{pname}",
                          help="Flat: levels are groove velocities (no RIAA). RIAA: levels are electrical, "
                               "groove velocity follows the RIAA recording curve (re 1 kHz).")
    if f2 <= f1 * 1.01:
        st.error("f2 must be at least 1% above f1.")
    else:
        g1 = riaa_cut_gain(f1) if weight == "RIAA" else 1.0
        g2 = riaa_cut_gain(f2) if weight == "RIAA" else 1.0
        v2_g = v_ref * g2 * CM
        v1_g = v_ref * g2 * 10 ** (lf_db / 20) * (g1 / g2) * CM
        st.caption(f"Groove velocity used: f1 {v1_g / CM:.2f} cm/s peak, f2 {v2_g / CM:.2f} cm/s peak "
                   f"(slope ratio f1/f2 = {v1_g / v2_g:.2f}).")
        sig2 = (f1, f2, v1_g, v2_g, mode, d_eff, e_eff, L, r_t, vrec, res, hta, zen)
        if st.button("Run two-tone analysis", key="run2"):
            with st.spinner("Simulating three runs (both tones, each alone)..."):
                rn = run_twotone(*sig2)
                rr = run_twotone(f1, f2, v1_g, v2_g, mode, 0.0, 0.0, L, r_t, vrec, res)
            st.session_state["tt"] = dict(sig=sig2, now=rn, ref=rr, note=note_now, pname=pname, riaa=(weight == "RIAA"))
        tt = st.session_state.get("tt")
        if tt is None:
            st.info("Press **Run two-tone analysis**.")
        else:
            if tt["sig"] != sig2:
                st.warning("Showing the previous run; settings have changed since.")
            rn, rr = tt["now"], tt["ref"]
            st.caption(f"Analysis grid: f1 = {rn['F1']:.1f} Hz, f2 = {rn['F2']:.1f} Hz (snapped to coherent "
                       f"bins), window {rn['T'] * 1000:.1f} ms, N = {rn['N']}, FFT bin spacing {1 / rn['T']:.0f} Hz.")
            fz = rn["F2"] >= 3 * rn["F1"]

            st.markdown("**Simulated output FFT**")
            k0, k1, k2, k3, k4 = st.columns(5)
            okind = k0.selectbox("Output", ["Velocity (magnetic cartridge)", "Groove displacement"], key="fft_kind")
            chans = ["Channel (R)", "Mono sum (L+R)"] if mode == "lateral" else ["Channel (R)"]
            chsel = k1.selectbox("Signal", chans, key="fft_ch")
            fkey = f"{pname}_{int(f1)}_{int(f2)}"
            lo_def = 0.0 if not fz else float(max(20.0, round(f1 / 2)))
            lo = k2.number_input("From [Hz]", 0.0, 50000.0, lo_def, 50.0, key="fft_lo_" + fkey)
            hi = k3.number_input("To [Hz]", 100.0, 100000.0, float(round(1.5 * f2, -2)), 100.0, key="fft_hi_" + fkey)
            floor_db = k4.number_input("Floor [dB]", -160.0, -40.0, -100.0, 10.0, key="fft_fl")
            key_ = "mono" if chsel.startswith("Mono") else "ch"
            frq = rn["freqs"]
            sel = (frq >= lo) & (frq <= hi) & (frq > 0)
            if not sel.any():
                st.warning("No FFT bins in that range.")
            else:
                w_ = out_weight(frq, rn["F2"], okind, tt["riaa"])
                y_ref = 20 * np.log10(np.maximum(rr["spec_" + key_] * w_ / rr["car_" + key_], 1e-12))
                y_now = 20 * np.log10(np.maximum(rn["spec_" + key_] * w_ / rr["car_" + key_], 1e-12))
                top = float(np.ceil((max(y_now[sel].max(), y_ref[sel].max()) + 4) / 10) * 10)
                fig, ax = plt.subplots(figsize=(10, 4.9))
                for yy_, col, lw_, al, lab in ((y_ref, C_MATCH, 5, 0.55, "Matched (tracing only)"),
                                               (y_now, C_NOW, 2, 0.95, "Current")):
                    mk = sel & (yy_ > floor_db)
                    ax.vlines(frq[mk], floor_db, yy_[mk], color=col, lw=lw_, alpha=al, label=lab)
                    ax.plot(frq[mk], yy_[mk], "o", color=col, ms=4 if col == C_NOW else 7, alpha=al)
                marks = [(rn["F1"], "f1"), (rn["F2"], "f2")]
                if fz:
                    for k_ in (1, 2, 3):
                        marks += [(rn["F2"] - k_ * rn["F1"], f"f2\u2212{k_ if k_ > 1 else ''}f1"),
                                  (rn["F2"] + k_ * rn["F1"], f"f2+{k_ if k_ > 1 else ''}f1")]
                for xx, nm_ in marks:
                    ib = int(round(xx * rn["T"]))
                    if lo <= xx <= hi and 0 < ib < len(frq) and y_now[ib] > floor_db:
                        ax.text(xx, y_now[ib] + 2.0, nm_, rotation=90, ha="center", va="bottom",
                                fontsize=BASE_FONT - 4, color=FG)
                ax.set_xlim(lo, hi)
                ax.set_ylim(floor_db, top + 14)
                ax.set_xlabel("Frequency [Hz]")
                ax.set_ylabel("Level re matched f2 carrier [dB]")
                ax.set_title(f"Simulated output FFT: {rn['F1']:g} Hz + {rn['F2']:g} Hz  ({chsel}, "
                             f"{'velocity' if okind.startswith('Velocity') else 'displacement'}"
                             f"{', RIAA' if tt['riaa'] else ', no RIAA'})")
                ax.legend(loc="upper right")
                add_pct_axis(ax, "Ratio to matched f2 carrier [%]")
                finish(fig, ax, tt["note"])
                show(fig)
                msg = "0 dB is the f2 carrier of the matched run, so carrier loss shows as a small negative level."
                if abs(rn["F2"] / rn["F1"] - round(rn["F2"] / rn["F1"])) < 1e-6:
                    msg += (f" f2 is the {round(rn['F2'] / rn['F1'])}th harmonic of f1, so the lines at multiples of "
                            f"f1 contain both f1 harmonics and intermodulation sidebands; the tables below separate them.")
                st.caption(msg)

            st.markdown("**Intermodulation products only** (each tone's own harmonics subtracted)")
            st.caption("This plot and the two tables below are in groove displacement, relative to the f2 carrier. The output "
                       "FFT above (velocity setting) and the WAV generator are in velocity: a line at frequency f is larger by "
                       "f / f2 there (for example x0.9 at 3600 Hz and x1.1 at 4400 Hz for f2 = 4 kHz, x0.1 at 400 Hz). "
                       "The WAV generator also contains each tone's own harmonics, the tables here do not.")
            xlo, xhi = (max(rn["F2"] - 6 * rn["F1"], 0.0), rn["F2"] + 6 * rn["F1"]) if fz else \
                       (0.0, min(F_SHOW_MAX, 2.2 * rn["F2"]))
            fig, ax = plt.subplots(figsize=(9.5, 4.6))
            fr = rn["freqs"]
            sel = (fr >= xlo) & (fr <= xhi)
            for res_, col, lab, off in ((rr, C_MATCH, "Matched (tracing only)", -0.0), (rn, C_NOW, "Current", 0.0)):
                a_db = 20 * np.log10(np.maximum(res_["amp_ch"], 1e-12))
                yy = np.clip(a_db[sel], -110, 0)
                ax.vlines(fr[sel] + off, -110, yy, color=col, lw=2 if col == C_NOW else 3,
                          alpha=0.95 if col == C_NOW else 0.55, label=lab)
            ax.set_ylim(-110, 0)
            ax.set_xlim(xlo, xhi)
            ax.set_xlabel("Frequency [Hz]")
            ax.set_ylabel("Interaction product re f2 carrier [dB]")
            ax.set_title("Intermodulation products (per-channel output)")
            ax.legend(loc="upper right")
            add_pct_axis(ax, "Ratio to f2 carrier [%]")
            finish(fig, ax, tt["note"])
            show(fig)
            rows = top_lines(rn, rr)
            if rows:
                st.markdown("**Strongest interaction products**")
                st.dataframe(rows, use_container_width=True, hide_index=True)
            if fz:
                sb_rows = []
                for k_ in range(3):
                    sb_rows.append({"Sidebands": f"f2 \u00b1 {k_ + 1}\u00b7f1  ({rn['F2'] - (k_ + 1) * rn['F1']:.0f} / "
                                                 f"{rn['F2'] + (k_ + 1) * rn['F1']:.0f} Hz)",
                                    "Channel now": both_pct(rn["sb_ch"][k_]),
                                    "Channel matched": both_pct(rr["sb_ch"][k_]),
                                    "Mono L+R now": both_pct(rn["sb_mono"][k_]) if mode == "lateral" else None,
                                    "Mono L+R matched": both_pct(rr["sb_mono"][k_]) if mode == "lateral" else None})
                st.markdown("**SMPTE-type sideband sums (relative to the f2 carrier)**")
                st.dataframe(sb_rows, use_container_width=True, hide_index=True)
                if mode == "lateral":
                    st.caption("In a mono lateral sum the odd sidebands (\u00b1f1, \u00b13f1) are 2nd/4th-order "
                               "products and cancel; only the even sidebands remain.")

# ----------------------------------------------------------------------------- tab 3
with tab3:
    st.markdown("Sweeps use the **Fast** grid and run on demand.")
    kind = st.radio("Sweep", ["HD2 vs frequency (single tone)", "SRA x VTA map (single-tone HD2)"], horizontal=True)
    cv = st.number_input("Peak velocity per wall [cm/s] (flat)", 0.1, 15.0, 5.0, 0.5, key="v_sweep")
    if kind.startswith("HD2"):
        fl = [250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 12000.0, 16000.0]
        sig3 = ("f", cv, mode, d_eff, e_eff, L, r_t, vrec, hta, zen)
        if st.button("Run frequency sweep", key="runf"):
            prog = st.progress(0.0)
            scen = {"matched": (0.0, 0.0, 0.0, 0.0), "SRA only": (d_eff, 0.0, 0.0, 0.0), "VTA only": (0.0, e_eff, 0.0, 0.0)}
            if hta != 0.0 or zen != 0.0:
                scen["HTA + zenith only"] = (0.0, 0.0, hta, zen)
                scen["All errors"] = (d_eff, e_eff, hta, zen)
            else:
                scen["SRA + VTA"] = (d_eff, e_eff, 0.0, 0.0)
            rows = {k_: [] for k_ in scen}
            tot = len(fl) * len(scen)
            c = 0
            for nm, (dd, ee, hh, zz_) in scen.items():
                for ff in fl:
                    rows[nm].append(run_single(ff, cv * CM, mode, dd, ee, L, r_t, vrec, "Fast", hh, zz_)["harm"][0])
                    c += 1
                    prog.progress(c / tot)
            prog.empty()
            st.session_state["fs"] = dict(sig=sig3, rows=rows, note=note_now)
        fs = st.session_state.get("fs")
        if fs is None:
            st.info("Press **Run frequency sweep**.")
        else:
            if fs["sig"] != sig3:
                st.warning("Showing the previous run; settings have changed since.")
            fig, ax = plt.subplots(figsize=(9.5, 4.8))
            sty = {"matched": (C_MATCH, "-"), "SRA only": (C_SRA, "--"), "VTA only": (C_VTA, "--"), "SRA + VTA": (C_NOW, "-"),
                   "HTA + zenith only": ("#c77dff", "--"), "All errors": (C_NOW, "-")}
            for nm, ys in fs["rows"].items():
                ax.plot(fl, ys, color=sty[nm][0], ls=sty[nm][1], marker="o", lw=2.2, label=nm)
            log_freq_axis(ax, fl[0], fl[-1])
            ax.set_xlabel("Frequency [Hz]")
            ax.set_ylabel("2nd harmonic re fundamental [dB]")
            ax.set_title("2nd harmonic vs frequency")
            ax.legend(loc="lower right")
            add_pct_axis(ax, "Ratio to fundamental [%]")
            finish(fig, ax, fs["note"])
            show(fig)
            kk = list(fs["rows"].keys())
            st.download_button("Download CSV", csv_bytes(["f_Hz"] + [k_ + "_dB" for k_ in kk] + [k_ + "_pct" for k_ in kk],
                               [[int(fl[i])] + [round(float(fs["rows"][k_][i]), 2) for k_ in kk]
                                + [round3(pct_of(fs["rows"][k_][i])) for k_ in kk] for i in range(len(fl))]),
                               file_name="hd2_vs_frequency.csv", mime="text/csv")
    else:
        g1_, g2_, g3_ = st.columns(3)
        fmap = g1_.number_input("Tone frequency [Hz]", 100.0, 20000.0, 1000.0, 100.0, key="f_map")
        span = g2_.number_input("Max error [\u00b1\u00b0]", 1.0, 8.0, 4.0, 1.0, key="span_map")
        ncell = int(g3_.number_input("Grid points per axis", 3, 9, 5, 2, key="n_map"))
        sig3 = ("m", fmap, cv, span, ncell, mode, L, r_t, vrec, hta, zen, float(cut_sra), float(cut_vta))
        if st.button("Compute map", key="runm"):
            ds = np.linspace(-span, span, ncell)
            es = np.linspace(-span, span, ncell)
            grid = np.zeros((ncell, ncell))
            prog = st.progress(0.0)
            c = 0
            for i, ee in enumerate(es):
                for j, dd in enumerate(ds):
                    grid[i, j] = run_single(fmap, cv * CM, mode, exact_angle(float(dd), float(cut_sra) - 90.0), exact_angle(float(ee), float(cut_vta)), L, r_t, vrec, "Fast", hta, zen)["harm"][0]
                    c += 1
                    prog.progress(c / (ncell * ncell))
            prog.empty()
            st.session_state["mp"] = dict(sig=sig3, ds=ds, es=es, grid=grid, note=note_now)
        mp = st.session_state.get("mp")
        if mp is None:
            st.info("Press **Compute map**.")
        else:
            if mp["sig"] != sig3:
                st.warning("Showing the previous run; settings have changed since.")
            fig, ax = plt.subplots(figsize=(8.2, 5.8))
            ds, es, grid = mp["ds"], mp["es"], mp["grid"]
            im = ax.imshow(grid, origin="lower", cmap="magma_r", aspect="auto",
                           extent=(ds[0] - (ds[1] - ds[0]) / 2, ds[-1] + (ds[1] - ds[0]) / 2,
                                   es[0] - (es[1] - es[0]) / 2, es[-1] + (es[1] - es[0]) / 2))
            for i in range(len(es)):
                for j in range(len(ds)):
                    ax.text(ds[j], es[i], f"{grid[i, j]:.1f} dB\n{pct_of(grid[i, j]):.3g} %", ha="center", va="center",
                            fontsize=BASE_FONT - (4 if ncell <= 5 else 7),
                            color="white" if grid[i, j] > np.median(grid) else "black")
            ax.plot([d_err], [e_err], marker="x", color=C_SRA, ms=11, mew=2.5, label="Current setting")
            ax.set_xlabel("SRA error [\u00b0]")
            ax.set_ylabel("VTA error [\u00b0]")
            ax.set_title(f"2nd harmonic [dB and %], {fmap:g} Hz at {cv:g} cm/s")
            ax.grid(False)
            ax.legend(loc="lower right")
            cb = fig.colorbar(im, ax=ax)
            cb.set_label("dB re fundamental")
            finish(fig, ax, mp["note"])
            show(fig)
            if hta != 0.0 or zen != 0.0:
                st.caption(f"The map includes the sidebar HTA ({hta:+.2f}\u00b0) and zenith ({zen:+.2f}\u00b0) errors as a fixed background.")
            if mode == "lateral":
                st.caption("Mono lateral modulation: VTA error has no first-order effect, so the map varies along the SRA axis only.")

# ----------------------------------------------------------------------------- tab: WAV generator
with tabw:
    st.subheader("WAV distortion generator")
    st.caption("Adds the distortion that the SRA and VTA errors set in the sidebar would cause to a WAV file. "
               "The file is taken as the ideal playback signal, converted to groove modulation, run through the "
               "stylus model on both walls (left channel = left wall, right channel = right wall), and converted back. "
               "Contact length, ridge radius, groove radius and speed come from the sidebar. Test signals follow the "
               "sidebar *Signal* setting; for an uploaded file the file decides the modulation (identical channels = "
               "lateral, opposite channels = vertical).")
    src_kind = st.radio("Source", ["Upload a WAV file", "Test signal: 400 Hz + 4 kHz, 12 dB apart",
                                   "Test signal: 1 kHz tone"], key="wav_src")
    is_up = src_kind.startswith("Upload")
    raw, winfo, up = None, None, None
    lat_like = False
    if is_up:
        up = st.file_uploader("WAV file (PCM 8/16/24/32-bit or float; mono or stereo)", type=["wav", "wave"],
                              key="wav_up")
        if up is None:
            st.info("Choose a WAV file, or pick a test signal above.")
        else:
            raw = up.getvalue()
            try:
                winfo = wav_parse(raw)
            except ValueError as err_:
                st.error(str(err_))
                raw = None
        if winfo is not None:
            dur_tot = winfo["nframes"] / winfo["fs"]
            st.caption(f"{up.name}: {winfo['fs']} Hz, {winfo['ch']} channel(s), {winfo['bits']}-bit, {dur_tot:.1f} s")
            w1, w2 = st.columns(2)
            t0_ = w1.number_input("Start [s]", 0.0, float(max(dur_tot - 1.0, 0.0)), 0.0, 1.0, key="wav_t0")
            len_ = w2.number_input("Length [s]", 1.0, 60.0, float(min(20.0, max(dur_tot, 1.0))), 1.0, key="wav_len")
            if winfo["ch"] > 2:
                st.warning("More than two channels: only the first two are used.")
            pk_ = wav_segment(raw, winfo, int(t0_ * winfo["fs"]), int(min(len_, 10.0) * winfo["fs"]))
            pk_ = np.repeat(pk_[:, :1], 2, axis=1) if pk_.shape[1] == 1 else pk_[:, :2]
            mk_, mr_ = modulation_type(pk_)
            lat_like = bool(mk_ != "vertical" and mk_ != "silent" and mr_ < 0.0)
            st.caption(f"Detected modulation: {MOD_LABEL[mk_]}" + (f" (side/mid {mr_:+.0f} dB)" if mk_ != "silent" else "")
                       + (". Mono file: both walls get the same signal." if winfo["ch"] == 1 else "."))
    else:
        is_two = "400 Hz" in src_kind
        tl = st.number_input("400 Hz level [dBFS] (4 kHz is 12 dB lower)" if is_two else "Tone level [dBFS]", -60.0, 0.0,
                             -14.0 if is_two else -6.0, 1.0, key="wav_tl_" + ("2" if is_two else "1"))
        if is_two:
            st.caption("To compare with the Two-tone tab preset (400 Hz at 4 cm/s, 4 kHz at 1 cm/s per wall): keep -14 dBFS "
                       "with 0 dBFS = 20 cm/s and flat (not RIAA).")
        st.caption(f"Test signal modulation (from the sidebar Signal setting): **{mode_label}**.")
        t0_, len_ = 0.0, 8.0

    op = st.radio("Operation", ["Add SRA/VTA distortion", "Correct an SRA/VTA error already in the file"], key="wav_op")
    corr = op.startswith("Correct")
    if corr:
        st.info("Correction (SRA and VTA together): set the sidebar **Playback** SRA and VTA to the angles the file was "
                "played at, and **Cut** SRA/VTA to the angles you want to correct to (tick *rigid* if the stylus is fixed "
                "to the cantilever, so a VTA change also changes SRA). VTA error only matters for vertical or "
                "stereo content, a mono lateral file has none to correct. The distortion the error causes is estimated and "
                "subtracted, repeated a few times because the estimate depends on the corrected signal. "
                "Running the generator with the opposite error would not work: the distortion does not depend on the sign of the error.")
        c1_, c2_ = st.columns(2)
        strength = c1_.number_input("Correction strength [%]", 0.0, 150.0, 100.0, 5.0, key="wav_str",
                                    help="The model has a rigid stylus and overestimates real distortion (vinyl compliance), "
                                         "so a full correction can over-correct. Try 50 to 100 % and listen.")
        passes = c2_.selectbox("Passes", [1, 2, 3, 4, 5, 6, 7, 8], index=3, key="wav_pass",
                               help="SRA error: each pass leaves about a fifth of the previous error. VTA error "
                                    "converges more slowly (about 0.4 per pass), so use 5 or more passes when VTA matters. "
                                    "The result shows how much the last pass still changed.")
    else:
        strength, passes = 100.0, 1
    st.markdown("**Settings**")
    s1, s2 = st.columns(2)
    riaa_w = s1.checkbox("Input is RIAA-equalised (normal music file)", value=is_up, key="wav_riaa_" + ("u" if is_up else "t"),
                         help="On: the file level is converted to groove velocity with the RIAA recording curve, "
                              "so treble has a higher groove velocity than the same level at 1 kHz. "
                              "Off: the file level is flat groove velocity. Tick it only if the file went through a "
                              "phono stage with RIAA. A raw (flat) cartridge capture, as used by test-record "
                              "analysers, must have it OFF.")
    fs_cms = s2.number_input("0 dBFS at 1 kHz = [cm/s peak per wall]", 1.0, 60.0, 20.0, 1.0, key="wav_fs",
                             help="Sets the groove velocity for the file level. Mismatch distortion from SRA is "
                                  "level-independent, tracing and VTA distortion grow with level.")
    keep_mod = st.radio("Output channels", ["Same modulation as the input", "As played by a stereo cartridge"],
                        key="wav_keep", help="Same modulation: a mono (lateral) file stays mono (L = R) and a vertical "
                                             "(out of phase) file stays out of phase; stereo files are unchanged. "
                                             "Stereo cartridge: left and right carry their own distortion, so a mono "
                                             "file gets a small difference signal (even-order products have opposite sign).")
    tdl_on = st.checkbox("Include the channel timing offset of the tip yaw (HTA + zenith)", value=True, key="wav_tdl",
                         help="On: the model delays one channel against the other by L cos45 sin(yaw) / groove speed, "
                              "and the correction removes that offset. Off: only the wall skew and the HTA phase "
                              "modulation are used. Use Off when the L/R time offset of the file may be in the record "
                              "itself (cutter or lacquer) and should not be re-timed.")
    tdl = 1.0 if tdl_on else 0.0
    full_w = st.radio("Distortion to remove" if corr else "Distortion to add", ["SRA/VTA mismatch only", "Tracing + mismatch (full stylus model)"],
                      key="wav_full", help="Mismatch only: the difference between the current angles and matched "
                                           "angles with the same stylus. Full: also the tracing distortion of the ridge radius.")
    q1, q2, q3 = st.columns(3)
    quality = q1.selectbox("Accuracy", ["Fast", "Normal", "Fine"], index=1, key="wav_q")
    fmt = q2.selectbox("Output format", ["24-bit PCM", "16-bit PCM", "32-bit float"], key="wav_fmt")
    dgain = q3.selectbox("Correction-only file gain [dB]" if corr else "Distortion-only file gain [dB]", [0, 10, 20, 30, 40], key="wav_dg")

    # ------------------------------------------------------------------ channel timing and phase analysis
    with st.expander("Channel timing and phase analysis (HTA / zenith evaluation)"):
        can_an = is_up and raw is not None and winfo is not None
        if not can_an:
            st.info("Upload a WAV file with a two-tone band to analyse the channel timing and where the sidebands sit.")
        else:
            rev_a = 60.0 / rpm
            st.caption(
                "Measures the left/right timing and level at the two tones and splits the f2 \u00b1 f1 sidebands between the "
                "mono sum and the difference signal. Delay is the right channel against the left, relative to the ideal "
                "relation (in phase for a lateral file, opposite for a vertical file); **positive = right channel leads**. "
                "Tip yaw (HTA + zenith) gives a constant time offset L\u00b7cos45\u00b7sin(yaw) / groove speed; a record or "
                "cutter offset can look the same, so use this together with the sidebands below.")
            aa, ab, ac, ad = st.columns(4)
            dmax_a = float(max(dur_tot - 1.0, 0.0))
            an_t0 = aa.number_input("Start [s]", 0.0, dmax_a, float(min(t0_, dmax_a)), 0.5, key="an_t0")
            an_nrev = int(ab.selectbox("Revolutions", [1, 2, 3, 4], index=1, key="an_nrev"))
            an_f1 = ac.number_input("f1 [Hz]", 20.0, 5000.0, 400.0, 10.0, key="an_f1")
            an_f2 = ad.number_input("f2 [Hz]", 500.0, 20000.0, 4000.0, 10.0, key="an_f2")
            fs_a = winfo["fs"]
            sg_a = wav_segment(raw, winfo, int(an_t0 * fs_a), int(an_nrev * rev_a * fs_a))
            xa_ = np.repeat(sg_a[:, :1], 2, axis=1) if sg_a.shape[1] == 1 else sg_a[:, :2]
            if len(xa_) < 4096:
                st.warning("The excerpt is too short.")
            else:
                ca_ = channel_analysis(xa_, fs_a, an_f1, an_f2, L, vrec)
                good = [t_ for t_ in ca_["tones"] if t_ is not None]
                if len(good) == 0:
                    st.warning("No tones found near f1 and f2 in this excerpt.")
                else:
                    ref_txt = "opposite (vertical file)" if ca_["vertical"] else "in phase (lateral file)"
                    rows_a = [{"Tone": f"f{k_ + 1}", "Frequency [Hz]": f"{t_['f']:.1f}", "R vs L level [dB]": f"{t_['level_db']:+.2f}",
                               f"R vs L phase, re {ref_txt} [\u00b0]": f"{t_['phase']:+.2f}",
                               "Delay R re L [\u00b5s]": f"{t_['delay_us']:+.2f}",
                               "Yaw implied by the delay [\u00b0]": (f"{t_['yaw']:+.2f}" if np.isfinite(t_["yaw"]) else "-")}
                              for k_, t_ in enumerate(ca_["tones"]) if t_ is not None]
                    st.dataframe(rows_a, use_container_width=True, hide_index=True)
                    pred_us = 1e6 * L * C45 * np.sin(np.radians(hta + zen)) / vrec if vrec > 0 else 0.0
                    st.caption(f"The sidebar yaw (HTA {hta:+.2f}\u00b0 + zenith {zen:+.2f}\u00b0 = {hta + zen:+.2f}\u00b0) gives a model delay of "
                               f"{pred_us:+.2f} \u00b5s at {rad:g} mm.")
                    if len(good) == 2:
                        d1_, d2_ = good[0]["delay_us"], good[1]["delay_us"]
                        if abs(d1_ - d2_) > 0.3 * max(abs(d1_), abs(d2_), 1.0):
                            st.warning(f"The delay differs between the tones ({d1_:+.1f} \u00b5s and {d2_:+.1f} \u00b5s), so it is not a "
                                       "pure time delay. A tip yaw gives the same delay at every frequency. A frequency-dependent "
                                       "offset points to the cartridge, the electronics or the record rather than to yaw.")
                        else:
                            st.caption(f"The delay is about the same at both tones ({d1_:+.1f} and {d2_:+.1f} \u00b5s), as for a pure time offset.")
                    if ca_["split"]:
                        sp_rows = [{"Signal": nm_, "Lower f2-f1": both(20 * np.log10(max(v_["lo"], 1e-9))),
                                    "Upper f2+f1": both(20 * np.log10(max(v_["up"], 1e-9))),
                                    "Sum": both(20 * np.log10(max(v_["lo"] + v_["up"], 1e-9))),
                                    "2nd harmonic of f1": both(20 * np.log10(max(v_["hd2"], 1e-9)))}
                                   for nm_, v_ in ca_["split"].items()]
                        st.dataframe(sp_rows, use_container_width=True, hide_index=True)
                        st.caption(("For a lateral file: sidebands from the wall skew and tracing (SRA error, zenith, ridge) are "
                                    "common to both walls and land in the **difference** signal, while the HTA phase modulation "
                                    "moves both channels the same way and lands in the **mono sum**. " if not ca_["vertical"] else
                                    "For a vertical file the roles are mirrored. ") +
                                   "All values are relative to the carrier of the main (mono or difference) signal. "
                                   "Crosstalk and an L/R level mismatch also put sidebands in the other signal.")

    # ------------------------------------------------------------------ angle from the raw IMD (formula)
    with st.expander("Angle from the raw IMD (formula, instant): VTA error of a vertical band, HTA of a lateral band", expanded=is_up):
        can_fm = is_up and raw is not None and winfo is not None
        if not can_fm:
            st.info("Upload a WAV file with a two-tone IMD band (for example a test-record band) to use this.")
        else:
            rev_f = 60.0 / rpm
            st.caption(
                "The angle that, acting alone, would produce the f2 \u00b1 f1 sidebands measured in the file (phase modulation "
                "of f2 by f1). It needs no fit: sideband sum / f2 = (f2/f1) \u00d7 (tan difference) \u00d7 \u221a2 \u00d7 (f1 peak "
                f"wall velocity) / (groove speed). It uses the radius ({rad:g} mm), the level (0 dBFS = {fs_cms:g} cm/s, "
                f"RIAA {'on' if riaa_w else 'off'}) and the cut VTA ({cut_vta:g}\u00b0) from here and the sidebar, so set them to "
                "the real values first: the result scales with the level calibration. A vertical file gives the VTA error "
                "(playback minus cut); a lateral file gives the size of the HTA, and you choose its sign (default: that of the "
                "tonearm tracking error below).")
            ma_, mb_, mc_, md_ = st.columns(4)
            dmax_m = float(max(dur_tot - 1.0, 0.0))
            fm_t0 = ma_.number_input("Excerpt start [s]", 0.0, dmax_m, float(min(t0_, dmax_m)), 0.5, key="fm_t0")
            fm_nrev = int(mb_.selectbox("Revolutions", [1, 2, 3], index=1, key="fm_nrev"))
            fm_f1 = mc_.number_input("f1, low tone [Hz]", 20.0, 5000.0, 400.0, 10.0, key="fm_f1")
            fm_f2 = md_.number_input("f2, high tone [Hz]", 500.0, 20000.0, 4000.0, 10.0, key="fm_f2",
                                     help="Nominal values; the actual tone peaks within 3 % are located automatically.")
            pk_known = float(st.number_input(
                "Known f1 peak velocity per wall [cm/s] (0 = use the 0 dBFS level). For the STR-112 table (source velocity) enter the table value divided by 1.414", 0.0, 60.0, 0.0, 0.1, key="fm_pv",
                help="Test records list the groove velocity of each band (for example CBS STR-112: 5.63 cm/s for the 400 Hz "
                     "+6 dB band). If you enter it, the level calibration is not needed."))
            fs_m = winfo["fs"]
            sg_m = wav_segment(raw, winfo, int(fm_t0 * fs_m), int(fm_nrev * rev_f * fs_m))
            xm_ = np.repeat(sg_m[:, :1], 2, axis=1) if sg_m.shape[1] == 1 else sg_m[:, :2]
            if len(xm_) < 4096:
                st.warning("The excerpt is too short.")
            else:
                fe = imd_angle_estimate(xm_, fs_m, fm_f1, fm_f2, rad, rpm, fs_cms, riaa_w, float(cut_vta), pk_known if pk_known > 0 else None)
                if not np.isfinite(fe["imd"]):
                    st.error("The f2 tone was not found in this excerpt. Check the start time, f1 and f2.")
                else:
                    if fe["vertical"]:
                        base_ = float(cut_vta)
                        sg_arm = 1.0
                        what_ = "VTA"
                    else:
                        base_ = 0.0
                        arm_signed = -arm_e if arm_flip else arm_e
                        sg_choice = st.selectbox(
                            "Sign of the HTA (one lateral band gives only its size)",
                            ["Follow the arm tracking error", "Positive (right channel leads)", "Negative (left channel leads)"],
                            key="fm_sgn",
                            help="The HTA is the cartridge yaw offset plus the arm tracking error, so it can have either sign "
                                 "at any radius. Two lateral bands at different radii settle it: use the Side B tab for the "
                                 "whole record.")
                        sg_arm = (-1.0 if arm_signed < 0 else 1.0) if sg_choice.startswith("Follow") else \
                            (1.0 if sg_choice.startswith("Positive") else -1.0)
                        what_ = "HTA"
                    rows_m = []
                    for lab_, key_ in (("Both channels", ""), ("Left channel", "_L"), ("Right channel", "_R")):
                        dv_ = fe["dev" + key_] * sg_arm
                        rows_m.append({"": lab_,
                                       "IMD [%]": f"{fe['imd' + key_ if key_ else 'imd']:.2f}",
                                       "Deviation [\u00b0]": f"{dv_:+.2f}",
                                       f"{what_} [\u00b0]": f"{base_ + dv_:.2f}" if fe["vertical"] else f"{dv_:+.2f}"})
                    st.dataframe(rows_m, use_container_width=True, hide_index=True)
                    st.markdown(
                        f"Detected **{'vertical' if fe['vertical'] else 'lateral'}** modulation, tones at {fe['f1']:.1f} and "
                        f"{fe['f2']:.1f} Hz, f1 peak velocity per wall {fe['pv_cms']:.2f} cm/s. "
                        + (f"**VTA = {cut_vta:g} + {fe['dev'] :.2f} = {cut_vta + fe['dev']:.2f}\u00b0.**" if fe["vertical"] else
                           f"**HTA = {fe['dev'] * sg_arm:+.2f}\u00b0** (size from the IMD). The tracking error of the arm at "
                           f"{rad:g} mm is {arm_signed:+.2f}\u00b0, so the cartridge yaw offset would be "
                           f"{fe['dev'] * sg_arm - arm_signed:+.2f}\u00b0 for this sign and {-fe['dev'] * sg_arm - arm_signed:+.2f}\u00b0 "
                           f"for the other."))
                    st.caption("An upper bound: it assumes that all the IMD comes from this one angle, so SRA error, tracing "
                               "and vinyl compliance would make the true angle smaller. On the CBS STR-112 bands the "
                               "values came out consistent across levels and radii. The left and right channels can "
                               "differ by a few tenths of a degree; the channel mean is the value to quote.")
                    if fe["vertical"]:
                        st.button("Apply this VTA to the sidebar", key="fm_apply_v", on_click=lambda v_: st.session_state.__setitem__("vta_val", float(v_)),
                                  args=(cut_vta + fe["dev"],))
                    else:
                        st.button("Apply this HTA to the sidebar", key="fm_apply_h",
                                  on_click=lambda v_: st.session_state.__setitem__("hta_val", float(v_)),
                                  args=(fe["dev"] * sg_arm - arm_term + cut_hta,))

    # ------------------------------------------------------------------ fit SRA / VTA / HTA / zenith to the file
    with st.expander("Fit SRA, VTA, HTA and zenith to this file (minimise the IMD sidebands)"):
        can_fit = is_up and raw is not None and winfo is not None
        if not can_fit:
            st.info("Upload a WAV file with a two-tone IMD band (for example a test-record band) to use the fit.")
        else:
            rev_s = 60.0 / rpm
            st.caption(
                f"Searches the angle errors that leave the lowest f2 \u00b1 f1 sideband sum after the correction below, "
                f"using the radius ({rad:g} mm), contact length, ridge radius, level ({fs_cms:g} cm/s), RIAA setting and "
                f"cut angles set here and in the sidebar. These are never changed by the fit. Angles that are not ticked "
                f"keep their sidebar values (zenith {zen:+.2f}\u00b0, HTA {hta:+.2f}\u00b0). Positive HTA and zenith = right "
                f"channel leads the left. One revolution is {rev_s:.2f} s at {rpm:g} rpm; the fit measures over whole "
                f"revolutions so that eccentricity and warp average out. For the VTA error or the HTA alone, the "
                f"formula estimate in the box above is the more dependable number: the free fit trades SRA against VTA, "
                f"and on the CBS STR-112 record its SRA value grew with the band level, which a real SRA error would not.")
            fa, fb, fc, fd = st.columns(4)
            dmax_ = float(max(dur_tot - 1.0, 0.0))
            ft0 = fa.number_input("Excerpt start [s]", 0.0, dmax_, float(min(t0_, dmax_)), 0.5, key="fit_t0")
            nrev = int(fb.selectbox("Revolutions", [1, 2, 3], index=0, key="fit_nrev",
                                    help="Whole revolutions measured. More revolutions are slower and more robust."))
            ff1 = fc.number_input("f1, low tone [Hz]", 20.0, 5000.0, 400.0, 10.0, key="fit_f1")
            ff2 = fd.number_input("f2, high tone [Hz]", 500.0, 20000.0, 4000.0, 10.0, key="fit_f2",
                                  help="Nominal values; the actual tone peaks within 3 % are located automatically.")
            g1_, g2_, g3_, g4_ = st.columns(4)
            fit_sra = g1_.checkbox("Fit SRA error", value=True, key="fit_sra", disabled=rigid,
                                   help="Disabled when playback SRA is linked to VTA.")
            fit_vta = g2_.checkbox("Fit VTA error", value=not lat_like, key="fit_vta_" + ("lat" if lat_like else "vert"),
                                   help="A lateral (mono) file has almost no VTA sensitivity, so this is off by default there.")
            fit_hta = g3_.checkbox("Fit HTA", value=True, key="fit_hta")
            fit_zen = g4_.checkbox("Fit zenith", value=False, key="fit_zen",
                                   help="HTA and zenith both act through the tip yaw (wall skew and channel timing); only HTA "
                                        "adds the phase modulation. Fitting both separates them only through that small "
                                        "term, so fit one of them unless the phase modulation is clearly measurable.")
            h1_, h2_ = st.columns(2)
            frange = float(h1_.number_input("Search range around the sidebar values [\u00b1\u00b0]", 0.5, 10.0, 3.0, 0.5, key="fit_rng",
                                            help="The fit stays within this distance of the current sidebar errors (HTA and "
                                                 "zenith: at most 5\u00b0 from zero). With several free angles on one excerpt the "
                                                 "fit can otherwise drift to implausible angles that only suit that excerpt. "
                                                 "Set the sidebar to your best estimate first."))
            maxev = int(h2_.number_input("Max evaluations", 10, 150, 40, 10, key="fit_max",
                                         help="Each evaluation is a full correction of the excerpt (3 passes, Fast accuracy)."))
            fit_free = [fit_sra and not rigid, fit_vta, fit_hta, fit_zen]
            fit_start = (d_err, e_err, hta, zen)
            names_f = ["SRA error", "VTA error", "HTA", "Zenith"]
            if st.button("Run the fit", key="fit_go", disabled=not any(fit_free)):
                from scipy.optimize import minimize
                fs_f = winfo["fs"]
                n_f = int((nrev * rev_s + 0.4) * fs_f)
                sg_ = wav_segment(raw, winfo, int(ft0 * fs_f), n_f)
                xf = np.repeat(sg_[:, :1], 2, axis=1) if sg_.shape[1] == 1 else sg_[:, :2]
                m0_ = int(0.2 * fs_f)
                win_f = slice(m0_, min(m0_ + int(nrev * rev_s * fs_f), len(xf)))
                mt_f, _ = modulation_type(xf)

                def proj_f(o_):
                    if keep_mod.startswith("Same") and mt_f == "mono":
                        m_ = 0.5 * (o_[:, 0] + o_[:, 1])
                        return np.stack([m_, m_], axis=1)
                    if keep_mod.startswith("Same") and mt_f == "vertical":
                        d_ = 0.5 * (o_[:, 0] - o_[:, 1])
                        return np.stack([d_, -d_], axis=1)
                    return o_

                def imd_f(z_):
                    v_ = []
                    for ch_ in (0, 1):
                        a2_, lo_, up_ = imd_first_order(z_[win_f, ch_], fs_f, ff1, ff2)
                        if a2_ > 1e-9:
                            v_.append(100.0 * (lo_ + up_) / a2_)
                    return float(np.mean(v_)) if v_ else float("nan")

                cache, cnt = {}, [0]
                prog_f = st.progress(0.0, text="Fitting ...")

                def corrected(vals_):
                    d_e, e_e, h_e, z_e = vals_
                    de_ = exact_angle(d_e, float(cut_sra) - 90.0)
                    ee_ = exact_angle(e_e, float(cut_vta))
                    z_ = xf
                    for _ in range(3):
                        o_, _g = generate_distortion(z_, fs_f, de_, ee_, L, r_t, vrec, fs_cms, riaa_w, "Fast",
                                                     full_w.startswith("Tracing"), None, h_e, z_e, tdl)
                        z_ = xf - proj_f(o_)
                    return z_

                def fobj(vals_):
                    key_ = tuple(round(float(v_), 3) for v_ in vals_)
                    if key_ not in cache:
                        cnt[0] += 1
                        cache[key_] = imd_f(corrected(key_))
                        best_ = min(cache.values())
                        prog_f.progress(min(cnt[0] / (maxev + 9), 1.0),
                                        text=f"Evaluation {cnt[0]}, best sideband sum so far {best_:.2f} %")
                    return cache[key_]

                def full_vec(p_):
                    it_ = iter(p_)
                    return [next(it_) if fr_ else fs0_ for fr_, fs0_ in zip(fit_free, fit_start)]

                in_imd = imd_f(xf)
                if not np.isfinite(in_imd):
                    prog_f.empty()
                    st.error("The f2 tone was not found in this excerpt. Check the start time and f1, f2.")
                else:
                    st_all = [min(1.0, 0.5 * frange), min(0.7, 0.5 * frange), min(0.7, 0.5 * frange), min(0.7, 0.5 * frange)]
                    lo_b = [fit_start[0] - frange, fit_start[1] - frange, max(fit_start[2] - frange, -5.0), max(fit_start[3] - frange, -5.0)]
                    hi_b = [fit_start[0] + frange, fit_start[1] + frange, min(fit_start[2] + frange, 5.0), min(fit_start[3] + frange, 5.0)]
                    p0_ = [v_ for v_, fr_ in zip(fit_start, fit_free) if fr_]
                    st_ = [s_ for s_, fr_ in zip(st_all, fit_free) if fr_]
                    simplex = np.array([p0_] + [[p0_[j] + (st_[j] if j == i else 0.0) for j in range(len(p0_))]
                                                for i in range(len(p0_))])
                    res_f = minimize(lambda p_: fobj(full_vec(p_)), p0_, method="Nelder-Mead",
                                     bounds=[(lo, hi) for lo, hi, fr_ in zip(lo_b, hi_b, fit_free) if fr_],
                                     options=dict(maxfev=maxev, xatol=0.05, fatol=0.02, initial_simplex=simplex))
                    best_v = full_vec(res_f.x)
                    best_i = fobj(best_v)
                    sens = {}
                    for k_, (nm_, fr_) in enumerate(zip(names_f, fit_free)):
                        if fr_:
                            lo_v, hi_v = list(best_v), list(best_v)
                            lo_v[k_] -= 0.5
                            hi_v[k_] += 0.5
                            sens[nm_] = (fobj(lo_v), fobj(hi_v))
                    st_imd = fobj(list(fit_start))
                    prog_f.empty()
                    st.session_state["fit_res"] = dict(
                        best=best_v, start=list(fit_start), free=fit_free, best_imd=best_i, in_imd=in_imd,
                        start_imd=st_imd, lo=lo_b, hi=hi_b, sens=sens, n=cnt[0],
                        cut_sra=float(cut_sra), cut_vta=float(cut_vta), nrev=nrev, t0=ft0)
            fr_ = st.session_state.get("fit_res")
            if fr_ is not None and len(fr_["best"]) == 4:
                bv, fl_ = fr_["best"], fr_["free"]
                rows_f = []
                for k_, nm_ in enumerate(["SRA error [\u00b0]", "VTA error [\u00b0]", "HTA [\u00b0]", "Zenith [\u00b0]"]):
                    pb_ = ("" if k_ >= 2 else f"{(fr_['cut_sra'] if k_ == 0 else fr_['cut_vta']) + bv[k_]:.2f}")
                    sv_ = fr_["sens"].get(names_f[k_])
                    rows_f.append({"Parameter": nm_, "Fitted": f"{bv[k_]:+.2f}" if fl_[k_] else f"{bv[k_]:+.2f} (fixed)",
                                   "Playback angle [\u00b0]": pb_,
                                   "IMD at -0.5\u00b0": f"{sv_[0]:.2f} %" if sv_ else "-",
                                   "IMD at +0.5\u00b0": f"{sv_[1]:.2f} %" if sv_ else "-"})
                st.dataframe(rows_f, use_container_width=True, hide_index=True)
                edge_ = [nm_ for k_, nm_ in enumerate(names_f)
                         if fl_[k_] and (abs(bv[k_] - fr_["lo"][k_]) < 0.1 or abs(bv[k_] - fr_["hi"][k_]) < 0.1)]
                if edge_:
                    st.warning("At the edge of the search range: " + ", ".join(edge_) + ". The true minimum for this excerpt "
                               "may lie further out, but a value far from what you know (for example the measured VTA "
                               "error) is more likely to suit only this excerpt. Widen the range or hold that angle fixed "
                               "at the value you trust, then run again; a fit over 2 or 3 revolutions is more reliable.")
                st.markdown(f"Sideband sum (mean of L and R): input **{fr_['in_imd']:.2f} %**, at the starting values "
                            f"**{fr_['start_imd']:.2f} %**, corrected at the fitted "
                            f"angles **{fr_['best_imd']:.2f} %** ({fr_['n']} evaluations, {fr_['nrev']} revolution(s) from "
                            f"{fr_['t0']:g} s). The last two columns show how fast the sum rises when one angle is moved "
                            f"by 0.5\u00b0: a small rise means the angle is poorly determined (a flat valley).")
                if arm_e is not None and fl_[2]:
                    st.markdown(f"Fitted HTA {bv[2]:+.2f}\u00b0. Theoretical arm tracking error at {rad:g} mm with the "
                                f"alignment in the sidebar: {arm_e:+.2f}\u00b0 (the sign depends on the layout, see the "
                                f"tonearm box). Remainder after the arm error: {bv[2] - arm_e:+.2f}\u00b0 or "
                                f"{bv[2] + arm_e:+.2f}\u00b0 with the sign flipped.")
                st.caption("These are effective angles: they also absorb anything the model leaves out (vinyl compliance, "
                           "cutter effects, cartridge response), SRA and yaw trade against each other, and a wrong "
                           "radius or level gives a different but equally good-looking fit.")

                def _apply_fit(bv_, fl_, cs_, cv_):
                    if fl_[0]:
                        st.session_state["sra_val"] = float(cs_ + bv_[0])
                    if fl_[1]:
                        st.session_state["vta_val"] = float(cv_ + bv_[1])
                    if fl_[2]:
                        st.session_state["hta_val"] = float(bv_[2] - arm_term + cut_hta)
                    if fl_[3]:
                        st.session_state["zen_val"] = float(bv_[3])

                st.button("Apply the fitted values to the sidebar", key="fit_apply", on_click=_apply_fit,
                          args=(bv, fl_, fr_["cut_sra"], fr_["cut_vta"]))

    ready = (not is_up) or (raw is not None and winfo is not None)
    sig_w = (src_kind, (up.name, up.size, t0_, len_) if (is_up and up is not None) else (tl if not is_up else None),
             d_eff, e_eff, hta, zen, tdl, L, r_t, vrec, riaa_w, fs_cms, full_w, quality, fmt, dgain, keep_mod, op, strength, passes)
    go = st.button("Generate corrected WAV" if corr else "Generate distorted WAV", type="primary", disabled=not ready, key="wav_go")
    if go and ready:
        if is_up:
            fs0 = winfo["fs"]
            seg = wav_segment(raw, winfo, int(t0_ * fs0), int(len_ * fs0))
            x0 = np.repeat(seg[:, :1], 2, axis=1) if seg.shape[1] == 1 else seg[:, :2]
            stem = "".join(ch_ if (ch_.isalnum() or ch_ in " ._-") else "_" for ch_ in Path(up.name).stem)
        else:
            fs0 = 44100
            tt = np.arange(int(8 * fs0)) / fs0
            chan = mode                                                    # follows the sidebar Signal setting
            if "400 Hz" in src_kind:
                a1 = 10 ** (tl / 20)
                s_ = a1 * np.sin(2 * np.pi * 400 * tt) + a1 * 10 ** (-12 / 20) * np.sin(2 * np.pi * 4000 * tt)
                stem = "test_400_4000_" + chan
            else:
                s_ = 10 ** (tl / 20) * np.sin(2 * np.pi * 1000 * tt)
                stem = "test_1k"
            x0 = (np.stack([s_, -s_], axis=1) if chan == "vertical" else
                  np.stack([0 * s_, s_], axis=1) if chan == "right" else np.stack([s_, s_], axis=1))
        if x0.shape[0] < 8192:
            st.error("The selected part is too short (need at least about 0.2 s).")
        else:
            bar = st.progress(0.0, text="Simulating the stylus ...")
            mtype, mratio = modulation_type(x0)

            def project(o_):
                if keep_mod.startswith("Same") and mtype == "mono":
                    m_ = 0.5 * (o_[:, 0] + o_[:, 1])
                    return np.stack([m_, m_], axis=1)
                if keep_mod.startswith("Same") and mtype == "vertical":
                    d_ = 0.5 * (o_[:, 0] - o_[:, 1])
                    return np.stack([d_, -d_], axis=1)
                return o_

            def one_pass(z_, k_):
                lo_, hi_ = k_ / passes, (k_ + 1) / passes
                o_, gi_ = generate_distortion(z_, fs0, d_eff, e_eff, L, r_t, vrec, fs_cms, riaa_w, quality,
                                              full_w.startswith("Tracing"),
                                              progress=lambda p_: bar.progress(min(lo_ + (hi_ - lo_) * float(p_), 1.0),
                                                                               text=f"Simulating the stylus, pass {k_ + 1} of {passes} ..."),
                                              hta=hta, zen=zen, tdl=tdl)
                return project(o_), gi_

            if corr:
                z_, conv = x0, []
                for k_ in range(passes):
                    dist_, ginfo = one_pass(z_, k_)
                    z_new = x0 - (strength / 100.0) * dist_
                    corr_rms = float(np.sqrt(np.mean((z_new - x0) ** 2)))
                    conv.append(float(np.sqrt(np.mean((z_new - z_) ** 2))) / max(corr_rms, 1e-12))
                    z_ = z_new
                out = z_ - x0
            else:
                out, ginfo = one_pass(x0, 0)
                conv = []
            bar.empty()
            y = x0 + out
            peak = float(np.max(np.abs(y)))
            gscale = 0.988 / peak if peak > 0.999 else 1.0
            sgn = lambda v_: ("p" if v_ >= 0 else "m") + f"{abs(v_):.1f}"
            tags_w = dict(WAV_TAGS, ICMT=WAV_TAGS["ICMT"].replace("Simulated SRA/VTA distortion", "Simulated SRA/VTA error correction")) if corr else WAV_TAGS
            st.session_state["wav"] = dict(
                sig=sig_w, fs=fs0, x=x0, out=out, peak=peak, mtype=mtype, kept=keep_mod.startswith("Same"), gscale=gscale, K=ginfo["K"], dx=ginfo["dx"],
                corr=corr, strength=strength, passes=passes, conv=conv,
                tag=f"{stem}_{'corrected_' if corr else ''}SRA{sgn(d_err)}_VTA{sgn(e_err)}{('_HTA' + sgn(hta) + '_ZEN' + sgn(zen)) if (hta != 0.0 or zen != 0.0) else ''}",
                note=(f"SRA {sra:.1f}\u00b0 ({d_err:+.1f}\u00b0)  VTA {vta:.1f}\u00b0 ({e_err:+.1f}\u00b0){yaw_txt}\n"
                      f"L={L:g} \u00b5m  r={r_t:g} \u00b5m  R={rad:g} mm  {'full' if full_w.startswith('Tracing') else 'mismatch only'}"),
                wav_y=wav_bytes(y * gscale, fs0, fmt, tags=tags_w),
                wav_d=wav_bytes(np.clip(out * 10 ** (dgain / 20), -1.0, 1.0), fs0, fmt, tags=tags_w),
                aud_x=wav_bytes(x0 * gscale, fs0, "16-bit PCM"), aud_y=wav_bytes(y * gscale, fs0, "16-bit PCM"))

    wr = st.session_state.get("wav")
    if wr is not None:
        if wr["sig"] != sig_w:
            st.warning("Settings changed since this result was generated. Press Generate again to update.")
        fs0, x0, out = wr["fs"], wr["x"], wr["out"]
        st.markdown("**Result**")
        a1_, a2_ = st.columns(2)
        a1_.caption("Original")
        a1_.audio(wr["aud_x"], format="audio/wav")
        a2_.caption("Corrected" if wr["corr"] else "With SRA/VTA distortion")
        a2_.audio(wr["aud_y"], format="audio/wav")
        rms = lambda a_: float(np.sqrt(np.mean(np.asarray(a_) ** 2)))
        rows = []
        for nm, xa, da in (("Left", x0[:, 0], out[:, 0]), ("Right", x0[:, 1], out[:, 1]),
                           ("Mono sum L+R", x0.sum(1), out.sum(1)), ("Difference L-R", x0[:, 0] - x0[:, 1], out[:, 0] - out[:, 1])):
            rp, rd = rms(xa), rms(da)
            if rp < 1e-9:
                rows.append({"Channel": nm, "Program RMS [dBFS]": None, "Correction RMS [dBFS]" if wr["corr"] else "Added distortion RMS [dBFS]": None,
                             "Correction re program" if wr["corr"] else "Distortion re program": "no signal"})
            else:
                rows.append({"Channel": nm, "Program RMS [dBFS]": round(20 * np.log10(rp), 1),
                             ("Correction RMS [dBFS]" if wr["corr"] else "Added distortion RMS [dBFS]"): round(20 * np.log10(max(rd, 1e-9)), 1),
                             ("Correction re program" if wr["corr"] else "Distortion re program"): both(20 * np.log10(max(rd, 1e-9) / rp))})
        st.dataframe(rows, use_container_width=True, hide_index=True)
        msg = ((f"Correction strength {wr['strength']:g} %, {wr['passes']} passes. ") if wr["corr"] else "") + (f"Input modulation: {MOD_LABEL[wr['mtype']]}"
               + ("; output keeps this modulation. " if wr["kept"] and wr["mtype"] in ("mono", "vertical") else ". ")
               + f"Result peak {20 * np.log10(max(wr['peak'], 1e-9)):.1f} dBFS")
        if wr["gscale"] != 1.0:
            msg += f"; both result files are scaled by {20 * np.log10(wr['gscale']):.1f} dB to avoid clipping"
        if wr["corr"] and wr["conv"]:
            cv_ = wr["conv"]
            st.caption("Convergence: each pass changed the result by "
                       + ", ".join(f"{c_ * 100:.1f} %" for c_ in cv_)
                       + " of the correction; the last pass " + ("is small, so the correction has converged."
                                                                  if cv_[-1] < 0.02 else "was still large, so add passes."))
        st.caption(msg + f".  Stylus model sampled every {wr['dx']:.2f} \u00b5m (x{wr['K']} oversampling).  "
                   "Output is groove velocity (what a magnetic cartridge delivers), so HD2 reads 6 dB and HD3 9.5 dB "
                   "higher than the displacement figures in the Single tone tab.")

        lab_out = "corrected" if wr["corr"] else "with distortion"
        st.markdown("**Input versus " + lab_out + " file: THD, IMD and sidebands**")
        i1_, i2_ = st.columns(2)
        imd_f1 = i1_.number_input("f1, low tone [Hz]", 20.0, 5000.0, 400.0, 10.0, key="wav_if1")
        imd_f2 = i2_.number_input("f2, high tone [Hz]", 500.0, 20000.0, 4000.0, 100.0, key="wav_if2")
        y_res = x0 + out
        side_dom = np.sqrt(np.mean((x0[:, 0] - x0[:, 1]) ** 2)) > np.sqrt(np.mean((x0[:, 0] + x0[:, 1]) ** 2))
        third = (("Difference L-R", 0.5 * (x0[:, 0] - x0[:, 1]), 0.5 * (y_res[:, 0] - y_res[:, 1]))
                 if (wr["mtype"] == "vertical" or side_dom) else
                 ("Mono sum L+R", 0.5 * (x0[:, 0] + x0[:, 1]), 0.5 * (y_res[:, 0] + y_res[:, 1])))

        def meas(sg_):
            a2_, lo_, up_ = imd_first_order(sg_, fs0, imd_f1, imd_f2)
            if a2_ < 1e-6:
                return None
            fq_, db_ = spectrum_dbfs(sg_, fs0)
            fl_ = (fq_ >= 8000) & (fq_ < min(16000, 0.45 * fs0))
            return dict(thd1=thd_lines(sg_, fs0, imd_f1, 5) or 0.0, thd2=thd_lines(sg_, fs0, imd_f2, 3) or 0.0,
                        lo=lo_ / a2_, up=up_ / a2_, imd=(lo_ + up_) / a2_,
                        floor=float(np.median(db_[fl_])) if fl_.any() else float("nan"))

        def pc(v_):
            return "below -140 dB" if v_ < 1e-7 else both(20 * np.log10(v_))

        srows, imd_sum = [], {}
        for nm, xa, ya in (("Left", x0[:, 0], y_res[:, 0]), ("Right", x0[:, 1], y_res[:, 1]), third):
            mi, mo_ = meas(xa), meas(ya)
            if mi is None or mo_ is None:
                srows.append({"Signal": nm, "File": "no f2 tone found"})
                continue
            imd_sum[(nm, "input")], imd_sum[(nm, "result")] = mi["imd"], mo_["imd"]
            for lab, mm in (("input", mi), (lab_out, mo_)):
                srows.append({"Signal": nm, "File": lab, "THD of f1 (2nd-5th)": pc(mm["thd1"]), "THD of f2 (2nd-3rd)": pc(mm["thd2"]),
                              "Lower f2-f1": pc(mm["lo"]), "Upper f2+f1": pc(mm["up"]), "IMD, sum of both": pc(mm["imd"]),
                              "Floor 8-16 kHz": (f"{mm['floor']:.1f} dBFS" if mm["floor"] > -200 else "none")})
            ch_ = lambda k_: (f"{100 * (mo_[k_] / mi[k_] - 1):+.0f} %" if mi[k_] > 1e-7 else "-")
            srows.append({"Signal": nm, "File": "change", "THD of f1 (2nd-5th)": ch_("thd1"), "THD of f2 (2nd-3rd)": ch_("thd2"),
                          "Lower f2-f1": ch_("lo"), "Upper f2+f1": ch_("up"), "IMD, sum of both": ch_("imd"),
                          "Floor 8-16 kHz": (f"{mo_['floor'] - mi['floor']:+.1f} dB" if mi["floor"] > -200 else "-")})
        st.dataframe(srows, use_container_width=True, hide_index=True)
        worse = [nm_ for nm_ in ("Left", "Right") if (nm_, "input") in imd_sum and imd_sum[(nm_, "input")] > 1e-3
                 and imd_sum[(nm_, "result")] > 1.1 * imd_sum[(nm_, "input")]]
        if wr["corr"] and worse:
            st.warning("The corrected file has larger f2\u00b1f1 sidebands than the input (" + ", ".join(worse) + "). "
                       "The model's distortion is not matching the file. Check the Cut and Playback angles in the sidebar "
                       "(error = playback minus cut), that the RIAA box matches the file (a raw cartridge capture must be "
                       "unticked), the groove radius R and the level setting (0 dBFS = x cm/s).")
        st.caption("All values are relative to the carrier of the same tone in the same signal, in the file's own (velocity) "
                   "domain; THD = root-sum-square of the harmonics, IMD = sum of the f2-f1 and f2+f1 sidebands (SMPTE-type). "
                   "The lines are located automatically, so a small speed error does not matter. *Change* is corrected "
                   "against input. The floor is the median level between 8 and 16 kHz. A correction only removes the part of "
                   "the file's distortion that the model predicts (angle errors, and tracing in *full* mode): cutting-lathe, "
                   "vinyl, cartridge and electronics distortion stay. For music these numbers are not a measurement.")

        p1, p2, p3, p4 = st.columns(4)
        ch_sel = p1.selectbox("Spectrum of", ["Right", "Left", "Mono sum L+R"], key="wav_ch")
        ax_kind = p2.selectbox("Frequency axis", ["Log", "Linear"], key="wav_ax")
        f_lo = p3.number_input("From [Hz]", 0.0, 50000.0, 20.0 if ax_kind == "Log" else 0.0, 50.0, key="wav_flo_" + ax_kind)
        f_hi = p4.number_input("To [Hz]", 100.0, 100000.0, float(min(fs0 / 2, 22000.0)), 500.0, key="wav_fhi")
        pick = {"Right": lambda a_: a_[:, 1], "Left": lambda a_: a_[:, 0], "Mono sum L+R": lambda a_: 0.5 * (a_[:, 0] + a_[:, 1])}[ch_sel]
        fr_, s_in = spectrum_dbfs(pick(x0), fs0)
        _, s_d = spectrum_dbfs(pick(out), fs0)
        _, s_y = spectrum_dbfs(pick(x0 + out), fs0)
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        ax.plot(fr_, s_in, color=C_MATCH, lw=1.6, label="Program (input)")
        ax.plot(fr_, s_y, color=C_VTA, lw=0.9, label="Corrected file (output)" if wr["corr"] else "File with distortion (output)")
        ax.plot(fr_, s_d, color=C_NOW, lw=1.2, label="Removed distortion (correction)" if wr["corr"] else "Added distortion")
        if ax_kind == "Log":
            log_freq_axis(ax, max(f_lo, 20.0), f_hi)
        else:
            ax.set_xlim(f_lo, f_hi)
        ax.set_ylim(-140, 6)
        ax.set_xlabel("Frequency [Hz]")
        ax.set_ylabel("Level [dBFS]")
        ax.set_title(f"Spectrum, {ch_sel}")
        ax.legend(loc="upper right")
        add_pct_axis(ax, "Ratio to full scale [%]")
        finish(fig, ax, wr["note"])
        show(fig)
        d1, d2 = st.columns(2)
        d1.download_button("Download corrected WAV" if wr["corr"] else "Download distorted WAV", wr["wav_y"], file_name=wr["tag"] + ".wav", mime="audio/wav", key="wav_dl1")
        d2.download_button("Download correction-only WAV" if wr["corr"] else "Download distortion-only WAV", wr["wav_d"],
                           file_name=wr["tag"] + ("_correction_only.wav" if wr["corr"] else "_distortion_only.wav"),
                           mime="audio/wav", key="wav_dl2")
    st.caption("Model result, not a measurement: rigid stylus, no vinyl compliance, no crosstalk or cutter effects, so "
               "mismatch distortion is an upper bound. Even-order products are opposite in the two channels and cancel "
               "in a mono (L+R) sum. Subsonic content below about 10 Hz is ignored.")

# ----------------------------------------------------------------------------- tab 4
with tabsb:
    st.subheader("CBS STR-112 side B: VTA and HTA from the raw IMD (formula only)")
    st.caption(
        "Upload a recording of the whole of side B (stereo WAV, not RIAA-equalised). The two-tone bands are found and identified by "
        "their tones and type (a band missing from the recording, such as a +18 dB band that mistracked, is fine), the IMD of each is measured and turned into an angle with the formula of the *Angle from the raw "
        "IMD* box, using the test record's table velocity and groove radius of each band, so no level calibration is "
        "needed. It takes a few seconds. This is the quick result; the slow engine fit is in the desktop scripts. "
        "Each value is an upper bound (it assumes that all the IMD comes from that one angle). "
        "The upload limit of this page is set by the server (100 MB is about 9 minutes of 16-bit/48 kHz stereo).")
    up_sb = st.file_uploader("Side B recording (WAV)", type=["wav", "wave"], key="sb_up")
    if up_sb is None:
        st.info("Choose the recording of side B to analyse.")
    else:
        raw_sb = up_sb.getvalue()
        key_sb = (up_sb.name, len(raw_sb))
        info_sb = None
        try:
            info_sb = wav_parse(raw_sb)
        except ValueError as err_:
            st.error(str(err_))
        if info_sb is not None and info_sb["ch"] < 2:
            st.error("The recording must be stereo.")
            info_sb = None
        if info_sb is not None:
            st.caption(f"{up_sb.name}: {info_sb['fs']} Hz, {info_sb['ch']} channels, {info_sb['bits']}-bit, "
                       f"{info_sb['nframes'] / info_sb['fs'] / 60.0:.1f} min")
            if st.session_state.get("sb_key") != key_sb:
                st.session_state.pop("sb_rows", None)
            if st.button("Analyse side B", key="sb_go", type="primary"):
                bar_ = st.progress(0.0, text="Finding the bands and measuring the IMD ...")
                try:
                    (st.session_state["sb_rows"], st.session_state["sb_notes"]) = sideb_measure(
                        raw_sb, info_sb, lambda f_: bar_.progress(float(f_)))
                    st.session_state["sb_key"] = key_sb
                except ValueError as err_:
                    st.session_state.pop("sb_rows", None)
                    st.error(str(err_))
                bar_.empty()
            rows_sb = st.session_state.get("sb_rows")
            if rows_sb:
                st.caption("Bands used: " + ", ".join(f"row {r_['no']} ({r_['tones'].split('+')[0]} Hz {r_['mod']} +{r_['db']} dB)" for r_ in rows_sb)
                           + ". " + " ".join(st.session_state.get("sb_notes", [])))
                c1_, c2_, c3_, c4_ = st.columns(4)
                sb_cut = float(c1_.number_input("Cut VTA of the record [\u00b0]", 5.0, 30.0, 16.5, 0.1, key="sb_cut_vta"))
                sb_hta0 = float(c2_.number_input("Reference HTA [\u00b0] (Cut HTA in the sidebar)", -15.0, 15.0, cut_hta, 0.05,
                                                 format="%.2f", disabled=True))
                sb_maxl = int(c3_.selectbox("Highest lateral level [dB]", [6, 9, 12, 15, 18], index=3, key="sb_maxl"))
                sb_maxv = int(c4_.selectbox("Highest vertical level [dB]", [6, 9, 12], index=2, key="sb_maxv"))
                turn = float(st.number_input("Turn the cartridge by [\u00b0] (what-if: shifts all HTA points and curves by this much)",
                                             -12.0, 12.0, 0.0, 0.05, format="%.2f", key="sb_turn",
                                             help="0 = as measured. A cartridge yaw offset adds the same angle at every radius, so "
                                                  "this moves every lateral point, the fitted curve and the table values up or "
                                                  "down together and shows where the HTA would be after turning the cartridge. "
                                                  "The grey arm-only curve stays."))
                sgn_ = -1.0 if arm_flip else 1.0
                res_sb = []
                for r_ in rows_sb:
                    ang_ = sideb_formula(r_, sb_cut)
                    te_ = arm_tracking_error(r_["rad_mm"], arm_l, arm_d, arm_o)
                    res_sb.append(dict(r_, dev=ang_[0], dev_L=ang_[1], dev_R=ang_[2],
                                       terr=sgn_ * (te_ if te_ is not None else 0.0),
                                       use=r_["db"] <= (sb_maxl if r_["mod"] == "lateral" else sb_maxv)))
                lat_ = [r_ for r_ in res_sb if r_["mod"] == "lateral" and r_["use"]]
                ver_ = [r_ for r_ in res_sb if r_["mod"] == "vertical" and r_["use"]]
                yaw, yaw_rms, yaw_alt, yaw_note = 0.0, None, None, ""
                lo_ = [r_ for r_ in lat_ if r_["tones"].startswith("400")]
                li_ = [r_ for r_ in lat_ if not r_["tones"].startswith("400")]
                gs_ = {}
                if lo_ and li_:
                    so_, si_, alt_c = hta_group_signs([r_["dev"] for r_ in lo_], [r_["dev"] for r_ in li_],
                                                      [r_["terr"] for r_ in lo_], [r_["terr"] for r_ in li_])
                    gs_ = {id(r_): so_ for r_ in lo_}
                    gs_.update({id(r_): si_ for r_ in li_})
                    sig_ = np.array([gs_[id(r_)] * r_["dev"] for r_ in lat_])
                    yaw = float(np.mean(sig_ - np.array([r_["terr"] for r_ in lat_])))
                    yaw_rms = float(np.sqrt(np.mean((sig_ - yaw - np.array([r_["terr"] for r_ in lat_])) ** 2)))
                    if alt_c:
                        yaw_alt = "other"
                else:
                    yaw_note = ("Both the 400 Hz (outer) and the 200 Hz (inner) lateral bands are needed to set the signs; "
                                "all lateral values are shown positive.")
                for r_ in res_sb:
                    if r_["mod"] == "lateral":
                        sg_ = gs_.get(id(r_), 1.0)
                        r_["model"] = yaw + r_["terr"]
                    else:
                        r_["model"], sg_ = None, 1.0
                    r_["s_all"], r_["s_L"], r_["s_R"] = sg_ * r_["dev"], sg_ * r_["dev_L"], sg_ * r_["dev_R"]
                    ref_ = sb_hta0 if r_["mod"] == "lateral" else sb_cut
                    sh_ = turn if r_["mod"] == "lateral" else 0.0
                    r_["s_all"], r_["s_L"], r_["s_R"] = r_["s_all"] + sh_, r_["s_L"] + sh_, r_["s_R"] + sh_
                    r_["abs_all"], r_["abs_L"], r_["abs_R"] = ref_ + r_["s_all"], ref_ + r_["s_L"], ref_ + r_["s_R"]
                if ver_:
                    mv_ = float(np.mean([r_["s_all"] for r_ in ver_]))
                    sv_ = float(np.std([r_["s_all"] for r_ in ver_]))
                    st.success(f"**VTA = {sb_cut:g} + {mv_:.2f} = {sb_cut + mv_:.2f}\u00b0**  "
                               f"({len(ver_)} vertical bands, spread {sv_:.2f}\u00b0)")
                if lat_:
                    outer_ = max(lat_, key=lambda r_: r_["rad_mm"])
                    inner_ = min(lat_, key=lambda r_: r_["rad_mm"])
                    st.success(f"**HTA, outer larger than inner:** {outer_['abs_all']:+.2f}\u00b0 at {outer_['rad_mm']:.0f} mm, "
                               f"{inner_['abs_all']:+.2f}\u00b0 at {inner_['rad_mm']:.0f} mm  "
                               f"(dashed curve: yaw offset {yaw + turn:+.2f}\u00b0 + arm tracking error"
                               + (f", misfit {yaw_rms:.2f}\u00b0 rms" if yaw_rms is not None else "") + ")")
                if yaw_alt is not None:
                    st.warning("The sizes also allow another sign combination (both groups with the same sign, outer still larger "
                               "than inner). The one closest to the arm geometry's outer-minus-inner difference is shown.")
                if yaw_note:
                    st.info(yaw_note)
                tab_sb = []
                for r_ in sorted(res_sb, key=lambda r_: (r_["mod"], r_["no"])):
                    tab_sb.append({"Row": r_["no"], "Tones": r_["tones"], "Type": r_["mod"], "Level [dB]": r_["db"],
                                   "Radius [mm]": round(r_["rad_mm"]), "IMD L/R [%]": f"{r_['imd_L']:.2f} / {r_['imd_R']:.2f}",
                                   "Angle": "HTA" if r_["mod"] == "lateral" else "VTA",
                                   "Deviation [\u00b0]": round(r_["s_all"], 2), "Absolute [\u00b0]": round(r_["abs_all"], 2),
                                   "Left [\u00b0]": round(r_["abs_L"], 2), "Right [\u00b0]": round(r_["abs_R"], 2),
                                   "Model HTA [\u00b0]": "" if r_["model"] is None else f"{sb_hta0 + turn + r_['model']:+.2f}",
                                   "Used": "yes" if r_["use"] else "no (above the level limit)"})
                st.dataframe(tab_sb, use_container_width=True, hide_index=True)
                fig_sb, ax_sb = plt.subplots(1, 2, figsize=(11.5, 4.6))
                rr_ = np.linspace(60, 146, 200)
                arm_c = np.array([arm_tracking_error(x_, arm_l, arm_d, arm_o) or np.nan for x_ in rr_]) * sgn_
                Gc = "tab:green"
                for k_, (rws_, o_, ttl_, yl_) in enumerate((
                        ([r_ for r_ in res_sb if r_["mod"] == "lateral" and r_["use"]], sb_hta0, "HTA from lateral bands",
                         "HTA [\u00b0]  (+ = right channel leads)"),
                        ([r_ for r_ in res_sb if r_["mod"] == "vertical" and r_["use"]], sb_cut, "VTA from vertical bands",
                         "VTA [\u00b0]  (reference + deviation)"))):
                    a_ = ax_sb[k_]
                    if k_ == 0:
                        a_.plot(rr_, o_ + arm_c, color="0.6", lw=1.5, label="tonearm tracking error")
                        if abs(yaw + turn) > 0.005:
                            a_.plot(rr_, o_ + yaw + turn + arm_c, color=Gc, lw=1.2, ls="--",
                                    label=f"yaw offset {yaw + turn:+.2f} + tracking error")
                    a_.axhline(o_, color="0.8", lw=0.8)
                    for r_ in rws_:
                        a_.plot([r_["rad_mm"]] * 2, [o_ + r_["s_L"], o_ + r_["s_R"]], "-", color=Gc, lw=1.2, alpha=0.7, zorder=3)
                        a_.plot(r_["rad_mm"], o_ + r_["s_all"], "D", color=Gc, ms=9, mec="k", mew=0.8, zorder=4)
                        a_.annotate(f"+{r_['db']}", (r_["rad_mm"], o_ + r_["s_all"]), textcoords="offset points",
                                    xytext=(7, 4), fontsize=7)
                    a_.plot([], [], "D", color=Gc, mec="k", label="formula from raw IMD")
                    a_.plot([], [], "-", color=Gc, lw=1.2, label="left to right channel")
                    if k_ == 1 and rws_:
                        mm_ = float(np.mean([r_["s_all"] for r_ in rws_]))
                        a_.axhline(o_ + mm_, color=Gc, lw=1, ls=":")
                        a_.text(0.02, 0.10, f"mean VTA {o_ + mm_:.2f}\u00b0  (= {o_:g} + {mm_:.2f})", transform=a_.transAxes,
                                fontsize=12, color="lightgreen")
                        a_.set_ylim(o_ - 0.5, o_ + max(5.0, max(r_["s_all"] for r_ in rws_) + 0.8))
                    a_.set_xlabel("groove radius [mm]")
                    a_.set_ylabel(yl_)
                    a_.set_title(ttl_)
                    a_.grid(alpha=0.25)
                    if k_ == 0:
                        a_.legend(fontsize=7, loc="upper left")
                    else:
                        a_.legend(fontsize=7, loc="lower right", bbox_to_anchor=(0.99, 0.10))
                fig_sb.tight_layout(rect=(0, 0.04, 1, 1))
                fig_sb.text(0.5, 0.012, up_sb.name, ha="center", va="bottom", fontsize=9, color=GRID_C if False else "0.8")
                png_ = io.BytesIO()
                fig_sb.savefig(png_, format="png", dpi=150)
                show(fig_sb)
                d1_, d2_ = st.columns(2)
                d1_.download_button("Download the table (CSV)", csv_bytes(list(tab_sb[0].keys()), [list(t_.values()) for t_ in tab_sb]),
                                    "sideb_formula_table.csv", "text/csv", key="sb_dl_csv")
                d2_.download_button("Download the plot (PNG)", png_.getvalue(), "sideb_formula_angles.png", "image/png", key="sb_dl_png")
                st.caption("Lateral bands give the size of the HTA only. Signs: the outer (400 Hz) bands always have a numerically "
                           "larger HTA than the inner (200 Hz) bands, with one sign per group (4/2, 2/0, 1/-1 or -1/-3). The "
                           "dashed curve is the arm tracking error shifted by the fitted yaw offset. The left and right channels can differ by a "
                           "few tenths of a degree; quote the channel mean.")

with tab4:
    st.subheader("Contact geometry at the current setting")
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    zz = np.array([-vert_ext / 2, vert_ext / 2])
    ax.plot([0, 0], zz, color=C_MATCH, ls="--", lw=2.5, label="Recorded wavefront / matched stylus line")
    ax.plot(np.tan(np.radians(d_eff)) * zz, zz, color=C_NOW, lw=3, label=f"Stylus line, SRA error {d_err:+.1f}\u00b0")
    ax.fill_betweenx(zz, 0, np.tan(np.radians(d_eff)) * zz, color=C_NOW, alpha=0.25)
    dz = vert_ext * 0.35
    ax.annotate("", xy=(np.tan(np.radians(e_eff)) * dz, dz), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=C_VTA, lw=2.5))
    ax.plot([], [], color=C_VTA, label=f"Stylus motion axis, VTA error {e_err:+.1f}\u00b0")
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-vert_ext / 2 - 8, vert_ext / 2 + 7)
    ax.set_xlabel("Forward along groove [\u00b5m]")
    ax.set_ylabel("Height on wall [\u00b5m]")
    ax.set_title("Side view (x axis exaggerated)")
    ax.legend(loc="upper left", fontsize=BASE_FONT - 4)
    finish(fig, ax, f"w = {skew_w:+.2f} \u00b5m over {vert_ext:.1f} \u00b5m height\n" + f"L={L:g} \u00b5m along 45\u00b0 wall")
    show(fig)

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.axhline(0, color=C_MATCH, ls="--", lw=2.5, label="Groove tangent (matched)")
    half_len = 3.0
    psi = np.radians(tip_yaw)
    ch = np.radians(hta)
    ax.plot([-half_len * np.cos(ch), half_len * np.cos(ch)], [-half_len * np.sin(ch), half_len * np.sin(ch)],
            color=C_VTA, lw=3, label=f"Stylus motion axis (cartridge yaw, HTA {hta:+.2f}\u00b0)")
    ax.plot([-half_len * np.cos(psi), half_len * np.cos(psi)], [-half_len * np.sin(psi), half_len * np.sin(psi)],
            color=C_NOW, lw=3, ls=":", label=f"Tip yaw = HTA + zenith = {tip_yaw:+.2f}\u00b0")
    ax.set_xlim(-3.4, 3.4)
    ax.set_ylim(-1.2, 1.2)
    ax.set_xlabel("Forward along groove (not to scale)")
    ax.set_ylabel("Across groove")
    ax.set_title("Plan view: yaw angles (exaggerated)")
    ax.legend(loc="upper left", fontsize=BASE_FONT - 4)
    finish(fig, ax, f"Wall skew from tip yaw {yaw_skew:+.2f} \u00b5m (right) / {-yaw_skew:+.2f} \u00b5m (left); "
                    f"channel offset {yaw_delay:.2f} \u00b5m")
    show(fig)
    with st.expander("Model, conventions and limits", expanded=True):
        st.markdown(f"""
- **Exact tangent form.** The cutter writes the groove with its axis and edge tilted by the cut angles, and the stylus
  reads it with the playback angles. Solving cut and playback together, the forward shift per unit excursion (or height)
  is tan(playback tilt) \u2212 tan(cut tilt), not tan(playback \u2212 cut). The model uses the exact form with tilt
  = VTA for the motion axis and tilt = SRA \u2212 90\u00b0 for the contact line, so the result depends on the cut angles
  as well as on the error. The sidebar errors are still playback minus cut. For 16.5\u00b0 cut and 20.5\u00b0 playback VTA
  the exact factor is 11 % larger than tan(4\u00b0). An SRA error of +x and \u2212x are no longer exactly the same.
- **SRA error** (playback minus cut SRA) tilts the contact line; the vertical extent of a line of length L on the
  45\u00b0 wall is L\u00b7cos45\u00b0, so the forward skew is w = L\u00b7cos45\u00b0\u00b7tan(error). A rigid stylus rides the
  *envelope* of the wall under that line, which acts like extra tracing width: it produces 2nd and 3rd harmonics
  and intermodulation, with a 2nd-harmonic term that is level-independent and grows with frequency.
- **VTA error** (playback minus cut VTA) tilts the motion axis of the stylus. A vertical excursion also moves the
  stylus forward by tan(error)\u00b7excursion, a phase modulation giving a 2nd-harmonic term in quadrature with the
  SRA term (the two add as RMS). It is independent of frequency, proportional to level, and **zero for pure
  lateral (mono) modulation**.
- **HTA error** (cartridge yaw): the stylus moves along a line turned by the HTA error against the groove tangent,
  so a lateral excursion also moves it forward by tan(HTA)\u00b7excursion, a phase modulation exactly like the VTA
  term but for lateral motion. It is zero for pure vertical modulation, frequency-independent, grows with level, and
  gives a 2nd harmonic of about (excursion rate / groove speed) \u00b7 tan(HTA)\u00b7\u221a2/2 in mono lateral,
  in quadrature with the tracing and SRA terms. This is the same tracing-error distortion known from tonearm alignment.
- **Zenith error** (tip turned against the cantilever) does not change the motion axis, so it adds **no** phase
  modulation. The **tip yaw** (HTA + zenith) does two things for both HTA and zenith: it gives the two walls opposite
  skews w = L\u00b7cos45\u00b0\u00b7(tan SRA error \u00b1 sin yaw), so both walls look steeper, as a rigid line
  rides the envelope under that skew, and it offsets the two contact centres by L\u00b7cos45\u00b0\u00b7sin(yaw)
  along the groove, a timing difference between the channels (about 5 \u00b5s per degree on a 38 \u00b5m line at
  R = 114 mm, 33\u2154 rpm). A timing difference between the channels is a plain delay: lateral content stays
  in phase in the sum but gets a comb filter, vertical content loses its antiphase.
- **Sign convention:** positive errors tilt the line top forward / move the stylus forward as it rises. A stylus fixed to
  the cantilever changes both together (tick *rigid* in the sidebar).
- **Even-order products** (HD2, f2\u00b1f1) are common-mode in the two walls: they cancel in a mono L+R sum for lateral
  modulation and remain in each channel and in the vertical/difference signal.
- **Limits:** the stylus is rigid (no vinyl compliance), so mismatch terms are upper bounds, particularly at low
  levels. The groove is assumed to be cut so that the cut angles reproduce it cleanly. Levels are groove velocities
  per wall (peak). Tracing distortion at zero error comes from the {r_t:g} \u00b5m ridge radius only.
- **Sign of HTA and zenith:** positive means the **right channel leads the left** in time (the right contact point is ahead
  along the groove, tip yawed so that the right wall is read earlier). The HTA phase modulation uses the same yaw, so a
  lateral motion toward the right wall moves the stylus forward for positive HTA. The wall skew depends only on the size of
  the yaw. The sign is a definition of the model, not yet checked against a measured cartridge. Elliptical-tip tracing
  changes and the 1/cos(yaw) wall steepness (under 0.5 % at 5\u00b0) are not modelled.
""")

# ----------------------------------------------------------------------------- footer
st.markdown("---")
st.caption(LICENSE_TEXT)
