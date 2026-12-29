# Stylus SRA / VTA mismatch distortion Emulator&Corrector

- **Side B method switch (PC GUI)**: the *Method* box in `STR112_SideB_gui.py` chooses between the Gust FM formula (fast, seconds) and the groove-model fit (slow, an hour or more; run on the PC only). `STR112_SideB_select.py --method gust|groove` does the same from the command line. The Streamlit Side B tab uses the Gust FM formula only.

- **REV35**: the STR-112 table velocities (White and Gust 1979, Table 2) are source velocities, not per-wall velocities, so the Side B formula uses them as they are, times cos(cut VTA) for the vertical bands. Angles from the raw IMD are about 1.4 times larger than before (side B recording: VTA 22.5 instead of 20.6 deg).
- **REV34**: bands are identified by tone pair (200/400 Hz) and type (lateral/vertical), not by counting 16, so a side B recording with the +18 dB bands (or other bands) cut out works in the app tab and in the `STR112_SideB_*` scripts. A missing band is recognised from the 3 dB level steps; shortened bands are handled.
Streamlit app (`app.py`, REV33) that simulates a rigid line-contact stylus (MicroRidge-like) riding a
modulated 45/45 groove, with the playback **SRA** (stylus rake angle) and **VTA** set independently
of the cutting angles. It computes harmonic and intermodulation distortion numerically.

## What it does

- **Single tone**: HD2 to HD6 (all results in dB and %, with THD), fundamental loss, mono-sum and difference-signal HD2, compared with the matched
  (tracing-distortion-only) case, plus a small-signal hand estimate as a sanity check.
- **Two-tone IMD**: presets for 400 Hz + 4 kHz (LF +12 dB, flat), SMPTE 60 Hz + 7 kHz 4:1, CCIF 19 + 20 kHz, or
  custom tones; flat groove-velocity levels or RIAA-weighted (electrical) levels. A simulated output FFT
  (velocity or displacement, range adjustable, default 200 to 6000 Hz for 400 Hz + 4 kHz) shows the carrier, the LF
  tone and the sidebands. Interaction products are
  separated from each tone's own harmonics (important when f2 is a harmonic of f1, e.g. 400 Hz / 4 kHz).
- **Channel timing and phase analysis** (WAV tab): L/R delay at f1 and f2 (positive = right leads), implied tip yaw, and the split of the f2 +/- f1 sidebands between mono sum and difference signal, for lateral and vertical bands (HTA / zenith evaluation).
- **Fit angles** (WAV tab): searches SRA error, VTA error, HTA and optionally zenith that minimise the f2 +/- f1 sideband sum of the corrected file over whole record revolutions, within a search range, with the radius, level and cut angles fixed.
- **Sweeps**: 2nd harmonic vs frequency (matched, SRA only, VTA only, HTA + zenith only, all) and an SRA x VTA error map.
- **WAV distortion generator**: upload a WAV (or use a test signal) and get the file back with the distortion that
  the chosen SRA/VTA errors cause, plus a distortion-only file, in-page playback, RMS figures in dB and % and a
  spectrum of program and added distortion. The file is taken as the ideal playback signal (RIAA recording curve or flat
  velocity, level scale set by the user), run through the stylus model on both walls, and converted back. The
  contact calculation is reduced exactly to a 1-D envelope (SRA = flat-bottomed ridge of width L cos45 tan(error), VTA = position
  shift tan(error) x vertical motion), checked against the 2-D solver. Needs `scipy`.
  It can also **correct** an SRA/VTA error in a file: the distortion caused by the error is estimated and subtracted
  (SRA and VTA together, 1 to 8 passes, adjustable strength).
- **User guide** at the top of the sidebar: how to use the app, the method and how to read the results.
- **Geometry and notes**: side-view sketch of the contact line and motion axis, model description and limits.

## Model in short

| Item | Treatment |
|---|---|
| Groove | Two planar walls 45 deg from vertical; wall-normal displacement m(x) per wall |
| Matched case | Groove cut so a stylus at cut SRA and cut VTA reproduces it; only tracing distortion from the ridge radius remains |
| SRA error | Tilts the contact line (length L along the wall): forward skew w = L cos45 (tan(SRA_play - 90) - tan(SRA_cut - 90)) |
| VTA error | Tilts the stylus motion axis: a vertical excursion also moves the stylus forward by (tan VTA_play - tan VTA_cut) x excursion (exact form; zero for pure lateral modulation) |
| HTA error | Cartridge yaw: a lateral excursion also moves the stylus forward by tan(HTA) x excursion (phase modulation, zero for pure vertical modulation) |
| Zenith error | Tip turned against the cantilever: no phase modulation. Tip yaw = HTA + zenith skews the two walls oppositely, w = L cos45 (tan SRA error +/- sin yaw), and offsets the channels in time by L cos45 sin(yaw) / groove speed. Positive HTA or zenith = right channel leads the left |
| Contact | Rigid: the stylus rides the envelope of the wall under the contact line and ridge radius |
| Coupling | Both walls solved together |

Main results at 60 mm radius, 5 cm/s peak per wall, L = 38 um, r = 2.5 um, 2 deg SRA error: the SRA term grows with
frequency and is independent of level; the VTA term is independent of frequency, proportional to level, and in
quadrature with the SRA term.

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

Repository with `app.py`, `requirements.txt`, `.streamlit/config.toml`, `README.md` and `LICENSE`; set the main
file to `app.py`. `streamlit==1.40.2` is pinned.

## Limits

The stylus is rigid (no vinyl compliance), so the mismatch terms are upper bounds, particularly at low signal
levels. The matched groove is assumed to be reproduced exactly at the cut angles. Levels are groove velocities per
wall (peak), no RIAA unless selected. Signs: a positive error tilts the line top forward or moves the stylus
forward as it rises. A stylus fixed to the cantilever changes SRA and VTA together (tick *rigid* in the sidebar).

## License

PolyForm Noncommercial License 1.0.0 (noncommercial use only), see `LICENSE`. The app header, footer, source file
and the WAV files it writes (text tag) carry the notice.
Required Notice: Copyright 2026 Erik (https://github.com/Balle-Clorin)

- **Side B tab and yaw offset (REV33)**: new tab *Side B (CBS STR-112)* with the whole-side formula analysis (see the end of this file). The sign of a lateral HTA is no longer tied to the arm theory: HTA = cartridge yaw offset + arm tracking error, with the yaw offset fitted to the lateral bands, so the outer HTA is always larger than the inner one whatever the signs. The WAV tab's box for one lateral band lets you choose the sign and shows the yaw offset each sign would mean. `STR112_SideB_select.py` and the window got the same model (`--yaw-offset`).
- **Angle from the raw IMD (REV32)**: new box in the WAV tab. It gives the VTA error of a vertical two-tone band, or the size of the HTA of a lateral band, directly from the measured sidebands (no fit). It is an upper bound (all the IMD is assumed to come from that one angle). For a lateral band the sign is your choice (default: that of the tonearm tracking error). Optionally enter the band's known velocity from the test record's table instead of the 0 dBFS level.
- **Tonearm alignment (REV31)**: optional sidebar box with effective length, pivot-to-spindle distance and offset angle (SME V defaults). It shows the arm's horizontal tracking error at the groove radius and can add it to HTA; the fit tool compares the fitted HTA with it.
- **HTA phase-modulation sign (REV31)**: the sign of the HTA phase-modulation term was reversed against the channel timing and wall skew. Checked on two CBS STR-112 lateral bands (138 mm and 100 mm), where the fitted HTA now follows the arm tracking error with the same sign (use the tonearm box without flipping).

## Side B on a PC with Spyder (window, no command line)

1. Put the simulator file (`112B_VTA_Emulator_search_app.py` or `app.py`: these two exact names are looked for, nothing else), `STR112_SideB_batch.py`, `STR112_SideB_select.py` and `STR112_SideB_gui.py` in one folder. You need Python with numpy, scipy, matplotlib and Pillow (Anaconda, which Spyder usually comes with, has all of them). Streamlit is not needed.
2. Open `STR112_SideB_gui.py` in Spyder and press Run (F5). A window opens.
3. Press Browse and choose the WAV recording of the whole side B (stereo, 16/24/32-bit or float, any sample rate, not RIAA-equalised, right channel on the outer groove wall). The first track (the 4 kHz reference tone) may be cut off.
4. Press **Analyse side B**. The formula result takes about 10 seconds to a minute. The window then shows the VTA headline, the plot (HTA and VTA against groove radius), the table and the log. All files are saved in the results folder.
5. The settings (reference VTA 16.5, reference HTA 0, the SME V arm, the highest level used) can be changed, and **Redraw** remakes the plot without a new analysis.
6. Optional: tick *Also run the engine fit* before Analyse to get the engine fits, then tick *Show diagnostics* in the window. The engine fit takes an hour or more. It is a diagnostic only: the formula angles are the main result.

If Spyder says a package is missing, open the Anaconda Prompt and type `pip install numpy scipy matplotlib pillow`.

## Run the side B tools from the command line (without Streamlit)

The side B scripts do not use Streamlit. You need Python 3.10 or newer and these packages:

    pip install -r requirements-cli.txt

Keep the simulator file (`112B_VTA_Emulator_search_app.py` or `app.py`), `STR112_SideB_batch.py` and `STR112_SideB_select.py` in one folder (the scripts read its calculation part). Then:

    python STR112_SideB_batch.py side_b.wav --out sideb_results.csv --no-fit     (formula angles only, fast)
    python STR112_SideB_batch.py side_b.wav --out sideb_results.csv --jobs 2     (with the slow engine fit)
    python STR112_SideB_batch.py --channels --out sideb_results.csv              (optional, for the diagnostics plot)
    python STR112_SideB_select.py sideb_results.csv --out sideb_angles.png                    (add --diagnostics for the engine fits)

The result is `sideb_angles.png` (absolute VTA and HTA against groove radius) and `sideb_angles_table.csv`. An interrupted run can be resumed by running the same command again.

## Side B batch tools (CBS STR-112)

- `STR112_SideB_batch.py` (reads stereo WAV files of 8/16/24/32-bit integer or float type at any sample rate; tested with 16-bit/48k, 24-bit/48k and 24-bit/96k): splits a recording of side B into its bands, calibrates each from the White and Gust peak velocity and measures the IMD. For each band it gives (1) the **formula angle**, the angle that alone would produce the measured IMD (vertical bands: VTA error; lateral bands: size of the HTA), for both channels and for each channel, and (2) the engine fit of HTA (lateral) or VTA, SRA and HTA (vertical). It writes `sideb_results.csv`. It uses the engine in `112B_VTA_Emulator_search_app.py` (or `app.py`), so keep the two files together. The +18 dB bands are skipped by default. The formula uses the measured tone frequencies (columns `f1_meas`, `f2_meas`) instead of the nominal 400 or 200 Hz and 4000 Hz. `--formula-only` recomputes the formula columns in an existing results file; give the recording as well to measure the frequencies (no refit), otherwise nominal frequencies are used.
- `STR112_SideB_select.py`: the main plot shows the formula angles as absolute values against groove radius (VTA = reference `--cut-vta`, default 16.5, plus the deviation; HTA = reference `--cut-hta`, default 0, plus the deviation), with the tonearm tracking error for HTA and the mean VTA. It also writes `<out>_table.csv` with the deviation and the absolute angle for each band. Lateral formula values have no sign of their own. The sign comes from the model HTA = cartridge yaw offset + arm tracking error at that radius, with the one yaw offset `c` fitted to the sizes of the lateral bands (`--yaw-offset fit`, the default; `--yaw-offset 0` gives pure arm theory, any other number fixes it). The tracking error falls from the outer to the inner groove, so the outer HTA is always larger than the inner one, whatever the signs: 4/2, 2/0, 1/-1 or -1/-3 are all possible. The table has the fitted model in `model_HTA_deg`. The formula assumes all IMD comes from that one angle, so each value is an upper bound. The highest bands (above +12 dB) are left out. `--diagnostics` adds the engine fits (joint, left, right, average), the bands the engine rules drop, and the engine SRA against level panel.


## Side B tab in the Streamlit app (REV33)

The app has a tab *Side B (CBS STR-112)*: upload the whole of side B (stereo WAV, not RIAA-equalised), press *Analyse side B*, and the formula angles appear in a few seconds: VTA = cut VTA + mean deviation of the vertical bands, HTA = cartridge yaw offset + arm tracking error (yaw offset fitted to the lateral bands, or entered, or 0), a table and a plot, both downloadable. It needs no level calibration (the record's table velocities and radii are used). It does not run the slow engine fit; that stays in the desktop scripts. The upload limit of the hosted page is 100 MB (`.streamlit/config.toml`), about 9 minutes of 16-bit/48 kHz stereo; 24-bit or 96 kHz recordings of a whole side are larger, so use the desktop window for those.
