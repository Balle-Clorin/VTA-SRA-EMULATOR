# Stylus SRA / VTA mismatch distortion Emulator&Corrector

Streamlit app (`app.py`, REV32) that simulates a rigid line-contact stylus (MicroRidge-like) riding a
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

- **Angle from the raw IMD (REV32)**: new box in the WAV tab. It gives the VTA error of a vertical two-tone band, or the size of the HTA of a lateral band, directly from the measured sidebands (no fit). It is an upper bound (all the IMD is assumed to come from that one angle). Lateral values take their sign from the tonearm tracking error. Optionally enter the band's known velocity from the test record's table instead of the 0 dBFS level.
- **Tonearm alignment (REV31)**: optional sidebar box with effective length, pivot-to-spindle distance and offset angle (SME V defaults). It shows the arm's horizontal tracking error at the groove radius and can add it to HTA; the fit tool compares the fitted HTA with it.
- **HTA phase-modulation sign (REV31)**: the sign of the HTA phase-modulation term was reversed against the channel timing and wall skew. Checked on two CBS STR-112 lateral bands (138 mm and 100 mm), where the fitted HTA now follows the arm tracking error with the same sign (use the tonearm box without flipping).

## Run the side B tools without Streamlit

The side B scripts do not use Streamlit. You need Python 3.10 or newer and these three packages:

    pip install -r requirements-cli.txt

Keep `app.py`, `sideb_batch.py` and `sideb_select.py` in one folder (the scripts read the calculation part of `app.py`). Then:

    python sideb_batch.py side_b.wav --app app.py --out sideb_results.csv --jobs 2
    python sideb_batch.py --channels --app app.py --out sideb_results.csv     (optional, for the diagnostics plot)
    python sideb_select.py sideb_results.csv --out sideb_angles.png            (add --diagnostics for the engine fits)

The result is `sideb_angles.png` (absolute VTA and HTA against groove radius) and `sideb_angles_table.csv`. The recording must be a stereo WAV that is not RIAA-equalised, with the right channel on the outer groove wall. The analysis of a full side takes a long time (tens of minutes on two cores), and an interrupted run can be resumed by running the same command again.

## Side B batch tools (CBS STR-112)

- `sideb_batch.py` (reads stereo WAV files of 8/16/24/32-bit integer or float type at any sample rate; tested with 16-bit/48k, 24-bit/48k and 24-bit/96k): splits a recording of side B into its bands, calibrates each from the White and Gust peak velocity and measures the IMD. For each band it gives (1) the **formula angle**, the angle that alone would produce the measured IMD (vertical bands: VTA error; lateral bands: size of the HTA), for both channels and for each channel, and (2) the engine fit of HTA (lateral) or VTA, SRA and HTA (vertical). It writes `sideb_results.csv`. It uses the engine in `app.py`, so keep the two files together. The +18 dB bands are skipped by default. `--formula-only` adds the formula columns to an existing results file without the recording.
- `sideb_select.py`: the main plot shows the formula angles as absolute values against groove radius (VTA = reference `--cut-vta`, default 16.5, plus the deviation; HTA = reference `--cut-hta`, default 0, plus the deviation), with the tonearm tracking error for HTA and the mean VTA. It also writes `<out>_table.csv` with the deviation and the absolute angle for each band. Lateral formula values have no sign of their own, so the sign is taken from the arm theory. The formula assumes all IMD comes from that one angle, so each value is an upper bound. The highest bands (above +12 dB) are left out. `--diagnostics` adds the engine fits (joint, left, right, average), the bands the engine rules drop, and the engine SRA against level panel.
