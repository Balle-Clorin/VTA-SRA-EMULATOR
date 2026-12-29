#!/usr/bin/env python3
"""CBS STR-112 side B: VTA and HTA window.

HOW TO USE (Spyder or any Python on a PC, no command line needed)
  1. Put this file together with the simulator file (the Streamlit app, named 112B_VTA_Emulator_search_app.py or app.py),
     STR112_SideB_batch.py and STR112_SideB_select.py in one folder.
  2. Open this file in Spyder and press Run (F5).
  3. Press "Browse..." and choose the WAV recording of side B (16/24/32-bit, any sample rate, stereo,
     not RIAA-equalised, right channel = outer groove wall).
  4. Press "Analyse side B". The VTA and HTA result, the plot and the table appear when it is done.

The main result is the formula angle from the raw IMD (takes about a minute for the whole side). The slow
the Method box chooses between the Gust FM formula (fast) and the groove-model fit (slow).

Needs Python with numpy, scipy, matplotlib and Pillow (all part of Anaconda, which Spyder normally comes with).

License: PolyForm Noncommercial 1.0.0 (same as the simulator app).
"""
import contextlib
import csv
import io
import os
import queue
import subprocess
import sys
import threading
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import tkinter as tk
from tkinter import filedialog, messagebox, ttk


def _check_packages():
    missing = []
    for mod, pipname in (("numpy", "numpy"), ("scipy", "scipy"), ("matplotlib", "matplotlib"), ("PIL", "pillow")):
        try:
            __import__(mod)
        except ImportError:
            missing.append(pipname)
    return missing


class App:
    def __init__(self, root):
        self.root = root
        root.title("CBS STR-112 side B: VTA and HTA")
        root.geometry("1180x900")
        self.q = queue.Queue()
        self.worker = None
        self.stop_flag = False
        self.csv_path = ""
        self.photo = None
        self.pil_img = None
        v = tk.StringVar
        self.wav = v(value="")
        self.outdir = v(value="")
        self.cut_vta = v(value="16.5")
        self.cut_hta = v(value="0")
        self.arm_l = v(value="233.15")
        self.arm_d = v(value="215.35")
        self.arm_o = v(value="23.64")
        self.yaw = v(value="0")
        self.max_lat = v(value="15")
        self.max_vert = v(value="12")
        self.jobs = v(value="2")
        self.method = tk.StringVar(value="gust")      # gust = FM formula (fast), groove = groove-model fit (slow)
        self.status = v(value="Choose the recording of side B and press Analyse.")
        self._build()
        self.root.after(150, self._poll)

    # ------------------------------------------------------------------ layout
    def _build(self):
        pad = dict(padx=6, pady=3)
        top = ttk.LabelFrame(self.root, text="Recording")
        top.pack(fill="x", padx=8, pady=(8, 3))
        ttk.Label(top, text="WAV file of side B").grid(row=0, column=0, sticky="w", **pad)
        ttk.Entry(top, textvariable=self.wav, width=95).grid(row=0, column=1, sticky="we", **pad)
        ttk.Button(top, text="Browse...", command=self._browse_wav).grid(row=0, column=2, **pad)
        ttk.Label(top, text="Results folder").grid(row=1, column=0, sticky="w", **pad)
        ttk.Entry(top, textvariable=self.outdir, width=95).grid(row=1, column=1, sticky="we", **pad)
        ttk.Button(top, text="Browse...", command=self._browse_out).grid(row=1, column=2, **pad)
        top.columnconfigure(1, weight=1)

        st = ttk.LabelFrame(self.root, text="Settings (defaults are for CBS STR-112 and the SME V arm)")
        st.pack(fill="x", padx=8, pady=3)
        items = (("Reference VTA [deg] (record cut)", self.cut_vta), ("Reference HTA [deg]", self.cut_hta),
                 ("Arm effective length [mm]", self.arm_l), ("Pivot-spindle [mm]", self.arm_d),
                 ("Offset angle [deg]", self.arm_o), ("Highest lateral level [dB]", self.max_lat),
                 ("Highest vertical level [dB]", self.max_vert),
                 ("Turn the cartridge by [deg] (0 = as measured)", self.yaw))
        for i, (lab, var) in enumerate(items):
            r, c = divmod(i, 4)
            ttk.Label(st, text=lab).grid(row=2 * r, column=c, sticky="w", **pad)
            ttk.Entry(st, textvariable=var, width=12).grid(row=2 * r + 1, column=c, sticky="w", **pad)
        mf = ttk.LabelFrame(st, text="Method")
        mf.grid(row=4, column=0, columnspan=3, sticky="w", **pad)
        ttk.Radiobutton(mf, text="Gust FM formula  (fast: seconds)", value="gust", variable=self.method,
                        command=self._method_changed).pack(anchor="w", padx=6)
        ttk.Radiobutton(mf, text="Groove model fit  (slow: may take an hour or more)", value="groove", variable=self.method,
                        command=self._method_changed).pack(anchor="w", padx=6)
        ttk.Label(st, text="Processes for the fit").grid(row=4, column=3, sticky="e", **pad)
        ttk.Spinbox(st, from_=1, to=8, width=4, textvariable=self.jobs).grid(row=4, column=4, sticky="w", **pad)

        bar = ttk.Frame(self.root)
        bar.pack(fill="x", padx=8, pady=3)
        self.btn_go = ttk.Button(bar, text="Analyse side B", command=self._start)
        self.btn_go.pack(side="left", padx=4)
        self.btn_stop = ttk.Button(bar, text="Stop", command=self._stop, state="disabled")
        self.btn_stop.pack(side="left", padx=4)
        self.btn_redraw = ttk.Button(bar, text="Redraw with these settings", command=self._redraw, state="disabled")
        self.btn_redraw.pack(side="left", padx=4)
        ttk.Button(bar, text="Open results folder", command=self._open_folder).pack(side="right", padx=4)
        self.prog = ttk.Progressbar(self.root, mode="determinate")
        self.prog.pack(fill="x", padx=12, pady=2)
        ttk.Label(self.root, textvariable=self.status).pack(fill="x", padx=12)

        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True, padx=8, pady=6)
        self.tab_res = ttk.Frame(nb)
        self.tab_tab = ttk.Frame(nb)
        self.tab_log = ttk.Frame(nb)
        nb.add(self.tab_res, text="Result and plot")
        nb.add(self.tab_tab, text="Table")
        nb.add(self.tab_log, text="Log")
        self.nb = nb
        self.headline = tk.StringVar(value="")
        ttk.Label(self.tab_res, textvariable=self.headline, font=("Segoe UI", 15, "bold"),
                  foreground="#1b6e1b").pack(fill="x", padx=8, pady=(6, 0))
        self.summary = tk.Text(self.tab_res, height=7, font=("Consolas", 9), wrap="none")
        self.summary.pack(fill="x", padx=4, pady=4)
        self.summary.configure(state="disabled")
        self.img_label = ttk.Label(self.tab_res, anchor="center")
        self.img_label.pack(fill="both", expand=True)
        self.img_label.bind("<Configure>", lambda e: self._show_image())
        cols = ("row", "tones", "type", "level", "radius", "angle", "dev", "value", "left", "right", "arm")
        heads = ("Row", "Tones", "Type", "Level dB", "Radius mm", "Angle", "Deviation", "VTA or HTA [deg]", "Left",
                 "Right", "Model HTA")
        self.tree = ttk.Treeview(self.tab_tab, columns=cols, show="headings", height=18)
        for c, h in zip(cols, heads):
            self.tree.heading(c, text=h)
            self.tree.column(c, width=95, anchor="center")
        self.tree.pack(fill="both", expand=True, padx=4, pady=4)
        self.log = tk.Text(self.tab_log, font=("Consolas", 9), wrap="none")
        self.log.pack(fill="both", expand=True)

    # ------------------------------------------------------------------ helpers
    def _log(self, text):
        self.log.insert("end", text.rstrip("\n") + "\n")
        self.log.see("end")

    def _browse_wav(self):
        p = filedialog.askopenfilename(title="WAV file of side B", filetypes=[("WAV files", "*.wav *.wave"),
                                                                              ("All files", "*.*")])
        if p:
            self.wav.set(p)
            if not self.outdir.get():
                self.outdir.set(os.path.join(os.path.dirname(p), "STR112_sideB_results"))

    def _browse_out(self):
        p = filedialog.askdirectory(title="Results folder")
        if p:
            self.outdir.set(p)

    def _open_folder(self):
        d = self.outdir.get()
        if not d or not os.path.isdir(d):
            return
        try:
            if sys.platform.startswith("win"):
                os.startfile(d)                                   # noqa
            elif sys.platform == "darwin":
                subprocess.Popen(["open", d])
            else:
                subprocess.Popen(["xdg-open", d])
        except Exception as err:
            messagebox.showinfo("Results folder", "%s\n\n(%s)" % (d, err))

    def _settings(self):
        try:
            s = dict(cut_vta=float(self.cut_vta.get()), cut_hta=float(self.cut_hta.get()),
                     arm=dict(l_eff=float(self.arm_l.get()), d_piv=float(self.arm_d.get()),
                              offset=float(self.arm_o.get())),
                     yaw=self.yaw.get().strip() or "fit",
                     max_lat=int(float(self.max_lat.get())), max_vert=int(float(self.max_vert.get())),
                     jobs=max(1, int(float(self.jobs.get()))))
            if s["yaw"].lower() != "fit":
                float(s["yaw"])
        except ValueError:
            messagebox.showerror("Settings", "One of the settings is not a number (the cartridge turn may also be the word fit).")
            return None
        return s

    # ------------------------------------------------------------------ analysis
    def _start(self):
        wav = self.wav.get().strip()
        if not os.path.isfile(wav):
            messagebox.showerror("Recording", "Choose the WAV file of side B first.")
            return
        try:
            import STR112_SideB_batch as sb0
            app_py = sb0.find_engine(HERE)
        except FileNotFoundError as err:
            messagebox.showerror("Simulator file missing", str(err))
            return
        self._log("simulator file: " + os.path.basename(app_py))
        s = self._settings()
        if s is None:
            return
        outdir = self.outdir.get().strip() or os.path.join(os.path.dirname(wav), "STR112_sideB_results")
        os.makedirs(outdir, exist_ok=True)
        self.outdir.set(outdir)
        stem = os.path.splitext(os.path.basename(wav))[0]
        self.csv_path = os.path.join(outdir, stem + "_results.csv")
        self.stem_path = os.path.join(outdir, stem)
        self.stop_flag = False
        self.btn_go.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.btn_redraw.configure(state="disabled")
        self.prog.configure(value=0, maximum=1)
        self.status.set("Working ...")
        self.log.delete("1.0", "end")
        fit = self.method.get() == "groove"

        def work():
            try:
                import STR112_SideB_batch as sb
                sb.analyse(wav, app_py, self.csv_path, jobs=s["jobs"], include_18=False, fit=fit, arm=s["arm"],
                           log=lambda t: self.q.put(("log", t)),
                           progress=lambda n, tot, t: self.q.put(("prog", n, tot)),
                           stop=lambda: self.stop_flag)
                self.q.put(("done",))
            except Exception:
                self.q.put(("error", traceback.format_exc()))
        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def _stop(self):
        self.stop_flag = True
        self.status.set("Stopping after the current band ... (the finished bands are kept)")

    def _poll(self):
        try:
            while True:
                m = self.q.get_nowait()
                if m[0] == "log":
                    self._log(m[1])
                elif m[0] == "prog":
                    self.prog.configure(maximum=max(m[2], 1), value=m[1])
                    self.status.set("Band %d of %d done" % (m[1], m[2]))
                elif m[0] == "done":
                    self._finished()
                elif m[0] == "error":
                    self._log(m[1])
                    self.btn_go.configure(state="normal")
                    self.btn_stop.configure(state="disabled")
                    self.status.set("Failed, see the message.")
                    last = m[1].strip().splitlines()[-1]
                    messagebox.showerror("The analysis stopped", last + "\n\nThe full message is in the Log tab.")
        except queue.Empty:
            pass
        self.root.after(150, self._poll)

    def _finished(self):
        self.btn_go.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.status.set("Analysis done." if not self.stop_flag else "Stopped. The finished bands are kept.")
        self._redraw(first=True)

    # ------------------------------------------------------------------ result display
    def _redraw(self, first=False):
        if not self.csv_path or not os.path.isfile(self.csv_path):
            return
        s = self._settings()
        if s is None:
            return
        try:
            import STR112_SideB_select as ss
            with open(self.csv_path, newline="") as fh:
                has_fit = all(r.get("sra_err") not in (None, "") for r in csv.DictReader(fh))
            groove = self.method.get() == "groove" and has_fit
            if self.method.get() == "groove" and not has_fit:
                self._log("(this result was made with the Gust FM method only: choose Analyse side B to run the groove model fit)")
            png = self.stem_path + ("_angles_groove.png" if groove else "_angles.png")
            argv = [self.csv_path, "--out", png, "--cut-vta", str(s["cut_vta"]), "--cut-hta", str(s["cut_hta"]),
                    "--max-lat-db", str(s["max_lat"]), "--max-vert-db", str(s["max_vert"]), "--yaw-offset", s["yaw"],
                    "--arm", "%g,%g,%g" % (s["arm"]["l_eff"], s["arm"]["d_piv"], s["arm"]["offset"])]
            argv += ["--method", "groove" if groove else "gust"]
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                ss.main(argv)
            text = buf.getvalue()
            self._log(text)
            i = text.find("MAIN RESULT")
            block = text[i:text.find("  table written")] if i >= 0 else text
            self.summary.configure(state="normal")
            self.summary.delete("1.0", "end")
            self.summary.insert("end", block.rstrip() + "\n\nFiles in: " + os.path.dirname(png))
            self.summary.configure(state="disabled")
            import re
            mv = re.search(r"-> VTA = ([0-9.]+) \+ ([-+0-9.]+) = ([0-9.]+) deg", text)
            mh = re.search(r"yaw offset c = ([-+0-9.]+) deg", text)
            self.headline.set(("[Groove model]  " if groove else "[Gust FM formula]  ") + ("VTA %s\u00b0  (%s + %s)" % (mv.group(3), mv.group(1), mv.group(2)) if mv else "VTA: no vertical bands")
                              + ("      HTA curve = %s\u00b0 yaw offset + arm tracking error, outer larger than inner" % mh.group(1) if mh else ""))
            from PIL import Image
            self.pil_img = Image.open(png)
            self.pil_img.load()
            self._show_image()
            self._fill_table(png)
            self.btn_redraw.configure(state="normal")
            if first:
                self.nb.select(self.tab_res)
        except Exception:
            self._log(traceback.format_exc())
            messagebox.showerror("Plot", "The plot could not be made. See the Log tab.")

    def _method_changed(self):
        """Switching the method: re-draw when a result exists; the groove model needs its own (slow) analysis run."""
        if self.csv_path and os.path.isfile(self.csv_path):
            self._redraw()

    def _show_image(self):
        if self.pil_img is None:
            return
        from PIL import Image, ImageTk
        w, h = max(self.img_label.winfo_width(), 200), max(self.img_label.winfo_height(), 150)
        iw, ih = self.pil_img.size
        k = min(w / iw, h / ih)
        im = self.pil_img.resize((max(int(iw * k), 1), max(int(ih * k), 1)), Image.LANCZOS)
        self.photo = ImageTk.PhotoImage(im)
        self.img_label.configure(image=self.photo)

    def _fill_table(self, png):
        tab = os.path.splitext(png)[0] + "_table.csv"
        for i in self.tree.get_children():
            self.tree.delete(i)
        if not os.path.isfile(tab):
            return
        with open(tab, newline="") as fh:
            for r in csv.DictReader(fh):
                self.tree.insert("", "end", values=(r["row"], r["tones"], r["modulation"], r["level_dB"], r["radius_mm"],
                                                    r["angle"], r["deviation_deg"], r["absolute_angle_deg"],
                                                    r["absolute_left_deg"], r["absolute_right_deg"],
                                                    r["model_HTA_deg"]))


def main():
    miss = _check_packages()
    root = tk.Tk()
    if miss:
        messagebox.showerror("Missing packages", "Please install: " + ", ".join(miss) +
                             "\n\n(in the Anaconda Prompt: pip install " + " ".join(miss) + ")")
        root.destroy()
        return
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
