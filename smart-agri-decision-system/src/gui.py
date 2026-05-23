import os
import random
import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import matplotlib.image as mpimg
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from utils import load_all_models, predict_single, format_metrics_table

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "crop_recommendation.csv")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

CROP_EMOJI = {
    "rice": "\U0001F35A",
    "maize": "\U0001F33D",
    "banana": "\U0001F34C",
    "apple": "\U0001F34E",
    "mango": "\U0001F96D",
    "grapes": "\U0001F347",
    "orange": "\U0001F34A",
    "watermelon": "\U0001F349",
    "papaya": "\U0001F96D",
    "coconut": "\U0001F965",
    "pomegranate": "\U0001F347",
    "coffee": "\u2615",
    "cotton": "\U0001F33F",
    "jute": "\U0001F33F",
}


class SmartAgriApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Smart Agriculture Decision Support System")
        self.root.geometry("1280x800")
        self.root.resizable(True, True)

        self.models = None
        try:
            self.models = load_all_models()
        except FileNotFoundError:
            messagebox.showwarning(
                "Models Not Found",
                "Models not found. Run training first to enable predictions.",
            )

        self._setup_style()

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.tab_prediction = ttk.Frame(self.notebook)
        self.tab_performance = ttk.Frame(self.notebook)
        self.tab_dataset = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_prediction, text="Prediction")
        self.notebook.add(self.tab_performance, text="Model Performance")
        self.notebook.add(self.tab_dataset, text="Dataset")

        self._build_prediction_tab()
        self._build_performance_tab()
        self._build_dataset_tab()

    def _setup_style(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background="#f5f2e9")
        style.configure("TLabel", background="#f5f2e9", foreground="#3f3f3f")
        style.configure("Header.TLabel", font=("Segoe UI", 16, "bold"), foreground="#2f4f2f")
        style.configure("SubHeader.TLabel", font=("Segoe UI", 11, "bold"), foreground="#3a5f0b")
        style.configure("TNotebook", background="#f5f2e9")
        style.configure("TNotebook.Tab", padding=(10, 5))
        style.configure("TLabelframe", background="#f5f2e9", foreground="#2f4f2f")
        style.configure("TLabelframe.Label", background="#f5f2e9", foreground="#2f4f2f")
        style.configure("TScale", background="#f5f2e9")
        style.configure("TButton", font=("Segoe UI", 10))

    def _build_prediction_tab(self):
        left_frame = ttk.Labelframe(self.tab_prediction, text="Soil & Climate Parameters", padding=12)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=False, padx=12, pady=12)

        right_frame = ttk.Labelframe(self.tab_prediction, text="Analysis Results", padding=12)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=12, pady=12)

        self.slider_vars = {}
        self.value_labels = {}
        slider_specs = [
            ("Nitrogen (N)", "N", 0, 140, 90),
            ("Phosphorus (P)", "P", 5, 145, 60),
            ("Potassium (K)", "K", 5, 205, 50),
            ("Temperature (C)", "temperature", 8, 44, 26),
            ("Humidity (%)", "humidity", 14, 100, 70),
            ("pH", "ph", 3.5, 9.5, 6.5),
            ("Rainfall (mm)", "rainfall", 20, 300, 100),
        ]

        for row, (label, key, min_val, max_val, default) in enumerate(slider_specs):
            ttk.Label(left_frame, text=label, style="SubHeader.TLabel").grid(
                row=row, column=0, sticky="w", pady=6
            )
            var = tk.DoubleVar(value=default)
            scale = ttk.Scale(
                left_frame,
                from_=min_val,
                to=max_val,
                variable=var,
                orient=tk.HORIZONTAL,
                length=260,
                command=lambda v, k=key: self._update_value_label(k, v),
            )
            scale.grid(row=row, column=1, padx=8, pady=6)
            value_label = ttk.Label(left_frame, text=f"{default:.2f}")
            value_label.grid(row=row, column=2, sticky="w")

            self.slider_vars[key] = var
            self.value_labels[key] = value_label

        button_frame = ttk.Frame(left_frame)
        button_frame.grid(row=len(slider_specs), column=0, columnspan=3, pady=12)

        run_btn = tk.Button(
            button_frame,
            text="\u25b6 Run Analysis",
            bg="#6aa84f",
            fg="white",
            padx=12,
            pady=6,
            command=self._run_analysis,
        )
        run_btn.pack(side=tk.LEFT, padx=6)

        ttk.Button(button_frame, text="\u21ba Reset", command=self._reset_sliders).pack(
            side=tk.LEFT, padx=6
        )
        ttk.Button(button_frame, text="\u2684 Random Sample", command=self._random_sample).pack(
            side=tk.LEFT, padx=6
        )

        self.crop_label = ttk.Label(right_frame, text="Crop: --", style="Header.TLabel")
        self.crop_label.pack(anchor="w", pady=(4, 10))

        self.zone_label = ttk.Label(right_frame, text="Zone: --", font=("Segoe UI", 12, "bold"))
        self.zone_label.pack(anchor="w", pady=4)

        self.guidance_label = ttk.Label(
            right_frame,
            text="Guidance: --",
            wraplength=520,
            justify=tk.LEFT,
        )
        self.guidance_label.pack(anchor="w", pady=6)

        self.yield_label = ttk.Label(right_frame, text="Yield: --", font=("Segoe UI", 12, "bold"))
        self.yield_label.pack(anchor="w", pady=6)

        self.confidence_label = ttk.Label(right_frame, text="Confidence: --")
        self.confidence_label.pack(anchor="w", pady=4)

        self.status_bar = tk.Frame(right_frame, bg="#a4c2a5", height=10)
        self.status_bar.pack(fill=tk.X, pady=(10, 4))

    def _build_performance_tab(self):
        top_frame = ttk.Frame(self.tab_performance)
        top_frame.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        self.fig = Figure(figsize=(11, 4))
        self.ax1 = self.fig.add_subplot(1, 3, 1)
        self.ax2 = self.fig.add_subplot(1, 3, 2)
        self.ax3 = self.fig.add_subplot(1, 3, 3)

        self.canvas = FigureCanvasTkAgg(self.fig, master=top_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        refresh_btn = ttk.Button(top_frame, text="Refresh", command=self._refresh_performance_plots)
        refresh_btn.pack(anchor="e", pady=6)

        self.metrics_text = tk.Text(self.tab_performance, height=10, wrap=tk.WORD)
        self.metrics_text.pack(fill=tk.X, padx=12, pady=(0, 12))

        self._refresh_performance_plots()
        self._load_metrics_text()

    def _build_dataset_tab(self):
        frame = ttk.Frame(self.tab_dataset)
        frame.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        columns = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall", "label"]
        self.tree = ttk.Treeview(frame, columns=columns, show="headings", height=18)
        for col in columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=120, anchor="center")

        y_scroll = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=self.tree.yview)
        x_scroll = ttk.Scrollbar(frame, orient=tk.HORIZONTAL, command=self.tree.xview)
        self.tree.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)

        self.tree.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")

        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)

        self.stats_label = ttk.Label(frame, text="Dataset stats: --")
        self.stats_label.grid(row=2, column=0, sticky="w", pady=8)

        self._load_dataset_table()

    def _update_value_label(self, key, value):
        self.value_labels[key].config(text=f"{float(value):.2f}")

    def _reset_sliders(self):
        defaults = {
            "N": 90,
            "P": 60,
            "K": 50,
            "temperature": 26,
            "humidity": 70,
            "ph": 6.5,
            "rainfall": 100,
        }
        for key, val in defaults.items():
            self.slider_vars[key].set(val)
            self.value_labels[key].config(text=f"{val:.2f}")

    def _random_sample(self):
        ranges = {
            "N": (0, 140),
            "P": (5, 145),
            "K": (5, 205),
            "temperature": (8, 44),
            "humidity": (14, 100),
            "ph": (3.5, 9.5),
            "rainfall": (20, 300),
        }
        for key, (low, high) in ranges.items():
            val = random.uniform(low, high)
            self.slider_vars[key].set(val)
            self.value_labels[key].config(text=f"{val:.2f}")

    def _run_analysis(self):
        if not self.models:
            messagebox.showwarning("Models Missing", "Train models before running analysis.")
            return

        try:
            result = predict_single(
                n=self.slider_vars["N"].get(),
                p=self.slider_vars["P"].get(),
                k=self.slider_vars["K"].get(),
                temp=self.slider_vars["temperature"].get(),
                humidity=self.slider_vars["humidity"].get(),
                ph=self.slider_vars["ph"].get(),
                rainfall=self.slider_vars["rainfall"].get(),
                scaler=self.models.scaler,
                dt_model=self.models.dt_model,
                kmeans=self.models.kmeans,
                lr_model=self.models.lr_model,
                encoder=self.models.encoder,
                cluster_labels=self.models.cluster_labels,
                residual_std=self.models.residual_std,
            )
        except Exception as exc:
            messagebox.showerror("Prediction Error", f"Failed to run analysis: {exc}")
            return

        crop = result["crop"]
        emoji = CROP_EMOJI.get(crop, "\U0001F331")
        self.crop_label.config(text=f"{emoji} Crop: {crop.title()}")
        self.zone_label.config(text=f"Zone: {result['zone_label']}")
        self.guidance_label.config(text=f"Guidance: {result['guidance']}")

        self.yield_label.config(
            text=(
                "Yield: "
                f"{result['yield_pred']:.1f} kg/ha "
                f"(CI {result['yield_lower']:.1f} - {result['yield_upper']:.1f})"
            )
        )
        self.confidence_label.config(text=f"Confidence: {result['confidence'] * 100:.1f}%")

        if result["confidence"] >= 0.75:
            self.status_bar.config(bg="#6aa84f")
        elif result["confidence"] >= 0.5:
            self.status_bar.config(bg="#f6b26b")
        else:
            self.status_bar.config(bg="#e06666")

    def _refresh_performance_plots(self):
        self.ax1.clear()
        self.ax2.clear()
        self.ax3.clear()

        self._load_plot(self.ax1, "feature_importance.png", "Feature Importance")
        self._load_plot(self.ax2, "cluster_scatter.png", "Cluster Scatter")
        self._load_plot(self.ax3, "residual_plot.png", "Residual Plot")

        self.canvas.draw()

    def _load_plot(self, axis, filename, title):
        path = os.path.join(RESULTS_DIR, filename)
        axis.set_title(title)
        axis.axis("off")
        if os.path.exists(path):
            image = mpimg.imread(path)
            axis.imshow(image)
        else:
            axis.text(0.5, 0.5, "Plot not found", ha="center", va="center")

    def _load_metrics_text(self):
        metrics_path = os.path.join(RESULTS_DIR, "metrics_summary.txt")
        if os.path.exists(metrics_path):
            with open(metrics_path, "r", encoding="utf-8") as f:
                content = f.read()
        else:
            content = "Metrics summary not found. Run training to generate it."

        self.metrics_text.delete("1.0", tk.END)
        self.metrics_text.insert(tk.END, content)

    def _load_dataset_table(self):
        if os.path.exists(DATA_PATH):
            df = pd.read_csv(DATA_PATH)
        else:
            df = pd.DataFrame(columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall", "label"])

        for row in self.tree.get_children():
            self.tree.delete(row)

        for _, row in df.head(50).iterrows():
            values = [
                f"{row['N']:.2f}",
                f"{row['P']:.2f}",
                f"{row['K']:.2f}",
                f"{row['temperature']:.2f}",
                f"{row['humidity']:.2f}",
                f"{row['ph']:.2f}",
                f"{row['rainfall']:.2f}",
                row["label"],
            ]
            self.tree.insert("", tk.END, values=values)

        stats_text = f"Rows: {len(df)} | Columns: {len(df.columns)}"
        self.stats_label.config(text=f"Dataset stats: {stats_text}")


if __name__ == "__main__":
    root = tk.Tk()
    SmartAgriApp(root)
    root.mainloop()
