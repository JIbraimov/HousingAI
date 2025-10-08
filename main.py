import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class SimpleLinearRegApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Linear Regression — California Housing (Compact)")
        self.geometry("1100x650")

        self.df = None
        self.model = None
        self.scaler = None
        self.features = []
        self.target_name = "MedHouseVal"

        self._create_widgets()
        self._load_dataset()

    def _create_widgets(self):
        frame_top = ttk.Frame(self)
        frame_top.pack(fill=tk.X, padx=10, pady=5)

        ttk.Button(frame_top, text="Train Model", command=self._train_model).pack(side=tk.LEFT, padx=5)
        ttk.Button(frame_top, text="About Dataset", command=self._show_feature_info).pack(side=tk.LEFT, padx=5)
        self.status_label = ttk.Label(frame_top, text="Dataset not loaded")
        self.status_label.pack(side=tk.LEFT, padx=20)

        metrics_frame = ttk.LabelFrame(self, text="Model Metrics")
        metrics_frame.pack(fill=tk.X, padx=10, pady=5)
        self.metrics_text = tk.Text(metrics_frame, height=10, wrap=tk.WORD)
        self.metrics_text.pack(fill=tk.X, padx=5, pady=5)

        plot_frame = ttk.LabelFrame(self, text="Predicted vs Actual")
        plot_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        self.fig = Figure(figsize=(6, 5), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        manual_frame = ttk.LabelFrame(self, text="Manual Prediction")
        manual_frame.pack(fill=tk.X, padx=10, pady=10)

        self.manual_entries_frame = ttk.Frame(manual_frame)
        self.manual_entries_frame.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5, pady=5)

        right_side = ttk.Frame(manual_frame)
        right_side.pack(side=tk.RIGHT, padx=10)

        self.pred_label = ttk.Label(right_side, text="Prediction: —", font=("Arial", 11, "bold"))
        self.pred_label.pack(pady=5)
        self.pred_button = ttk.Button(right_side, text="Predict", command=self._predict_manual, state='disabled')
        self.pred_button.pack()

    def _load_dataset(self):
        data = fetch_california_housing()
        X = pd.DataFrame(data.data, columns=data.feature_names)
        y = pd.Series(data.target, name=self.target_name)
        self.df = pd.concat([X, y], axis=1)
        self.features = data.feature_names
        self.status_label.config(text=f"Loaded dataset: {self.df.shape[0]} rows, {len(self.features)} features")
        self._build_manual_inputs()

    def _build_manual_inputs(self):
        for w in self.manual_entries_frame.winfo_children():
            w.destroy()
        self.manual_entries = {}

        # создаем поля в строку
        for i, feat in enumerate(self.features):
            ttk.Label(self.manual_entries_frame, text=feat).grid(row=0, column=i, padx=3, pady=3)
            v = tk.StringVar()
            ttk.Entry(self.manual_entries_frame, textvariable=v, width=8).grid(row=1, column=i, padx=3, pady=3)
            self.manual_entries[feat] = v

    def _train_model(self):
        X = self.df[self.features].values
        y = self.df[self.target_name].values
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        self.model = LinearRegression()
        self.model.fit(X_train_scaled, y_train)

        y_pred = self.model.predict(X_test_scaled)

        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        self.metrics_text.delete('1.0', tk.END)
        self.metrics_text.insert(tk.END, f"MSE:  {mse:.4f}\n")
        self.metrics_text.insert(tk.END, f"RMSE: {rmse:.4f}\n")
        self.metrics_text.insert(tk.END, f"MAE:  {mae:.4f}\n")
        self.metrics_text.insert(tk.END, f"R²:   {r2:.4f}\n\n")

        formula = "y = " + " + ".join([f"{coef:.3f}*{feat}" for coef, feat in zip(self.model.coef_, self.features)])
        formula += f" + {self.model.intercept_:.3f}"
        self.metrics_text.insert(tk.END, f"Regression formula:\n{formula}\n")

        self._update_plot(y_test, y_pred)
        self.pred_button.config(state='normal')
        self.status_label.config(text="Model trained successfully!")

    def _update_plot(self, y_true, y_pred):
        self.ax.clear()
        self.ax.scatter(y_true, y_pred, alpha=0.6)
        mn = min(min(y_true), min(y_pred))
        mx = max(max(y_true), max(y_pred))
        self.ax.plot([mn, mx], [mn, mx], 'r--')
        self.ax.set_xlabel("Actual")
        self.ax.set_ylabel("Predicted")
        self.ax.set_title("Predicted vs Actual (Linear Regression)")
        self.canvas.draw()

    def _predict_manual(self):
        if not self.model:
            messagebox.showwarning("Warning", "Train model first!")
            return
        try:
            vals = [float(self.manual_entries[f].get()) for f in self.features]
            X = np.array(vals).reshape(1, -1)
            X_scaled = self.scaler.transform(X)
            pred = self.model.predict(X_scaled)[0]
            self.pred_label.config(text=f"Prediction: {pred:.3f} (×100,000 USD)")
        except ValueError:
            messagebox.showerror("Input error", "Введите корректные числовые значения!")

    def _show_feature_info(self):
        info = """
California Housing Dataset:

Features:
- MedInc: Median income (×10,000 USD)
- HouseAge: Median house age (years)
- AveRooms: Average rooms per household
- AveBedrms: Average bedrooms per household
- Population: Total population in block
- AveOccup: Average occupants per household
- Latitude: Geographic latitude
- Longitude: Geographic longitude

Target:
- MedHouseVal: Median house value (×100,000 USD)
"""
        messagebox.showinfo("About Dataset", info)


if __name__ == "__main__":
    app = SimpleLinearRegApp()
    app.mainloop()
