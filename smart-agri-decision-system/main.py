import argparse
import glob
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_PATH = os.path.join(PROJECT_ROOT, "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from preprocessing import load_and_preprocess
from models import train_all_models
from utils import ensure_dirs


def _models_ready():
    model_files = glob.glob(os.path.join(PROJECT_ROOT, "models", "*.joblib"))
    return len(model_files) >= 5


def main():
    parser = argparse.ArgumentParser(description="Smart Agriculture Decision Support System")
    parser.add_argument("--train-only", action="store_true", help="Train models only, skip GUI")
    parser.add_argument("--gui-only", action="store_true", help="Launch GUI without training")
    args = parser.parse_args()

    ensure_dirs()

    if args.gui_only and not _models_ready():
        raise FileNotFoundError("Models not found. Run python main.py --train-only first.")

    if not args.gui_only and (not _models_ready() or args.train_only):
        X_train, X_test, y_train, y_test, feature_names, X_raw, df_raw = load_and_preprocess()
        train_all_models(X_train, X_test, y_train, y_test, feature_names, X_raw, df_raw)

    if not args.train_only:
        from gui import SmartAgriApp
        import tkinter as tk

        root = tk.Tk()
        SmartAgriApp(root)
        root.mainloop()


if __name__ == "__main__":
    main()
