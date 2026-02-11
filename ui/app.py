import tkinter as tk
from tkinter import ttk, messagebox
import subprocess
import threading
import os
import sys

APP_TITLE = "Mask Detection Pro"

# Get project root directory (mask_detection_pro)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("520x360")
        self.configure(bg="#0f172a")

        style = ttk.Style(self)
        style.theme_use('clam')
        style.configure("TButton", padding=10, font=("Segoe UI", 11, "bold"))
        style.configure("TLabel", background="#0f172a", foreground="white", font=("Segoe UI", 12))
        style.configure("Title.TLabel", font=("Segoe UI", 18, "bold"))

        container = ttk.Frame(self, padding=20)
        container.pack(expand=True, fill="both")

        title = ttk.Label(container, text="😷 Mask Detection Pro", style="Title.TLabel")
        title.pack(pady=(10, 20))

        desc = ttk.Label(container, text="Real-time face mask detection using AI + Webcam")
        desc.pack(pady=(0, 20))

        self.train_btn = ttk.Button(container, text="Train Model", command=self.train_model)
        self.train_btn.pack(pady=10)

        self.start_btn = ttk.Button(container, text="Start Detection", command=self.start_detection)
        self.start_btn.pack(pady=10)

        info = ttk.Label(
            container,
            text="Tip: Train once, then Start Detection.\nPress 'Q' to close webcam."
        )
        info.pack(pady=20)

    def run_cmd(self, cmd):
        try:
            subprocess.Popen(cmd, shell=True, cwd=BASE_DIR)
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def start_detection(self):
        cmd = f'python "{os.path.join(BASE_DIR, "detect_mask.py")}"'
        threading.Thread(target=self.run_cmd, args=(cmd,), daemon=True).start()

    def train_model(self):
        cmd = f'python "{os.path.join(BASE_DIR, "train.py")}"'
        threading.Thread(target=self.run_cmd, args=(cmd,), daemon=True).start()

if __name__ == "__main__":
    app = App()
    app.mainloop()
