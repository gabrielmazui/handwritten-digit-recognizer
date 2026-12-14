"""Drawing interface for a handwritten digit classifier."""

import tkinter as tk
from collections.abc import Callable
from tkinter import ttk

from PIL import Image, ImageDraw


CANVAS_SIZE = 320
BRUSH_SIZE = 22
BACKGROUND = "#0c131e"
PANEL = "#151f2e"
INK = "#f4f7ff"
MUTED = "#a9b8cc"
ACCENT = "#8ce5c4"


def prepare_digit(drawing: Image.Image) -> Image.Image | None:
    """Crop the ink, fit it inside 20 × 20, and center it on a 28 × 28 image."""
    bounds = drawing.getbbox()
    if bounds is None:
        return None

    ink = drawing.crop(bounds)
    scale = 20 / max(ink.size)
    size = (max(1, round(ink.width * scale)), max(1, round(ink.height * scale)))
    ink = ink.resize(size, Image.Resampling.LANCZOS)

    image = Image.new("L", (28, 28))
    image.paste(ink, ((28 - ink.width) // 2, (28 - ink.height) // 2))
    return image


class DigitApp:
    def __init__(self, root: tk.Tk, predict_digit: Callable[[Image.Image], int] | None):
        self.predict_digit = predict_digit
        self.last_point: tuple[int, int] | None = None
        self.drawing = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE))

        root.title("Digit Recognizer")
        root.configure(bg=BACKGROUND)
        root.resizable(False, False)

        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("Action.TButton", padding=(14, 8), background=ACCENT, foreground=BACKGROUND)
        style.map("Action.TButton", background=[("active", "#b1f2da")])
        style.configure("Clear.TButton", padding=(14, 8), background=PANEL, foreground=INK)
        style.map("Clear.TButton", background=[("active", "#27394e")])

        header = tk.Frame(root, bg=BACKGROUND)
        header.pack(fill="x", padx=24, pady=(20, 16))
        tk.Label(header, text="Digit Recognizer", font=("Segoe UI", 21, "bold"),
                 bg=BACKGROUND, fg=INK).pack(anchor="w")
        tk.Label(header, text="Draw a single digit from 0 to 9.", font=("Segoe UI", 11),
                 bg=BACKGROUND, fg=MUTED).pack(anchor="w", pady=(4, 0))

        body = tk.Frame(root, bg=BACKGROUND)
        body.pack(padx=24)
        self.canvas = tk.Canvas(body, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="#060b12",
                                highlightthickness=1, highlightbackground="#34455b", cursor="crosshair")
        self.canvas.pack(side="left")
        self.canvas.bind("<Button-1>", self.start_stroke)
        self.canvas.bind("<B1-Motion>", self.extend_stroke)
        self.canvas.bind("<ButtonRelease-1>", self.end_stroke)

        result_panel = tk.Frame(body, bg=PANEL, width=200, height=CANVAS_SIZE + 2)
        result_panel.pack(side="left", padx=(16, 0))
        result_panel.pack_propagate(False)
        tk.Label(result_panel, text="Prediction", font=("Segoe UI", 12, "bold"),
                 bg=PANEL, fg=MUTED).pack(pady=(26, 0))
        self.result = tk.StringVar(value="—")
        tk.Label(result_panel, textvariable=self.result, font=("Segoe UI", 68, "bold"),
                 bg=PANEL, fg=ACCENT).pack(pady=(10, 0))
        self.status = tk.StringVar()
        tk.Label(result_panel, textvariable=self.status, font=("Segoe UI", 10),
                 bg=PANEL, fg=MUTED, wraplength=172, justify="center").pack(padx=12)
        self.reset_result()

        controls = tk.Frame(root, bg=BACKGROUND)
        controls.pack(fill="x", padx=24, pady=(16, 22))
        ttk.Button(controls, text="Recognize", command=self.recognize,
                   style="Action.TButton").pack(side="left")
        ttk.Button(controls, text="Clear", command=self.clear,
                   style="Clear.TButton").pack(side="left", padx=(10, 0))

    def reset_result(self):
        self.result.set("—")
        self.status.set("Ready to recognize." if self.predict_digit else
                        "Model not connected yet.")

    def paint_line(self, start: tuple[int, int], end: tuple[int, int]):
        pen = ImageDraw.Draw(self.drawing)
        if start != end:
            self.canvas.create_line(*start, *end, width=BRUSH_SIZE, fill="white", capstyle="round")
            pen.line([start, end], fill=255, width=BRUSH_SIZE)

        x, y = end
        radius = BRUSH_SIZE // 2
        bounds = (x - radius, y - radius, x + radius, y + radius)
        self.canvas.create_oval(*bounds, fill="white", outline="")
        pen.ellipse(bounds, fill=255)

    def start_stroke(self, event):
        self.reset_result()
        self.last_point = (event.x, event.y)
        self.paint_line(self.last_point, self.last_point)

    def extend_stroke(self, event):
        point = (event.x, event.y)
        if self.last_point is not None:
            self.paint_line(self.last_point, point)
        self.last_point = point

    def end_stroke(self, _event):
        self.last_point = None

    def clear(self):
        self.canvas.delete("all")
        self.drawing.paste(0, (0, 0, CANVAS_SIZE, CANVAS_SIZE))
        self.last_point = None
        self.reset_result()

    def recognize(self):
        image = prepare_digit(self.drawing)
        if image is None:
            self.status.set("Draw a digit first.")
            return

        if self.predict_digit is None:
            self.status.set("28 × 28 image ready. Connect the model's predict function.")
            return

        try:
            prediction = int(self.predict_digit(image))
            if not 0 <= prediction <= 9:
                raise ValueError("The prediction must be between 0 and 9.")
        except Exception as error:
            self.result.set("—")
            self.status.set(f"Prediction error: {error}")
            raise

        self.result.set(str(prediction))
        self.status.set("Digit predicted by the model.")


def main():
    try:
        from model import predict
    except ModuleNotFoundError as error:
        if error.name != "model":
            raise
        predict = None

    root = tk.Tk()
    DigitApp(root, predict)
    root.mainloop()


if __name__ == "__main__":
    main()
