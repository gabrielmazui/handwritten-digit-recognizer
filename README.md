# Handwritten Digit Recognizer

A Python desktop app that recognizes a single handwritten digit from 0 to 9. Draw a digit with the mouse and click **Recognize**. The app crops and centers the drawing on a 28 × 28 grayscale image before passing it to a small convolutional neural network.

The model was trained for one epoch on MNIST and correctly classified **9,655 out of 10,000 images (96.55%)** on the official test split. This result is for MNIST images. Mouse-drawn digits can look different, and the app sometimes confuses 1 and 7.

## Run locally

Windows PowerShell, from the repository directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\app.py
```

The app uses the included `digit_cnn.pt` weights. To train again, run `.\.venv\Scripts\python.exe .\model.py`. It downloads MNIST into `data/` on the first run and saves the new weights to `digit_cnn.pt`.

- `model.py` defines, trains, and runs the PyTorch CNN.
- `app.py` provides the Tkinter drawing interface and image preprocessing.

Dataset: [MNIST via Torchvision](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.MNIST.html).
