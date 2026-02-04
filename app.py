from flask import Flask, render_template, request
import cv2
import numpy as np
import os
from PIL import Image
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

@app.route("/", methods=["GET", "POST"])
def index():
    data = None

    if request.method == "POST":
        file = request.files["image"]
        filename = file.filename

        original_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(original_path)

        image = cv2.imread(original_path)

        # --- JPEG (Lossy) ---
        jpeg_path = os.path.join(RESULT_FOLDER, "compressed.jpg")
        cv2.imwrite(jpeg_path, image, [int(cv2.IMWRITE_JPEG_QUALITY), 50])

        # --- PNG (Lossless) ---
        png_path = os.path.join(RESULT_FOLDER, "compressed.png")
        cv2.imwrite(png_path, image)

        # Load images for analysis
        original = image
        jpeg = cv2.imread(jpeg_path)
        png = cv2.imread(png_path) 

        # MSE & PSNR
        mse_jpeg = mean_squared_error(original, jpeg)
        psnr_jpeg = peak_signal_noise_ratio(original, jpeg)

        mse_png = mean_squared_error(original, png)
        psnr_png = peak_signal_noise_ratio(original, png)

        # File sizes
        size_original = os.path.getsize(original_path)
        size_jpeg = os.path.getsize(jpeg_path)
        size_png = os.path.getsize(png_path)

        data = {
            "original": original_path,
            "jpeg": jpeg_path,
            "png": png_path,
            "size_original": size_original,
            "size_jpeg": size_jpeg,
            "size_png": size_png,
            "mse_jpeg": mse_jpeg,
            "psnr_jpeg": psnr_jpeg,
            "mse_png": mse_png,
            "psnr_png": psnr_png
        }

    return render_template("index.html", data=data)

if __name__ == "__main__":
    app.run(debug=True)
