from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image
from streamlit_drawable_canvas import st_canvas

from model import Net


MODEL_PATH = Path("mnist_model.pth")


@st.cache_resource
def load_model():
    net = Net()
    state_dict = torch.load(MODEL_PATH, map_location="cpu")
    net.load_state_dict(state_dict)
    net.eval()
    return net


def prepare_image(image_data):
    image = Image.fromarray(image_data.astype("uint8")).convert("L")
    pixels = np.array(image)
    digit_pixels = np.argwhere(pixels > 10)

    if digit_pixels.size == 0:
        return torch.zeros((1, 28 * 28), dtype=torch.float32)

    y_min, x_min = digit_pixels.min(axis=0)
    y_max, x_max = digit_pixels.max(axis=0)
    cropped = image.crop((x_min, y_min, x_max + 1, y_max + 1))

    width, height = cropped.size
    scale = 20 / max(width, height)
    new_size = (
        max(1, int(round(width * scale))),
        max(1, int(round(height * scale))),
    )
    resized = cropped.resize(new_size, Image.Resampling.LANCZOS)

    centered = Image.new("L", (28, 28), 0)
    offset = ((28 - new_size[0]) // 2, (28 - new_size[1]) // 2)
    centered.paste(resized, offset)

    pixels = np.array(centered).astype("float32") / 255.0
    return torch.from_numpy(pixels).view(1, 28 * 28)


st.set_page_config(page_title="MNIST Digit Classifier")
st.title("MNIST Digit Classifier")

if not MODEL_PATH.exists():
    st.error("Model file not found. Run `python train.py` first.")
    st.stop()

net = load_model()

canvas = st_canvas(
    fill_color="rgba(255, 255, 255, 0)",
    stroke_width=18,
    stroke_color="#FFFFFF",
    background_color="#000000",
    width=280,
    height=280,
    drawing_mode="freedraw",
    key="digit_canvas",
)

if canvas.image_data is not None:
    input_tensor = prepare_image(canvas.image_data)

    if torch.max(input_tensor).item() > 0.02:
        with torch.no_grad():
            output = net(input_tensor)
            probabilities = torch.exp(output)
            prediction = int(torch.argmax(probabilities, dim=1).item())
            confidence = float(torch.max(probabilities).item())

        st.metric("Prediction", prediction)
        st.progress(confidence)
        st.caption(f"Confidence: {confidence:.2%}")
    else:
        st.info("Draw a digit in the box.")
