"""StegoLab web app: hide, recover and check for hidden messages.

Run from the project root::

    streamlit run app/main.py

Images and passphrases are processed on this computer and are not saved.
"""

import sys
from pathlib import Path

import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.decoder import decode
from src.detector import DETECTOR_PATH, load_detector
from src.encoder import encode, load_image, max_message_bytes, to_png
from src.errors import StegoLabError
from src.feature_extraction import weighted_stego_rate
from src.image_metrics import compare

COVER_TYPES = ["png", "bmp", "pgm", "ppm", "jpg", "jpeg"]
STEGO_TYPES = ["png", "bmp", "pgm", "ppm"]
MAX_PIXELS = 25_000_000  # keeps memory use and waiting time reasonable

# Test-set results of the saved detector (notebook 04); checked by tests/test_app.py.
FALSE_ALARM_RATE = 0.0525
DETECTION_RATES = {0.01: 0.3275, 0.02: 0.715, 0.05: 0.9875, 0.1: 1.0}
MATCHING_RATES = {0.1: 0.12, 0.4: 0.1325, 1.0: 0.18}  # share detected by embedding rate


def read_upload(upload, *, stego: bool) -> np.ndarray | None:
    """Load an uploaded image, or explain on the page why it cannot be used."""
    try:
        pixels = load_image(upload, stego=stego)
    except StegoLabError as error:
        st.error(str(error))
        return None
    height, width = pixels.shape[:2]
    if height * width > MAX_PIXELS:
        st.error(f"This image has {height * width / 1e6:.0f} megapixels. The limit is {MAX_PIXELS / 1e6:.0f}.")
        return None
    return pixels


def hide_tab() -> None:
    upload = st.file_uploader("Cover image", COVER_TYPES, key="cover")
    if upload is None:
        st.session_state.pop("hidden", None)
        return
    cover = read_upload(upload, stego=False)
    if cover is None:
        return
    capacity = max_message_bytes(cover)
    st.caption(f"{cover.shape[1]} × {cover.shape[0]} pixels. Holds up to {capacity:,} bytes of text.")

    with st.form("hide"):
        message = st.text_area("Message", height=120)
        passphrase = st.text_input("Passphrase", type="password", help="Use several words. It cannot be recovered.")
        repeated = st.text_input("Repeat passphrase", type="password")
        submitted = st.form_submit_button("Hide message", type="primary")

    if submitted:
        st.session_state.pop("hidden", None)
        if passphrase != repeated:
            st.error("The passphrases do not match.")
        else:
            try:
                with st.spinner("Encrypting and hiding the message"):
                    stego = encode(cover, message, passphrase)
                    st.session_state["hidden"] = {
                        "file_id": upload.file_id,
                        "stego": stego,
                        "png": to_png(stego),
                        "metrics": compare(cover, stego),
                        "bytes": len(message.encode("utf-8")),
                    }
            except (StegoLabError, ValueError) as error:
                st.error(str(error))

    result = st.session_state.get("hidden")
    if result is None or result["file_id"] != upload.file_id:  # ignore results for another image
        return
    st.success(f"Message hidden, using {result['bytes']:,} of {capacity:,} bytes.")
    st.download_button(
        "Download stego image (PNG)", result["png"], file_name="stego.png", mime="image/png", on_click="ignore"
    )
    left, right = st.columns(2)
    left.image(cover, caption="Original", width="stretch")
    right.image(result["stego"], caption="With hidden message", width="stretch")
    metrics = result["metrics"]
    for column, (name, value) in zip(
        st.columns(3),
        {
            "Pixel values changed": f"{metrics['changed']:.2%}",
            "PSNR": f"{metrics['psnr']:.1f} dB",
            "SSIM": f"{metrics['ssim']:.5f}",
        }.items(),
    ):
        column.metric(name, value)
    st.warning(
        "Send the PNG as a file. Resizing, editing or converting it destroys the message, and many "
        "messaging apps do this automatically. Keep the original image private: comparing the two "
        "reveals the changes."
    )


def recover_tab() -> None:
    upload = st.file_uploader("Stego image", STEGO_TYPES, key="stego")
    with st.form("recover"):
        passphrase = st.text_input("Passphrase", type="password")
        submitted = st.form_submit_button("Recover message", type="primary")
    if not submitted:
        return
    if upload is None:
        st.error("Choose an image first.")
        return
    pixels = read_upload(upload, stego=True)
    if pixels is None:
        return
    try:
        with st.spinner("Recovering the message"):
            message = decode(pixels, passphrase)
    except (StegoLabError, ValueError) as error:
        st.error(str(error))
        return
    st.success("Message recovered. Its contents have not been altered.")
    st.code(message, language=None, wrap_lines=True)


@st.cache_resource
def get_detector(modified: float):
    """Load the saved detector once; ``modified`` reloads it after retraining."""
    return load_detector()


def check_tab() -> None:
    if not DETECTOR_PATH.is_file():
        st.info("The detector has not been trained yet. Follow the Detection steps in README.md.")
        return
    upload = st.file_uploader("Grayscale image to check", STEGO_TYPES, key="check")
    if upload is not None:
        pixels = read_upload(upload, stego=True)
        if pixels is not None:
            show_check(pixels)

    st.subheader("How far to trust this")
    st.markdown(
        f"""
- **It only looks for LSB replacement**, the method this app uses. In tests it caught only {MATCHING_RATES[0.1]:.0%} to {MATCHING_RATES[1.0]:.0%} of images using the closely related LSB matching. Other methods were not tested.
- **A clean result does not prove an image is clean.** Small messages are often missed.
- **It raises false alarms.** It wrongly flagged {FALSE_ALARM_RATE:.1%} of unmodified test images.
- **It was trained on one photo collection** (BOSSBase, 512 × 512 grayscale). Expect less reliable results on other images.
"""
    )
    st.caption("Share of test images with hidden data that were detected:")
    st.table(
        {
            "Hidden data in a 512 × 512 image": [
                f"{max(0, round(rate * 512 * 512 / 8)):,} bytes ({rate} bits per pixel)" for rate in DETECTION_RATES
            ],
            "Detected": [f"{share:.0%}" for share in DETECTION_RATES.values()],
        }
    )


def show_check(pixels: np.ndarray) -> None:
    if pixels.ndim != 2:
        st.error("Only grayscale images can be checked. The detector was not trained on colour images.")
        return
    if min(pixels.shape) < 64:
        st.error("The image is too small to check reliably. Use at least 64 × 64 pixels.")
        return
    with st.spinner("Analysing pixel statistics"):
        flagged = get_detector(DETECTOR_PATH.stat().st_mtime).score_image(pixels) > 0
        rate = float(np.clip(weighted_stego_rate(pixels), 0, 1))
    if pixels.shape != config.IMAGE_SHAPE:
        st.warning(f"This image is {pixels.shape[1]} × {pixels.shape[0]}. The detector was tested only on 512 × 512 images.")
    image, verdict = st.columns([1, 2])
    image.image(pixels, width="stretch")
    with verdict:
        if flagged:
            st.error("**Traces of LSB embedding found.** This could be a false alarm.", icon=":material/flag:")
            st.metric("Estimated hidden data", f"about {rate * pixels.size / 8:,.0f} bytes")
            st.caption(f"A rough estimate, including encryption data. It is often wrong by a quarter or more when little is hidden.")
        else:
            st.info("**No traces of LSB embedding found.** The image could still contain hidden data.", icon=":material/search:")


st.set_page_config(page_title="StegoLab", page_icon=":material/image_search:")
st.title("StegoLab")
st.write("Hide an encrypted message in an image, recover it, or check an image for traces of hidden data.")
for tab, content in zip(st.tabs(["Hide", "Recover", "Check"]), (hide_tab, recover_tab, check_tab)):
    with tab:
        content()
