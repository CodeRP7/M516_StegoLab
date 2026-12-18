"""StegoLab web app: hide, recover and check for hidden messages.

Run from the project root::

    streamlit run app/main.py

Images and passphrases are processed on this computer and are not saved.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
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
STYLE = Path(__file__).with_name("style.css")
MIDNIGHT, MIST = (13, 27, 54), (232, 237, 244)
CROP = 96  # side of the enlarged area in the bit view
MAX_PIXELS = 25_000_000  # keeps memory use and waiting time reasonable

# Test-set results of the saved detector (notebook 04); checked by tests/test_app.py.
FALSE_ALARM_RATE = 0.0525
DETECTION_RATES = {0.01: 0.3275, 0.02: 0.715, 0.05: 0.9875, 0.1: 1.0}
MATCHING_RATES = {0.1: 0.12, 0.4: 0.1325, 1.0: 0.18}  # share detected by embedding rate
# False alarms on test covers with at least 1% pure black or white pixels, and on the rest.
SATURATED_FALSE_ALARMS, OTHER_FALSE_ALARMS = 7 / 55, 14 / 345
TEST_SCORES = config.RESULTS_DIR / "detection_test.csv.gz"


def read_upload(upload, *, stego: bool) -> np.ndarray | None:
    """Load an uploaded image, or explain on the page why it cannot be used."""
    try:
        pixels = load_image(upload, stego=stego)
    except StegoLabError as error:
        st.error(str(error), icon=":material/error:")
        return None
    height, width = pixels.shape[:2]
    if height * width > MAX_PIXELS:
        st.error(f"This image has {height * width / 1e6:.0f} megapixels. The limit is {MAX_PIXELS / 1e6:.0f}.", icon=":material/error:")
        return None
    return pixels


# --- Visuals -------------------------------------------------------------------
def show_masthead() -> None:
    """Draw the name with each letter above its bits; the last row is the LSB."""
    name = "StegoLab"
    cells = [f'<span class="letter">{letter}</span>' for letter in name]
    for position in range(8):
        style = "bit last" if position == 7 else "bit"
        cells += [f'<span class="{style}" aria-hidden="true">{format(ord(letter), "08b")[position]}</span>' for letter in name]
    st.html(
        f"""<header class="masthead"><h1 class="wordmark" aria-label="{name}">{"".join(cells)}</h1>
        <div class="intro"><p>Hide an encrypted message in the last bit of an image's pixels,
        read it back, or look for one.</p>
        <p>The highlighted row holds the last bit of each letter. That is the only bit StegoLab changes in a pixel.</p>
        </div></header>"""
    )


def show_pixel_example() -> None:
    """Show that flipping the last bit of a pixel value cannot be seen."""
    halves = "".join(
        f'<div><div class="shade" style="background: rgb({value},{value},{value})"></div>'
        f'<div class="value"><strong>{value}</strong>{value >> 1:07b}<b>{value & 1}</b></div></div>'
        for value in (150, 151)
    )
    st.html(
        f"""<section class="pixel"><h3>These two grays differ by a single bit</h3>
        <div class="pair">{halves}</div>
        <p>Changing the last bit moves a pixel by one step out of 255. Your message is encrypted,
        then spread over pixels that only your passphrase can locate.</p></section>"""
    )


def two_tone(mask: np.ndarray) -> np.ndarray:
    """Colour a true/false map midnight navy on mist."""
    return np.where(mask[..., None], MIDNIGHT, MIST).astype(np.uint8)


def change_map(cover: np.ndarray, stego: np.ndarray) -> tuple[np.ndarray, int]:
    """Mark every square block containing a changed pixel; also return the block side."""
    changed = cover != stego
    if changed.ndim == 3:
        changed = changed.any(axis=2)
    side = max(1, round(max(changed.shape) / 128))
    # Pad to whole blocks, so thin images and the last rows and columns are included.
    changed = np.pad(changed, [(0, -length % side) for length in changed.shape])
    height, width = changed.shape
    blocks = changed.reshape(height // side, side, width // side, side).any(axis=(1, 3))
    return two_tone(np.kron(blocks, np.ones((6, 6), bool))), side


def last_bits(pixels: np.ndarray) -> np.ndarray:
    """Enlarge the LSBs of the centre of a grayscale image."""
    top, left = (max(0, (length - CROP) // 2) for length in pixels.shape)
    crop = pixels[top : top + CROP, left : left + CROP] & 1
    return two_tone(np.kron(crop, np.ones((6, 6), np.uint8)) == 1)


# --- Hide --------------------------------------------------------------------------
def hide_tab() -> None:
    controls, workspace = st.columns([5, 7], gap="large")
    with controls:
        upload = st.file_uploader("Cover image", COVER_TYPES, key="cover")
        cover = read_upload(upload, stego=False) if upload else None
        if cover is None:
            st.session_state.pop("hidden", None)
        else:
            hide_form(upload.file_id, cover)
    with workspace:
        result = st.session_state.get("hidden")
        if cover is None:
            show_pixel_example()
        elif result is None or result["file_id"] != upload.file_id:  # ignore another image's result
            st.image(cover, caption="Your cover image", width="stretch")
        else:
            show_hidden(cover, result)


def hide_form(file_id: str, cover: np.ndarray) -> None:
    capacity = max_message_bytes(cover)
    st.caption(f"{cover.shape[1]} × {cover.shape[0]} pixels, room for {capacity:,} bytes of text")
    with st.form("hide"):
        message = st.text_area("Message", height=150)
        passphrase = st.text_input("Passphrase", type="password", help="Use several words. It cannot be recovered.")
        repeated = st.text_input("Repeat passphrase", type="password")
        submitted = st.form_submit_button("Hide message", type="primary")
    if not submitted:
        return
    st.session_state.pop("hidden", None)
    if passphrase != repeated:
        st.error("The passphrases do not match.", icon=":material/error:")
        return
    try:
        with st.spinner("Encrypting and hiding the message"):
            stego = encode(cover, message, passphrase)
            st.session_state["hidden"] = {
                "file_id": file_id,
                "stego": stego,
                "png": to_png(stego),
                "metrics": compare(cover, stego),
                "bytes": len(message.encode("utf-8")),
                "capacity": capacity,
            }
    except (StegoLabError, ValueError) as error:
        st.error(str(error), icon=":material/error:")


def show_hidden(cover: np.ndarray, result: dict) -> None:
    st.success(f"Message hidden, using {result['bytes']:,} of {result['capacity']:,} bytes.")
    marks, side = change_map(cover, result["stego"])
    left, right = st.columns(2)
    left.image(result["stego"], caption="Image with your message", width="stretch")
    right.image(marks, caption=f"Where it changed. Each mark is a {side} × {side} pixel block. The dashes at the top hold the random salt.", width="stretch")
    st.download_button(
        "Download image (PNG)", result["png"], file_name="stego.png", mime="image/png",
        on_click="ignore", type="primary",
    )
    metrics = result["metrics"]
    for column, (name, value) in zip(
        st.columns(3),
        {
            "Pixel values changed": f"{metrics['changed']:.2%}",
            "PSNR": f"{metrics['psnr']:.1f} dB",
            "SSIM": "n/a (too small)" if np.isnan(metrics["ssim"]) else f"{metrics['ssim']:.5f}",
        }.items(),
    ):
        column.metric(name, value)
    st.warning(
        "Send the PNG as a file. Resizing, editing or converting it destroys the message, and many "
        "messaging apps do this automatically. Keep the original image private: comparing the two "
        "reveals the changes."
    )


# --- Recover -------------------------------------------------------------------------
def recover_tab() -> None:
    controls, workspace = st.columns([5, 7], gap="large")
    with controls:
        upload = st.file_uploader("Image with a hidden message", STEGO_TYPES, key="stego")
        with st.form("recover"):
            passphrase = st.text_input("Passphrase", type="password")
            submitted = st.form_submit_button("Recover message", type="primary")
        pixels = read_upload(upload, stego=True) if upload else None
        if submitted and upload is None:
            st.error("Choose an image first.", icon=":material/error:")
        message = None
        if submitted and pixels is not None:
            try:
                with st.spinner("Recovering the message"):
                    message = decode(pixels, passphrase)
            except (StegoLabError, ValueError) as error:
                st.error(str(error), icon=":material/error:")
    with workspace:
        if message is not None:
            st.success("Message recovered. Its contents have not been altered.")
            st.code(message, language=None, wrap_lines=True)
        elif pixels is not None:
            st.image(pixels, caption="Enter the passphrase to read its message", width="stretch")
        else:
            st.subheader("What you need")
            st.markdown(
                "- The original PNG, BMP, PGM or PPM file. A screenshot, or a copy that was resized or saved "
                "as JPEG, will not work.\n"
                "- The exact passphrase used to hide the message. It cannot be reset."
            )


# --- Check ---------------------------------------------------------------------------
@st.cache_resource
def get_detector(modified: float):
    """Load the saved detector once; ``modified`` reloads it after retraining."""
    return load_detector()


@st.cache_data
def test_scores() -> dict[str, np.ndarray] | None:
    """Scores the saved detector gave the test images, for comparison."""
    if not TEST_SCORES.is_file():
        return None
    rows = pd.read_csv(TEST_SCORES).query(
        "model == 'Random Forest' and features == 'all' and trained_on == 'replacement' "
        "and train_rate == 0 and method != 'matching'"
    )
    return {"clean": rows.loc[rows["label"] == 0, "score"].to_numpy(),
            "hidden": rows.loc[rows["label"] == 1, "score"].to_numpy()}


def check_tab() -> None:
    if not DETECTOR_PATH.is_file():
        st.info("The detector has not been trained yet. Follow the README section on reproducing the experiments.")
        return
    controls, workspace = st.columns([5, 7], gap="large")
    with controls:
        upload = st.file_uploader("Grayscale image to check", STEGO_TYPES, key="check")
        pixels = read_upload(upload, stego=True) if upload else None
        if pixels is not None and can_check(pixels):
            show_verdict(pixels)
        else:
            pixels = None
    with workspace:
        if pixels is not None:
            left, right = st.columns(2)
            left.image(pixels, caption="The image", width="stretch")
            right.image(last_bits(pixels), caption="Last bits of its centre, enlarged", width="stretch")
        show_reliability()


def can_check(pixels: np.ndarray) -> bool:
    if pixels.ndim != 2:
        st.error(
            "Only grayscale images can be checked. The detector was not trained on colour images.",
            icon=":material/error:",
        )
        return False
    if min(pixels.shape) < 64:
        st.error("The image is too small to check reliably. Use at least 64 × 64 pixels.", icon=":material/error:")
        return False
    return True


def show_verdict(pixels: np.ndarray) -> None:
    with st.spinner("Analysing pixel statistics"):
        detector = get_detector(DETECTOR_PATH.stat().st_mtime)
        score = detector.score_image(pixels)
        flagged = score > 0
        rate = float(np.clip(weighted_stego_rate(pixels), 0, 1))
    if flagged:
        st.error("**Traces of LSB embedding found.** This could be a false alarm.", icon=":material/flag:")
        st.metric("Estimated hidden data", f"about {rate * pixels.size / 8:,.0f} bytes")
        st.caption("A rough estimate, including encryption data. It is often wrong by a quarter or more when little is hidden.")
    else:
        st.info("**No traces of LSB embedding found.** The image could still contain hidden data.", icon=":material/search:")
    show_image_notes(pixels, score, flagged, detector.model_name)


def vote_text(vote: float) -> str:
    """Format a vote without rounding a near-certain one up to 100% or down to 0%."""
    if vote > 0.99:
        return "over 99%"
    if vote < 0.01:
        return "under 1%"
    return f"{vote:.0%}"


def show_image_notes(pixels: np.ndarray, score: float, flagged: bool, model_name: str) -> None:
    """Explain how much weight this particular result deserves."""
    notes = []
    reference = test_scores() if model_name == "Random Forest" else None
    if reference is not None:
        trees = get_detector(DETECTOR_PATH.stat().st_mtime).pipeline[-1].n_estimators
        notes.append(
            f"**The model's vote for hidden data is {vote_text(score + 0.5)}.** It flags images above 50%. "
            f"This is the average vote of its {trees} decision trees, not the chance that data is hidden."
        )
        tolerance = 1e-6  # saved scores are rounded
        if flagged:
            higher = int((reference["clean"] >= score - tolerance).sum())
            count = "None" if higher == 0 else f"{higher}"
            notes.append(
                f"**{count} of the {len(reference['clean'])} clean test images scored this high.** "
                + ("A false alarm this strong was not seen in testing." if higher == 0
                   else "The fewer there are, the less likely this is a false alarm.")
            )
        else:
            lower = int((reference["hidden"] <= score + tolerance).sum())
            notes.append(
                f"**{lower:,} of the {len(reference['hidden']):,} test images with hidden data scored this low.** "
                "Almost all of them held 655 bytes or less."
            )
    saturated = float(np.mean((pixels == 0) | (pixels == 255)))
    if saturated >= 0.01:
        notes.append(
            f"**{saturated:.0%} of its pixels are pure black or white.** In testing, such images were wrongly "
            f"flagged {SATURATED_FALSE_ALARMS:.0%} of the time, against {OTHER_FALSE_ALARMS:.0%} for others."
        )
    if pixels.shape != config.IMAGE_SHAPE:
        notes.append(
            f"**It is {pixels.shape[1]} × {pixels.shape[0]} pixels.** The detector was tested only on 512 × 512 images."
        )
    st.subheader("About this image")
    st.markdown("\n".join(f"- {note}" for note in notes))


def show_reliability() -> None:
    st.subheader("How far to trust a result")
    st.markdown(
        f"""
- **It only looks for LSB replacement**, the method this app uses. In tests it caught only {MATCHING_RATES[0.1]:.0%} to {MATCHING_RATES[1.0]:.0%} of images using the closely related LSB matching. Other methods were not tested.
- **A clean result does not prove an image is clean.** Small messages are often missed.
- **It raises false alarms.** It wrongly flagged {FALSE_ALARM_RATE:.1%} of unmodified test images.
- **It was trained on 1,200 photos from one collection** (BOSSBase, 512 × 512 grayscale). Expect less reliable results on other images.
"""
    )
    rows = "".join(
        f'<span>{round(rate * 512 * 512 / 8):,} bytes</span>'
        f'<div class="track"><div class="bar" style="width: {share:.1%}"></div></div>'
        f'<span class="share">{share:.0%}</span>'
        for rate, share in DETECTION_RATES.items()
    )
    st.markdown("**Test images caught, by amount of hidden data** (512 × 512 pixels)")
    st.html(f'<div class="rates">{rows}</div>')


st.set_page_config(page_title="StegoLab", page_icon=":material/image_search:", layout="wide")
st.html(STYLE)
show_masthead()
for tab, content in zip(st.tabs(["Hide", "Recover", "Check"]), (hide_tab, recover_tab, check_tab)):
    with tab:
        content()
