"""End-to-end tests of the web app, run without a browser."""

import ast
import io
import re

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from scipy.ndimage import gaussian_filter
from streamlit.testing.v1 import AppTest

from src import config
from src.decoder import decode
from src.detector import DETECTOR_PATH
from src.encoder import encode, load_image, to_png

APP = str(config.PROJECT_ROOT / "app" / "main.py")
PASSPHRASE = "app test passphrase"


def scene(shape=(512, 512)):
    """A smooth synthetic grayscale image with mild noise."""
    rng = np.random.default_rng(0)
    image = gaussian_filter(rng.normal(size=shape), 12)
    image = 120 + 45 * image / image.std() + rng.normal(scale=1.5, size=shape)
    return np.clip(np.round(image), 0, 255).astype(np.uint8)


def launch(key=None, data=None, name="image.png"):
    app = AppTest.from_file(APP, default_timeout=60).run()
    if key:
        app.file_uploader(key=key).upload(name, data, "image/png").run()
    assert not app.exception
    return app


def text(elements):
    return " ".join(element.value for element in elements)


def button(app, label):
    return next(item for item in app.button if item.label == label)


def hide(app, message, passphrase=PASSPHRASE, repeated=None):
    app.text_area[0].set_value(message)
    app.text_input[0].set_value(passphrase)
    app.text_input[1].set_value(passphrase if repeated is None else repeated)
    button(app, "Hide message").click().run()
    assert not app.exception
    return app


def recover(app, passphrase):
    app.text_input[-1].set_value(passphrase)
    button(app, "Recover message").click().run()
    assert not app.exception
    return app


def test_app_starts_without_errors():
    app = launch()
    assert [tab.label for tab in app.tabs] == ["Hide", "Recover", "Check"]
    assert not app.error


@pytest.mark.parametrize("image", [scene((128, 128)), np.dstack([scene((96, 96))] * 3)], ids=["gray", "colour"])
def test_hide_produces_a_decodable_png(image):
    app = hide(launch("cover", to_png(image)), "வணக்கம் from the app")
    assert "Message hidden" in text(app.success)
    png = app.session_state["hidden"]["png"]
    assert decode(load_image(io.BytesIO(png), stego=True), PASSPHRASE) == "வணக்கம் from the app"


@pytest.mark.parametrize("shape", [(20, 3000), (3000, 12), (8, 200), (200, 9, 3)])
def test_hide_works_for_thin_images(shape):
    image = np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)
    app = hide(launch("cover", to_png(image)), "thin")
    assert "Message hidden" in text(app.success) and not app.error


def test_hide_reports_problems():
    image = to_png(scene((64, 64)))
    assert "do not match" in text(hide(launch("cover", image), "hi", repeated="other").error)
    assert "must not be empty" in text(hide(launch("cover", image), "").error)
    assert "passphrase must not be empty" in text(hide(launch("cover", image), "hi", "").error)
    assert "this image holds" in text(hide(launch("cover", image), "a" * 5_000).error)
    assert "Cannot read" in text(launch("cover", b"not an image").error)


def test_old_result_disappears_when_the_image_changes():
    app = hide(launch("cover", to_png(scene((128, 128)))), "first image")
    app.file_uploader(key="cover").upload("other.png", to_png(scene((96, 96))), "image/png").run()
    assert not app.success and not app.exception


def test_recover_shows_the_message_or_one_generic_error():
    stego = to_png(encode(scene((128, 128)), "hello *there* <b>", PASSPHRASE))
    assert recover(launch("stego", stego), PASSPHRASE).code[0].value == "hello *there* <b>"
    for data, passphrase in ((stego, "wrong"), (to_png(scene((128, 128))), PASSPHRASE)):
        app = recover(launch("stego", data), passphrase)
        assert "No message recovered" in text(app.error) and not app.code
    assert "Choose an image" in text(recover(launch(), PASSPHRASE).error)


def test_renamed_jpeg_is_refused_for_recovery():
    buffer = io.BytesIO()
    Image.fromarray(scene((128, 128))).save(buffer, "JPEG")
    assert "lossless" in text(recover(launch("stego", buffer.getvalue()), PASSPHRASE).error)


@pytest.mark.skipif(not DETECTOR_PATH.is_file(), reason="detector not trained")
def test_check_flags_stego_and_states_its_limits():
    stego = encode(scene(), "a" * 10_000, PASSPHRASE)
    flagged = launch("check", to_png(stego))
    assert "Traces of LSB embedding found" in text(flagged.error)
    assert "does not prove" in text(flagged.markdown)
    estimate = int(flagged.metric[0].value.split()[1].replace(",", ""))
    assert estimate == pytest.approx(10_048, rel=0.1)
    notes = text(flagged.markdown)
    assert "vote for hidden data" in notes and "clean test images scored this high" in notes
    clean = launch("check", to_png(scene()))
    assert not clean.error and "No traces" in text(clean.info)
    assert "test images with hidden data scored this low" in text(clean.markdown)


def test_small_messages_dominate_the_misses():
    """The app says almost every missed test image held 655 bytes or less (0.02 bpp)."""
    scores = pd.read_csv(config.RESULTS_DIR / "detection_test.csv.gz").query(
        "model == 'Random Forest' and features == 'all' and trained_on == 'replacement' "
        "and train_rate == 0 and method == 'replacement'"
    )
    missed = scores[scores["score"] <= 0]
    assert (missed["rate"] <= 0.02).mean() > 0.95


@pytest.mark.skipif(not DETECTOR_PATH.is_file(), reason="detector not trained")
def test_check_refuses_unsupported_images():
    assert "Only grayscale" in text(launch("check", to_png(np.dstack([scene()] * 3))).error)
    assert "too small" in text(launch("check", to_png(scene((32, 32)))).error)
    assert "only on 512" in text(launch("check", to_png(scene((256, 256)))).markdown)
    dark = scene()
    dark[:128] = 0
    assert "26% of its pixels are pure black or white" in text(launch("check", to_png(dark)).markdown)


def test_displayed_performance_matches_the_test_results():
    source = (config.PROJECT_ROOT / "app" / "main.py").read_text(encoding="utf-8")
    shown_false_alarms = float(re.search(r"FALSE_ALARM_RATE = ([\d.]+)", source)[1])
    shown = ast.literal_eval(re.search(r"DETECTION_RATES = (\{.*\})", source)[1])
    scores = pd.read_csv(config.RESULTS_DIR / "detection_test.csv.gz")
    rows = scores.query(
        "model == 'Random Forest' and features == 'all' and trained_on == 'replacement' and train_rate == 0"
    )
    flagged = (rows["score"] > 0).groupby([rows["method"], rows["rate"]]).mean()
    assert shown_false_alarms == pytest.approx(flagged["none", 0.0])
    assert all(share == pytest.approx(flagged["replacement", rate]) for rate, share in shown.items())
    matching = ast.literal_eval(re.search(r"MATCHING_RATES = (\{.*\})", source)[1])
    inventory = pd.read_csv(config.INVENTORY_CSV)
    saturated = set(inventory.loc[inventory["frac_black"] + inventory["frac_white"] >= 0.01, "image_id"])
    covers = rows[rows["label"] == 0]
    marked = covers["image_id"].isin(saturated)
    shown = re.search(r"SATURATED_FALSE_ALARMS, OTHER_FALSE_ALARMS = (\d+) / (\d+), (\d+) / (\d+)", source)
    numbers = [int(value) for value in shown.groups()]
    assert numbers == [(covers[marked]["score"] > 0).sum(), marked.sum(),
                       (covers[~marked]["score"] > 0).sum(), (~marked).sum()]
    assert all(share == pytest.approx(flagged["matching", rate]) for rate, share in matching.items())
