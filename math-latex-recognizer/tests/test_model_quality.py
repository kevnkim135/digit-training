"""End-to-end checks with the real trained model: drawing -> preprocessing -> CNN.

HASYv2 ships only PNGs (no pen strokes), so the stroke and large-image paths
can't be measured on the test split; these synthetic drawings guard them.
"""

import pytest
from PIL import Image, ImageDraw

from latex_recognizer.preprocessing import preprocess_image, render_strokes

from .shapes import SHAPES


@pytest.mark.parametrize("latex", list(SHAPES))
def test_canvas_strokes_are_recognised(classifier, latex):
    probs = classifier.predict(render_strokes(SHAPES[latex]))
    assert classifier.classes[int(probs.argmax())].latex == latex


@pytest.mark.parametrize(
    "size,width,inverted",
    [
        (320, 7, False),  # canvas-sized
        (1600, 2, False),  # thin pen line in a large screenshot
        (800, 30, False),  # thick marker
        (4000, 10, False),  # huge photo
        (400, 10, True),  # white-on-black
    ],
)
@pytest.mark.parametrize("latex", list(SHAPES))
def test_images_are_recognised(classifier, latex, size, width, inverted):
    k = size / 320
    bg, ink = (0, 255) if inverted else (255, 0)
    img = Image.new("L", (size, size), bg)
    draw = ImageDraw.Draw(img)
    for stroke in SHAPES[latex]:
        draw.line([(x * k, y * k) for x, y in stroke], fill=ink, width=width, joint="curve")
    probs = classifier.predict(preprocess_image(img))
    assert classifier.classes[int(probs.argmax())].latex == latex
