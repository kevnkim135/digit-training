"""Synthetic pen strokes for a few symbols, in canvas-like pixel coordinates."""

import math


def arc(cx, cy, rx, ry, start_deg, end_deg, n=40):
    return [
        (cx + rx * math.cos(math.radians(start_deg + (end_deg - start_deg) * i / n)),
         cy + ry * math.sin(math.radians(start_deg + (end_deg - start_deg) * i / n)))
        for i in range(n + 1)
    ]


SHAPES = {
    # "∈": open-right C with a middle bar
    r"\in": [arc(170, 160, 110, 120, -90, -270), [(60, 160), (230, 160)]],
    # "∪": U shape
    r"\cup": [[(60, 40), (60, 170)] + arc(160, 170, 100, 110, 180, 0)[1:-1] + [(260, 170), (260, 40)]],
    # "∀": upside-down A
    r"\forall": [[(40, 30), (160, 290), (280, 30)], [(90, 140), (230, 140)]],
    # "∑": sigma
    r"\sum": [[(260, 30), (50, 30), (170, 160), (50, 290), (260, 290)]],
    # "⇒": double arrow
    r"\Rightarrow": [[(30, 130), (250, 130)], [(30, 190), (250, 190)], [(200, 70), (290, 160), (200, 250)]],
    # "∞": figure eight on its side
    r"\infty": [arc(100, 160, 70, 50, 0, 360, n=60) + arc(240, 160, 70, 50, 180, -180, n=60)],
}
