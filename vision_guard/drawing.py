"""OpenCV overlays for the live window and evidence snapshots."""

import cv2

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, RED, BLUE = (0, 255, 0), (0, 0, 255), (255, 200, 0)
BLACK, WHITE, YELLOW = (0, 0, 0), (255, 255, 255), (0, 200, 255)


def text(image, label, origin, color, scale=0.5, background=None):
    """Draw ``label`` with an optional filled background. ``origin`` is bottom-left."""
    x, y = origin
    if background is not None:
        (width, height), _ = cv2.getTextSize(label, FONT, scale, 2)
        cv2.rectangle(image, (x - 2, y - height - 6), (x + width + 2, y + 4), background, -1)
    cv2.putText(image, label, origin, FONT, scale, color, 2)


def box(image, xyxy, color, label, text_color=BLACK):
    x1, y1, x2, y2 = map(int, xyxy)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
    text(image, label, (x1 + 2, y1 - 4), text_color, background=color)
