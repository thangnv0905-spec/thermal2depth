"""Depth in metres -> picture for people: colours, scale bar with metres, number at the image centre.
Used by make_video.py and rooms_server.py, so the video and the RViz simulation look the same."""
import cv2
import numpy as np

NEAR, FAR = .5, 9.                  # metres of the darkest and of the brightest colour


def centre(z):
    """Metres at the image centre: median of 5 x 5 pixels, NaN where no depth is known."""
    h, w = z.shape
    p = np.asarray(z[h // 2 - 2:h // 2 + 3, w // 2 - 2:w // 2 + 3], np.float32)
    p = p[np.isfinite(p) & (p > 0)]
    return float(np.median(p)) if p.size else float("nan")


def colour(z):
    return cv2.applyColorMap((255 * np.clip((np.asarray(z, np.float32) - NEAR) / (FAR - NEAR), 0, 1)).astype(np.uint8), cv2.COLORMAP_INFERNO)


def annotate(img, metres=None):
    """Draw the scale bar, and the cross with its number if metres is given, on a coloured depth image of any size."""
    img = img.copy()
    h, w = img.shape[:2]
    k = w / 320
    font, th = cv2.FONT_HERSHEY_SIMPLEX, max(1, round(k))

    def put(s, x, y, size):
        cv2.putText(img, s, (round(x), round(y)), font, size * k, (0, 0, 0), th + 2, cv2.LINE_AA)
        cv2.putText(img, s, (round(x), round(y)), font, size * k, (255, 255, 255), th, cv2.LINE_AA)
    y0, y1, x0, x1 = round(h - 11 * k), round(h - 4 * k), round(30 * k), round(w - 34 * k)
    img[round(h - 27 * k):] = (img[round(h - 27 * k):] * .35).astype(np.uint8)
    img[y0:y1, x0:x1] = cv2.applyColorMap(np.linspace(0, 255, x1 - x0).astype(np.uint8)[None], cv2.COLORMAP_INFERNO)
    cv2.rectangle(img, (x0 - 1, y0 - 1), (x1, y1), (200, 200, 200), 1)
    for m in (NEAR, 3, 5, 7, FAR):
        x = x0 + (m - NEAR) / (FAR - NEAR) * (x1 - x0)
        cv2.line(img, (round(x), y0 - round(3 * k)), (round(x), y0), (230, 230, 230), th)
        put(f"{m:g} m", x - (13 if m == NEAR else 9) * k, h - 16 * k, .34)
    if metres is not None and np.isfinite(metres):
        c, r = (w // 2, h // 2), round(6 * k)
        for col, t in (((0, 0, 0), th + 2), ((255, 255, 255), th)):
            cv2.line(img, (c[0] - r, c[1]), (c[0] + r, c[1]), col, t, cv2.LINE_AA)
            cv2.line(img, (c[0], c[1] - r), (c[0], c[1] + r), col, t, cv2.LINE_AA)
        put(f"{metres:.2f} m", c[0] + 10 * k, c[1] - 7 * k, .55)
    return img
