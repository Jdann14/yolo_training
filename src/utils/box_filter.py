"""Shared post-processing box filter for inference scripts."""


def filter_box(xyxy, img_w, img_h, min_box=20, max_box_frac=0.6, max_aspect=4.0):
    """Return True if the box passes post-processing filters."""
    x1, y1, x2, y2 = xyxy
    bw = x2 - x1
    bh = y2 - y1

    if bw < min_box or bh < min_box:
        return False
    if bw > img_w * max_box_frac or bh > img_h * max_box_frac:
        return False
    aspect = bw / bh if bh > 0 else 999
    if aspect > max_aspect or aspect < (1.0 / max_aspect):
        return False
    return True
