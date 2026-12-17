import cv2


def apply_brush(mask, x, y, radius, mode):
    edited_mask = mask.copy()

    value = 255 if mode == "Add mask" else 0

    cv2.circle(
        edited_mask,
        (int(x), int(y)),
        int(radius),
        value,
        -1
    )

    return edited_mask
