import numpy as np


def rgb_to_hsv_manual(rgb: np.ndarray) -> np.ndarray:
    """Chuyển đổi ảnh RGB [0..255] sang HSV với H in [0..360], S in [0..1], V in [0..1]."""
    img = rgb.astype(np.float32) / 255.0
    r, g, b = img[..., 0], img[..., 1], img[..., 2]

    c_max = np.max(img, axis=-1)
    c_min = np.min(img, axis=-1)
    delta = c_max - c_min

    h = np.zeros_like(c_max)
    non_zero = delta > 1e-6

    mask_r = non_zero & (c_max == r)
    mask_g = non_zero & (c_max == g)
    mask_b = non_zero & (c_max == b)

    h[mask_r] = (60.0 * ((g[mask_r] - b[mask_r]) / delta[mask_r]) + 360.0) % 360.0
    h[mask_g] = 60.0 * ((b[mask_g] - r[mask_g]) / delta[mask_g]) + 120.0
    h[mask_b] = 60.0 * ((r[mask_b] - g[mask_b]) / delta[mask_b]) + 240.0

    s = np.zeros_like(c_max)
    valid_s = c_max > 1e-6
    s[valid_s] = delta[valid_s] / c_max[valid_s]

    v = c_max
    return np.stack([h, s, v], axis=-1)


def rgb_to_ycbcr_manual(rgb: np.ndarray) -> np.ndarray:
    """Chuyển đổi ảnh RGB [0..255] sang YCbCr [0..255] theo chuẩn ITU-R BT.601."""
    img = rgb.astype(np.float32)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]

    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b

    y = np.clip(y, 0, 255)
    cb = np.clip(cb, 0, 255)
    cr = np.clip(cr, 0, 255)
    return np.stack([y, cb, cr], axis=-1)


def create_hsv_mask_manual(
    hsv: np.ndarray, lower: tuple, upper: tuple
) -> np.ndarray:
    """Tạo mask nhị phân [0 hoặc 255] từ ảnh HSV tự code."""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    h_low, s_low, v_low = lower
    h_high, s_high, v_high = upper

    if h_low <= h_high:
        h_cond = (h >= h_low) & (h <= h_high)
    else:
        # Hỗ trợ dải màu đỏ vắt ngang qua mốc 0/360 độ
        h_cond = (h >= h_low) | (h <= h_high)

    s_cond = (s >= s_low) & (s <= s_high)
    v_cond = (v >= v_low) & (v <= v_high)

    return np.where(h_cond & s_cond & v_cond, 255, 0).astype(np.uint8)


def create_ycbcr_mask_manual(
    ycbcr: np.ndarray, lower: tuple, upper: tuple
) -> np.ndarray:
    """Tạo mask nhị phân [0 hoặc 255] từ ảnh YCbCr tự code."""
    y, cb, cr = ycbcr[..., 0], ycbcr[..., 1], ycbcr[..., 2]
    y_low, cb_low, cr_low = lower
    y_high, cb_high, cr_high = upper

    cond = (
        (y >= y_low)
        & (y <= y_high)
        & (cb >= cb_low)
        & (cb <= cb_high)
        & (cr >= cr_low)
        & (cr <= cr_high)
    )
    return np.where(cond, 255, 0).astype(np.uint8)


def dilate_binary_manual(mask: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Phép giãn ảnh nhị phân cơ bản tự code."""
    pad = ksize // 2
    padded = np.pad(mask, pad, mode="constant", constant_values=0)
    h, w = mask.shape
    out = np.zeros_like(mask)
    for dy in range(ksize):
        for dx in range(ksize):
            out = np.maximum(out, padded[dy : dy + h, dx : dx + w])
    return out


def erode_binary_manual(mask: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Phép co ảnh nhị phân cơ bản tự code."""
    pad = ksize // 2
    padded = np.pad(mask, pad, mode="constant", constant_values=255)
    h, w = mask.shape
    out = np.full_like(mask, 255)
    for dy in range(ksize):
        for dx in range(ksize):
            out = np.minimum(out, padded[dy : dy + h, dx : dx + w])
    return out


def chroma_key_composite(
    fg_rgb: np.ndarray, bg_rgb: np.ndarray, foreground_mask: np.ndarray
) -> np.ndarray:
    """Ghép foreground (vùng mask == 255) sang ảnh nền bg_rgb."""
    bg_resized = cv2_resize_rgb(bg_rgb, (fg_rgb.shape[1], fg_rgb.shape[0]))
    alpha = (foreground_mask.astype(np.float32) / 255.0)[..., None]
    out = fg_rgb.astype(np.float32) * alpha + bg_resized.astype(
        np.float32
    ) * (1.0 - alpha)
    return np.clip(out, 0, 255).astype(np.uint8)


def cv2_resize_rgb(img: np.ndarray, size: tuple) -> np.ndarray:
    import cv2

    return cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)