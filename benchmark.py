import cv2
import numpy as np


def compare_hsv_with_opencv(
    rgb: np.ndarray,
    manual_hsv: np.ndarray,
    manual_mask: np.ndarray,
    lower_hsv_deg: tuple,
    upper_hsv_deg: tuple,
):
    """Quy đổi ngưỡng từ [H:0..360, S:0..1, V:0..1] sang chuẩn OpenCV [H:0..179, S:0..255, V:0..255]."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ocv_hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    h_low, s_low, v_low = lower_hsv_deg
    h_high, s_high, v_high = upper_hsv_deg

    # Quy đổi về thang đo OpenCV
    ocv_low = np.array(
        [int(h_low / 2), int(s_low * 255), int(v_low * 255)], dtype=np.uint8
    )
    ocv_high = np.array(
        [int(h_high / 2), int(s_high * 255), int(v_high * 255)], dtype=np.uint8
    )

    if h_low <= h_high:
        ocv_mask = cv2.inRange(ocv_hsv, ocv_low, ocv_high)
    else:
        low1 = np.array([int(h_low / 2), int(s_low * 255), int(v_low * 255)], dtype=np.uint8)
        high1 = np.array([179, int(s_high * 255), int(v_high * 255)], dtype=np.uint8)
        low2 = np.array([0, int(s_low * 255), int(v_low * 255)], dtype=np.uint8)
        high2 = np.array([int(h_high / 2), int(s_high * 255), int(v_high * 255)], dtype=np.uint8)
        ocv_mask = cv2.bitwise_or(
            cv2.inRange(ocv_hsv, low1, high1), cv2.inRange(ocv_hsv, low2, high2)
        )

    # Quy đổi manual_hsv về thang OpenCV để tính sai số kênh màu
    manual_hsv_ocv = np.stack(
        [
            np.clip(manual_hsv[..., 0] / 2.0, 0, 179),
            np.clip(manual_hsv[..., 1] * 255.0, 0, 255),
            np.clip(manual_hsv[..., 2] * 255.0, 0, 255),
        ],
        axis=-1,
    ).astype(np.float32)

    mae_hsv = float(np.mean(np.abs(manual_hsv_ocv - ocv_hsv.astype(np.float32))))
    diff_mask_ratio = (
        float(np.mean((manual_mask > 0) != (ocv_mask > 0))) * 100.0
    )

    return ocv_mask, mae_hsv, diff_mask_ratio