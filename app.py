from benchmark import compare_hsv_with_opencv
from color_utils import (
    chroma_key_composite,
    create_hsv_mask_manual,
    create_ycbcr_mask_manual,
    dilate_binary_manual,
    erode_binary_manual,
    rgb_to_hsv_manual,
    rgb_to_ycbcr_manual,
)
import numpy as np
from PIL import Image
import streamlit as st

st.set_page_config(
    page_title="Phân đoạn màu & Chroma Keying", layout="wide"
)
st.title("Phân đoạn đối tượng theo không gian màu & Chroma Keying")

uploaded_file = st.file_uploader(
    "Tải ảnh đầu vào (RGB)", type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    # Resize nhẹ nếu ảnh quá lớn để chạy nhanh khi kéo thanh trượt
    max_w = 800
    if img.width > max_w:
        new_h = int(img.height * max_w / img.width)
        img = img.resize((max_w, new_h))

    rgb = np.array(img)

    st.sidebar.header("Thiết lập thông số")
    color_space = st.sidebar.selectbox("Không gian màu", ["HSV", "YCbCr"])
    invert_mask = st.sidebar.checkbox(
        "Đảo mặt nạ (dùng khi tách nền để giữ vật thể)", value=False
    )

    if color_space == "HSV":
        st.sidebar.subheader("Ngưỡng HSV (Hue: 0-360, S/V: 0.0-1.0)")
        h_low = st.sidebar.slider("H min", 0, 360, 80)
        h_high = st.sidebar.slider("H max", 0, 360, 160)
        s_low = st.sidebar.slider("S min", 0.0, 1.0, 0.25, 0.01)
        s_high = st.sidebar.slider("S max", 0.0, 1.0, 1.0, 0.01)
        v_low = st.sidebar.slider("V min", 0.0, 1.0, 0.2, 0.01)
        v_high = st.sidebar.slider("V max", 0.0, 1.0, 1.0, 0.01)

        hsv = rgb_to_hsv_manual(rgb)
        raw_mask = create_hsv_mask_manual(
            hsv, (h_low, s_low, v_low), (h_high, s_high, v_high)
        )
    else:
        st.sidebar.subheader("Ngưỡng YCbCr (0 - 255)")
        y_low, y_high = st.sidebar.slider("Y range", 0, 255, (0, 255))
        cb_low, cb_high = st.sidebar.slider("Cb range", 0, 255, (0, 255))
        cr_low, cr_high = st.sidebar.slider("Cr range", 0, 255, (0, 255))

        ycbcr = rgb_to_ycbcr_manual(rgb)
        raw_mask = create_ycbcr_mask_manual(
            ycbcr, (y_low, cb_low, cr_low), (y_high, cb_high, cr_high)
        )

    st.sidebar.subheader("Làm sạch mask")
    morph_op = st.sidebar.selectbox(
        "Phép toán hình thái học",
        ["Không dùng", "Opening (Khử nhiễu nền)", "Closing (Lấp lỗ vật thể)"],
    )
    ksize = st.sidebar.select_slider("Kích thước kernel", options=[3, 5, 7], value=3)

    mask = raw_mask.copy()
    if morph_op == "Opening (Khử nhiễu nền)":
        mask = dilate_binary_manual(erode_binary_manual(mask, ksize), ksize)
    elif morph_op == "Closing (Lấp lỗ vật thể)":
        mask = erode_binary_manual(dilate_binary_manual(mask, ksize), ksize)

    fg_mask = np.where(mask > 0, 0, 255).astype(np.uint8) if invert_mask else mask
    segmented = np.where(fg_mask[..., None] > 0, rgb, 0).astype(np.uint8)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(rgb, caption="Ảnh gốc", use_container_width=True)
    with col2:
        st.image(
            fg_mask,
            caption="Mask phân đoạn (Tự code)",
            clamp=True,
            use_container_width=True,
        )
    with col3:
        st.image(
            segmented, caption="Kết quả trích xuất", use_container_width=True
        )

    # So sánh với OpenCV khi dùng HSV
    if color_space == "HSV":
        st.divider()
        st.subheader("Đối chiếu với thư viện OpenCV")
        hsv_for_cmp = rgb_to_hsv_manual(rgb)
        ocv_mask, mae_hsv, diff_ratio = compare_hsv_with_opencv(
            rgb, hsv_for_cmp, raw_mask, (h_low, s_low, v_low), (h_high, s_high, v_high)
        )
        if invert_mask:
            ocv_mask = np.where(ocv_mask > 0, 0, 255).astype(np.uint8)

        c1, c2 = st.columns(2)
        with c1:
            st.image(
                raw_mask if not invert_mask else fg_mask,
                caption="Mask tự code (trước hậu xử lý)",
                clamp=True,
                use_container_width=True,
            )
        with c2:
            st.image(
                ocv_mask,
                caption="Mask OpenCV (cv2.cvtColor + cv2.inRange)",
                clamp=True,
                use_container_width=True,
            )

        m1, m2 = st.columns(2)
        m1.metric("Sai số trung bình kênh HSV (MAE)", f"{mae_hsv:.4f}")
        m2.metric("Tỉ lệ pixel khác nhau trên Mask", f"{diff_ratio:.2f}%")

    # Ghép nền Chroma Keying
    st.divider()
    st.subheader("Ghép nền mới (Chroma Keying)")
    bg_file = st.file_uploader(
        "Tải ảnh nền mới", type=["jpg", "jpeg", "png"], key="bg_uploader"
    )
    if bg_file is not None:
        bg_rgb = np.array(Image.open(bg_file).convert("RGB"))
        composited = chroma_key_composite(rgb, bg_rgb, fg_mask)
        st.image(
            composited,
            caption="Ảnh sau khi ghép nền",
            use_container_width=True,
        )

        out_pil = Image.fromarray(composited)
        import io

        buf = io.BytesIO()
        out_pil.save(buf, format="PNG")
        st.download_button(
            label="Tải ảnh kết quả (PNG)",
            data=buf.getvalue(),
            file_name="chroma_key_result.png",
            mime="image/png",
        )