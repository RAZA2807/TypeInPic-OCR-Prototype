import streamlit as st
import cv2
import numpy as np
import hashlib
from PIL import Image
from src.detection import create_ocr
from src.manual_editor import apply_brush
from src.perspective import rectify_perspective

st.set_page_config(
    page_title="OCR Refinement Lab",
    page_icon="🔍",
    layout="wide"
)


@st.cache_resource
def load_ocr():
    return create_ocr()


st.title("OCR Refinement Lab")

st.caption(
    "Perspective-aware text detection and mask refinement"
)

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    image_id = hashlib.sha256(
        uploaded_file.getvalue()
    ).hexdigest()
    if st.session_state.get("image_id") != image_id:
        for key in [
            "ocr_result",
            "manual_mask",
            "mask_history",
            "mask_context"
        ]:
            st.session_state.pop(key, None)
        st.session_state["image_id"] = image_id

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Original Image")

    st.success("Image uploaded successfully")

    if st.button("Detect Text"):
        with st.spinner("Detecting text..."):
            ocr = load_ocr()
            image_array = cv2.cvtColor(
                np.array(image),
                cv2.COLOR_RGB2BGR
            )
            results = ocr.predict(image_array)
            st.session_state["ocr_result"] = results[0]
        st.success("Text detection completed")

if (
    uploaded_file is not None
    and "ocr_result" in st.session_state
):
    result = st.session_state["ocr_result"]
    if not result["rec_texts"]:
        st.warning("No text detected in this image.")
        st.stop()

    st.subheader("Detected Text")
    for text, score in zip(
        result["rec_texts"],
        result["rec_scores"]
    ):
        st.write(f"{text} — {score:.2%}")

    selected_index = st.selectbox(
        "Select text to edit",
        options=range(len(result["rec_texts"])),
        format_func=lambda i: result["rec_texts"][i]
    )
    points = np.array(
        result["rec_polys"][selected_index],
        dtype=np.int32
    )
    st.write("Selected text:",
             result["rec_texts"][selected_index])

    image_array = cv2.cvtColor(
        np.array(image),
        cv2.COLOR_RGB2BGR
    )

    st.subheader("Perspective Correction")
    if st.checkbox("Show rectified text region"):
        rectified = rectify_perspective(
            image_array,
            points
        )
        st.image(
            rectified,
            channels="BGR",
            caption="Perspective-Corrected Text"
        )
        st.write(
            f"Dimensions: {rectified.shape[1]} × "
            f"{rectified.shape[0]} pixels"
        )

    height, width = image_array.shape[:2]
    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )
    cv2.fillPoly(mask, [points], 255)
    st.image(mask, caption="Selected Text Mask")
    st.metric(
        "Masked Pixels",
        cv2.countNonZero(mask)
    )

    st.subheader("Mask Refinement")
    threshold = st.slider(
        "Segmentation threshold",
        min_value=0,
        max_value=255,
        value=80
    )
    expansion = st.slider(
        "Mask expansion",
        min_value=1,
        max_value=15,
        value=5,
        step=2
    )

    gray = cv2.cvtColor(
        image_array, cv2.COLOR_BGR2GRAY
    )
    _, dark_pixels = cv2.threshold(
        gray, threshold, 255,
        cv2.THRESH_BINARY_INV
    )
    refined_mask = cv2.bitwise_and(
        dark_pixels, mask
    )
    kernel = np.ones(
        (expansion, expansion),
        dtype=np.uint8
    )
    refined_mask = cv2.dilate(
        refined_mask, kernel, iterations=1
    )
    st.image(
        refined_mask,
        caption="Refined Character Mask"
    )
    st.metric(
        "Refined Mask Pixels",
        cv2.countNonZero(refined_mask)
    )

    protection = st.slider(
        "Neighbor protection",
        min_value=1,
        max_value=51,
        value=15,
        step=2
    )
    enable_protection = st.checkbox(
        "Protect neighboring text",
        value=True
    )

    neighbor_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )
    for i, polygon in enumerate(result["rec_polys"]):
        if i == selected_index:
            continue
        neighbor_points = np.array(
            polygon,
            dtype=np.int32
        )
        cv2.fillPoly(
            neighbor_mask,
            [neighbor_points],
            255
        )

    protection_kernel = np.ones(
        (protection, protection),
        dtype=np.uint8
    )
    expanded_neighbor_mask = cv2.dilate(
        neighbor_mask,
        protection_kernel,
        iterations=1
    )
    protected_mask = refined_mask
    if enable_protection:
        protected_mask = cv2.bitwise_and(
            refined_mask,
            cv2.bitwise_not(expanded_neighbor_mask)
        )

    st.image(
        protected_mask,
        caption="Neighbor-Protected Mask"
    )
    st.metric(
        "Protected Mask Pixels",
        cv2.countNonZero(protected_mask)
    )

    st.subheader("Manual Mask Editor")
    brush_mode = st.radio(
        "Brush mode",
        ["Add mask", "Erase mask"],
        horizontal=True
    )
    brush_radius = st.slider(
        "Brush radius", 1, 100, 20
    )
    brush_x = st.slider(
        "X coordinate", 0, width - 1, width // 2
    )
    brush_y = st.slider(
        "Y coordinate", 0, height - 1, height // 2
    )

    mask_context = (
        hashlib.sha256(image_array.tobytes()).hexdigest(),
        selected_index,
        result["rec_texts"][selected_index],
        repr(result["rec_polys"]),
        threshold,
        expansion,
        protection,
        enable_protection
    )
    if (
        "mask_context" not in st.session_state
        or st.session_state["mask_context"] != mask_context
    ):
        st.session_state["mask_context"] = mask_context
        st.session_state["manual_mask"] = protected_mask.copy()
        st.session_state["mask_history"] = []

    b1, b2, b3 = st.columns(3)
    apply_clicked = b1.button("Apply Brush")
    undo_clicked = b2.button("Undo")
    reset_clicked = b3.button("Reset Mask")

    if apply_clicked:
        st.session_state["mask_history"].append(
            st.session_state["manual_mask"].copy()
        )
        st.session_state["manual_mask"] = apply_brush(
            st.session_state["manual_mask"],
            brush_x,
            brush_y,
            brush_radius,
            brush_mode
        )
    elif undo_clicked:
        if st.session_state["mask_history"]:
            st.session_state["manual_mask"] = (
                st.session_state["mask_history"].pop()
            )
    elif reset_clicked:
        st.session_state["manual_mask"] = protected_mask.copy()
        st.session_state["mask_history"] = []

    manual_mask = st.session_state["manual_mask"]
    preview_mask = apply_brush(
        manual_mask,
        brush_x,
        brush_y,
        brush_radius,
        brush_mode
    )
    st.image(
        preview_mask,
        caption="Manual Mask Preview"
    )
    st.metric(
        "Manual Mask Pixels",
        cv2.countNonZero(manual_mask)
    )

    st.subheader("Background Reconstruction")
    method = st.selectbox(
        "Reconstruction method",
        ["TELEA Inpainting", "Navier-Stokes", "Solid Color"]
    )
    radius = st.slider(
        "Inpainting radius",
        min_value=1,
        max_value=15,
        value=3
    )
    background_hex = st.color_picker(
        "Background color",
        "#F8D602"
    )

    if method == "TELEA Inpainting":
        edited_image = cv2.inpaint(
            image_array,
            manual_mask,
            radius,
            cv2.INPAINT_TELEA
        )
    elif method == "Navier-Stokes":
        edited_image = cv2.inpaint(
            image_array,
            manual_mask,
            radius,
            cv2.INPAINT_NS
        )
    else:
        hex_color = background_hex.lstrip("#")
        background_rgb = tuple(
            int(hex_color[i:i + 2], 16)
            for i in (0, 2, 4)
        )
        background_bgr = np.array(
            background_rgb[::-1],
            dtype=np.uint8
        )
        edited_image = image_array.copy()
        edited_image[manual_mask > 0] = background_bgr

    st.subheader("Before and After")
    col1, col2 = st.columns(2)
    with col1:
        st.image(
            image_array,
            channels="BGR",
            caption="Original Image"
        )
    with col2:
        st.image(
            edited_image,
            channels="BGR",
            caption="Reconstructed Image"
        )

    success, encoded_image = cv2.imencode(
        ".png", edited_image
    )
    if success:
        st.download_button(
            label="Download Edited Image",
            data=encoded_image.tobytes(),
            file_name="edited_image.png",
            mime="image/png"
        )

    st.subheader("Mask Performance")
    original_area = cv2.countNonZero(mask)
    protected_area = cv2.countNonZero(protected_mask)
    reduction = (
        (original_area - protected_area)
        / max(original_area, 1)
    ) * 100
    m1, m2, m3 = st.columns(3)
    m1.metric("Polygon Pixels", original_area)
    m2.metric("Protected Pixels", protected_area)
    m3.metric("Area Reduction", f"{reduction:.2f}%")