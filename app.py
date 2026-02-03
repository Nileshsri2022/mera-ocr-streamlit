import streamlit as st
from paddleocr import PaddleOCR
import tempfile
from PIL import Image

st.set_page_config(page_title="Mera OCR", layout="centered")

st.title("📄 Mera OCR (CPU, Free)")
st.write("Upload an image (PNG / JPG) to extract text using PaddleOCR.")

@st.cache_resource
def load_model():
    return PaddleOCR(
        use_angle_cls=False,
        lang="en",
        use_gpu=False,
        show_log=False
    )

ocr = load_model()

uploaded_file = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"])

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    image = Image.open(tmp_path)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    with st.spinner("Running OCR..."):
        result = ocr.ocr(tmp_path)

    texts = []
    for page in result:
        for word in page:
            texts.append(word[1][0])

    st.subheader("Extracted Text")
    st.text_area("OCR Output", "\n".join(texts), height=300)
