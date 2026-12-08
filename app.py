"""EcoVisionAI — Clean & Simple Streamlit App matching the Project Abstract."""

from __future__ import annotations

import json
import os
import shutil
import urllib.request
import zipfile
from operator import itemgetter
from pathlib import Path
from typing import Dict, Optional

import cv2
import keras
import numpy as np
import pytesseract
import streamlit as st
from dotenv import load_dotenv
from keras import layers, ops
from PIL import Image, ImageOps
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()

TESSERACT_WIN = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
if TESSERACT_WIN.exists():
    pytesseract.pytesseract.tesseract_cmd = str(TESSERACT_WIN)

SWM_RULES_PATH = Path("swm_rules/swm_rules_india.txt")
DEFAULT_MODEL_PATH = Path("models/ecovision_vit_best.keras")
DEFAULT_LABELS_PATH = Path("models/label_maps.json")


def _get_secret(key: str, default: str = "") -> str:
    """Read config from environment (.env) first, falling back silently to Streamlit Secrets if configured."""
    val = os.getenv(key, "")
    if val:
        return val
    try:
        if hasattr(st.secrets, "load_if_populated"):
            if not st.secrets.load_if_populated():
                return default
        else:
            has_secrets = getattr(st.secrets, "_secrets", None) is not None or any(
                Path(p).exists() for p in getattr(st.secrets, "_file_paths", ())
            )
            if not has_secrets:
                return default
        return str(st.secrets.get(key, default))
    except Exception:
        return default


@keras.saving.register_keras_serializable(package="EcoVision")
class RandomShear(layers.Layer):
    """Custom shear layer registered for loading saved `.keras` ViT models."""

    def __init__(self, shear_range=0.10, interpolation="bilinear", fill_mode="reflect", seed=None, **kwargs):
        super().__init__(**kwargs)
        self.shear_range = float(shear_range)
        self.interpolation = interpolation
        self.fill_mode = fill_mode
        self.seed = seed
        self.seed_generator = keras.random.SeedGenerator(seed)

    def call(self, inputs, training=None):
        if not training or self.shear_range == 0.0:
            return inputs
        x = ops.cast(inputs, "float32")
        unbatched = len(ops.shape(x)) == 3
        if unbatched:
            x = ops.expand_dims(x, axis=0)
        shape = ops.shape(x)
        bs, h, w = shape[0], ops.cast(shape[1], "float32"), ops.cast(shape[2], "float32")
        sx = keras.random.uniform((bs,), -self.shear_range, self.shear_range, dtype="float32", seed=self.seed_generator)
        sy = keras.random.uniform((bs,), -self.shear_range, self.shear_range, dtype="float32", seed=self.seed_generator)
        ones, zeros = ops.ones((bs,), dtype="float32"), ops.zeros((bs,), dtype="float32")
        transforms = ops.stack([ones, sx, -sx * (h / 2.0), sy, ones, -sy * (w / 2.0), zeros, zeros], axis=-1)
        out = ops.image.affine_transform(x, transforms, interpolation=self.interpolation, fill_mode=self.fill_mode)
        if unbatched:
            out = ops.squeeze(out, axis=0)
        return ops.cast(out, inputs.dtype)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"shear_range": self.shear_range, "interpolation": self.interpolation, "fill_mode": self.fill_mode, "seed": self.seed})
        return cfg


@keras.saving.register_keras_serializable(package="EcoVision")
class AddPositionEmbedding(layers.Layer):
    """Learnable positional embedding registered for loading saved `.keras` ViT models."""

    def __init__(self, num_patches: int, embed_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.num_patches = int(num_patches)
        self.embed_dim = int(embed_dim)

    def build(self, input_shape):
        self.pos_emb = self.add_weight(
            name="pos_embedding",
            shape=(1, self.num_patches, self.embed_dim),
            initializer="random_normal",
            trainable=True,
        )

    def call(self, tokens):
        return tokens + self.pos_emb

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"num_patches": self.num_patches, "embed_dim": self.embed_dim})
        return cfg


def clean_and_letterbox(img: Image.Image, target_size=(224, 224), pad_color=(128, 128, 128)) -> np.ndarray:
    """Apply the exact training preprocessing: EXIF fix, RGB conversion, and 224x224 letterbox resize."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, pad_color)
        bg.paste(rgba, mask=rgba.split()[3])
        rgb = bg
    else:
        rgb = img.convert("RGB") if img.mode != "RGB" else img
    arr = np.asarray(rgb, dtype=np.uint8)
    tw, th = target_size
    oh, ow = arr.shape[:2]
    if (ow, oh) == (tw, th):
        return arr
    scale = min(tw / ow, th / oh)
    nw, nh = max(1, int(round(ow * scale))), max(1, int(round(oh * scale)))
    resized = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
    canvas = np.full((th, tw, 3), pad_color, dtype=np.uint8)
    x0, y0 = (tw - nw) // 2, (th - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def extract_barcode_and_metadata(rgb_arr: np.ndarray) -> Dict[str, Optional[str]]:
    """Detect barcode via OpenCV and fetch OpenFoodFacts product metadata."""
    info: Dict[str, Optional[str]] = {"barcode": None, "product_name": None, "packaging": None}
    try:
        ok, decoded_info, _, _ = cv2.barcode.BarcodeDetector().detectAndDecodeWithType(rgb_arr)
        if ok and decoded_info:
            code = next((c.strip() for c in decoded_info if c and c.strip()), None)
            if code:
                info["barcode"] = code
                req = urllib.request.Request(
                    f"https://world.openfoodfacts.org/api/v0/product/{code}.json",
                    headers={"User-Agent": "EcoVisionAI/1.0"},
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                if payload.get("status") == 1:
                    prod = payload.get("product", {})
                    info["product_name"] = prod.get("product_name") or prod.get("generic_name")
                    info["packaging"] = prod.get("packaging")
    except Exception:
        pass
    return info


def extract_ocr_text(rgb_arr: np.ndarray) -> str:
    """Extract packaging text / resin codes via Tesseract OCR."""
    try:
        gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY)
        return " ".join(pytesseract.image_to_string(gray).split())[:300]
    except Exception:
        return ""


def _download_to_path(url: str, dest: Path) -> None:
    """Stream a remote asset to disk without buffering the entire file in memory."""
    req = urllib.request.Request(url, headers={"User-Agent": "EcoVisionAI/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as out_f:
        shutil.copyfileobj(resp, out_f, length=1024 * 1024)


def _ensure_model_files() -> bool:
    """Ensure ViT weights and label map exist locally, downloading (zip or raw files) from secrets if needed."""
    if DEFAULT_MODEL_PATH.exists() and DEFAULT_LABELS_PATH.exists():
        return True

    model_url = _get_secret("ECOVISION_MODEL_URL", "").strip()
    labels_url = _get_secret("ECOVISION_LABELS_URL", "").strip()
    if not model_url:
        return False

    DEFAULT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not DEFAULT_MODEL_PATH.exists():
        tmp_path = DEFAULT_MODEL_PATH.parent / "_model_download.tmp"
        try:
            _download_to_path(model_url, tmp_path)
            if zipfile.is_zipfile(tmp_path):
                with zipfile.ZipFile(tmp_path, "r") as zf:
                    for member in zf.infolist():
                        if member.is_dir():
                            continue
                        name = Path(member.filename).name
                        if name.endswith(".keras"):
                            target = DEFAULT_MODEL_PATH
                        elif name == DEFAULT_LABELS_PATH.name:
                            target = DEFAULT_LABELS_PATH
                        else:
                            continue
                        with zf.open(member) as src, open(target, "wb") as dst:
                            shutil.copyfileobj(src, dst)
            else:
                tmp_path.replace(DEFAULT_MODEL_PATH)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    if not DEFAULT_LABELS_PATH.exists() and labels_url:
        _download_to_path(labels_url, DEFAULT_LABELS_PATH)

    return DEFAULT_MODEL_PATH.exists() and DEFAULT_LABELS_PATH.exists()


@st.cache_resource
def load_vision_model():
    model = keras.models.load_model(str(DEFAULT_MODEL_PATH))
    labels = json.loads(DEFAULT_LABELS_PATH.read_text(encoding="utf-8"))["material"]
    return model, labels


@st.cache_resource
def load_swm_retriever():
    docs = TextLoader(str(SWM_RULES_PATH), encoding="utf-8").load()
    splits = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120).split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 4})


def format_docs(docs) -> str:
    return "\n\n---\n\n".join(d.page_content for d in docs)


def build_direct_rag_chain(llm, retriever):
    """Single-turn SWM RAG chain returning Plastic/Not, Dry/Wet stream, and exact action."""
    system_prompt = (
        "You are EcoVisionAI, a regulation-compliant Smart Waste Management assistant.\n"
        "Use the retrieved Solid Waste Management (SWM) Rules context below to answer clearly.\n"
        "Always output these exact 5 fields in simple, practical English:\n"
        "1. **Plastic or Not:** (Yes — Plastic / No — Non-Plastic / Mixed or Residual)\n"
        "2. **Waste Stream:** (Dry Waste / Wet Waste / Domestic Hazardous Waste / Dry Residual Non-Recyclable)\n"
        "3. **Disposal Action & Bin:** (RECYCLE -> Blue Bin | COMPOST -> Green Bin | HAZARDOUS -> Red Bin | DISPOSE -> Residual Reject Bin)\n"
        "4. **What to Do (Exact Steps):** (2-3 clear, practical steps on how to handle/dispose of this item)\n"
        "5. **SWM & State Rule:** (brief citation of the applicable national & state rule)\n\n"
        "Important rule: If detected material is 'trash', treat it as non-recyclable residual waste (DISPOSE), "
        "NOT recyclable Blue Bin waste (unless a higher-confidence plastic/metal/paper material is confirmed).\n\n"
        "Retrieved SWM Context:\n{context}"
    )
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    def _retrieve_combined(inputs: Dict[str, str]) -> str:
        mat_docs = retriever.invoke(inputs.get("material_query", inputs["input"]))
        state_docs = retriever.invoke(inputs.get("state_query", inputs["input"]))
        seen = set()
        combined = []
        for doc in [*mat_docs, *state_docs]:
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                combined.append(doc)
        return format_docs(combined)

    return (
        {
            "context": _retrieve_combined,
            "input": itemgetter("input"),
        }
        | qa_prompt
        | llm
        | StrOutputParser()
    )


INDIAN_STATES = [
    "All India (National SWM Rules 2016)",
    "Andhra Pradesh",
    "Delhi",
    "Gujarat",
    "Karnataka",
    "Kerala",
    "Maharashtra",
    "Rajasthan",
    "Tamil Nadu",
    "Telangana",
    "Uttar Pradesh",
    "West Bengal",
    "Other Indian State / UT (MoEFCC National Rules)",
]


def main() -> None:
    st.set_page_config(page_title="EcoVisionAI", layout="centered")
    st.title("EcoVisionAI: Smart Waste Classification & Recycling")
    st.caption("Vision Transformer (ViT) + Multimodal Barcode/OCR + SWM Rules RAG")

    api_key = _get_secret("GROQ_API_KEY", "")
    if not api_key:
        st.error("GROQ_API_KEY not found in `.env` or Streamlit Secrets.")
        st.stop()

    if not _ensure_model_files():
        st.error(
            "Saved ViT model not found in `models/`. Run Phase 1 training locally, "
            "or set `ECOVISION_MODEL_URL` in Streamlit Secrets."
        )
        st.stop()

    uploaded_img = st.file_uploader("Upload Waste Image", type=["jpg", "jpeg", "png", "webp"])
    c1, c2 = st.columns(2)
    with c1:
        condition = st.selectbox("Waste Condition", ["Clean / Dry", "Dirty / Food or Oil Residue"])
    with c2:
        state_name = st.selectbox("State / Region", INDIAN_STATES, index=0)

    if uploaded_img is not None:
        pil_img = Image.open(uploaded_img)
        st.image(pil_img, caption="Uploaded Waste Item", width=340)

        if st.button("Classify & Get SWM Disposal Advice", type="primary"):
            with st.spinner("Analyzing waste image & retrieving SWM rules..."):
                # Apply identical training preprocessing: EXIF fix + RGB + 224x224 letterbox
                cleaned_arr = clean_and_letterbox(pil_img)

                vit_model, label_names = load_vision_model()
                inp = np.expand_dims(cleaned_arr.astype(np.float32), axis=0)
                probs = vit_model.predict(inp, verbose=0)[0]
                probs_flip = vit_model.predict(
                    np.expand_dims(np.fliplr(cleaned_arr).astype(np.float32), axis=0), verbose=0
                )[0]
                avg_probs = 0.5 * (probs + probs_flip)
                sorted_idx = np.argsort(avg_probs)[::-1]
                top_idx = int(sorted_idx[0])
                second_idx = int(sorted_idx[1])
                material = label_names[top_idx]
                confidence = float(avg_probs[top_idx])
                second_material = label_names[second_idx]
                second_conf = float(avg_probs[second_idx])

                raw_rgb = np.asarray(ImageOps.exif_transpose(pil_img).convert("RGB"), dtype=np.uint8)
                barcode_info = extract_barcode_and_metadata(raw_rgb)
                ocr_text = extract_ocr_text(raw_rgb)

                retriever = load_swm_retriever()
                llm_model = _get_secret("ECOVISION_LLM_MODEL", "openai/gpt-oss-20b")
                llm = ChatGroq(groq_api_key=api_key, model=llm_model, temperature=0.1)
                rag_chain = build_direct_rag_chain(llm, retriever)

                mat_search = (
                    "TRASH RESIDUAL MIXED NON-RECYCLABLE WASTE disposal rule"
                    if material.lower() == "trash"
                    else f"MATERIAL {material} {condition} disposal bin preparation"
                )
                query = (
                    f"Primary ViT prediction: {material} ({confidence * 100:.1f}% confidence). "
                    f"Second closest class: {second_material} ({second_conf * 100:.1f}%). "
                    f"User-selected Waste Condition: {condition}. "
                    f"State/Region: {state_name}. "
                    f"Barcode info: {barcode_info}. OCR text: {ocr_text or 'None'}. "
                    "Tell clearly: (1) Plastic or Not, (2) Dry or Wet Waste Stream, "
                    "(3) Exact Action & Bin, (4) What to do step-by-step, and (5) SWM & State rule."
                )
                advice = rag_chain.invoke({
                    "input": query,
                    "material_query": mat_search,
                    "state_query": f"STATE {state_name} plastic SWM rules",
                })

            if confidence < 0.65:
                st.warning(
                    f"**Uncertain Prediction:** {material.upper()} ({confidence * 100:.1f}%) — "
                    f"Next closest: **{second_material.upper()}** ({second_conf * 100:.1f}%)"
                )
            else:
                st.success(f"**Detected Material:** {material.upper()} ({confidence * 100:.1f}% confidence)")
            if barcode_info["barcode"] or ocr_text:
                st.info(f"**Metadata:** Barcode={barcode_info['barcode']} | Product={barcode_info['product_name']} | OCR={ocr_text or 'None'}")
            st.markdown(advice)


if __name__ == "__main__":
    main()
