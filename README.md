# EcoVisionAI: Smart Waste Classification & Regulation-Aware Recycling

**Live Demo:** **[Launch EcoVisionAI Web App](https://dinesh4953-4th-year-project-app-okz6qe.streamlit.app/)**

**EcoVisionAI** is a regulation-aware AI waste sorting and disposal recommendation system built with **TensorFlow / Keras (Vision Transformer)**, **OpenCV Barcode + OpenFoodFacts**, **Tesseract OCR**, and **LangChain + FAISS + Groq RAG** grounded in India's **Solid Waste Management (SWM) Rules, 2016** and **Plastic Waste Management (PWM) Rules, 2016**.

Instead of hardcoding municipal disposal laws inside neural network weights, EcoVisionAI **decouples visual waste perception from policy reasoning**. Updating recycling regulations only requires editing the SWM rules text file—with zero model retraining.

---

## Architecture Overview

```mermaid
flowchart LR
    A["Waste Image + Condition + Indian State"] --> B["224x224 Preprocessing\n(EXIF Fix, RGB, Letterbox)"]
    B --> C["EfficientNetV2B0 + Vision Transformer (ViT)\n(6 Waste Material Classes)"]
    A --> D["Multimodal Tools\n(OpenCV Barcode / OpenFoodFacts + Tesseract OCR)"]
    C & D --> E["FAISS Vector DB\n(all-MiniLM-L6-v2 + Indian SWM Rules)"]
    E --> F["Groq LLM\n(Policy Reasoning)"]
    F --> G["Actionable Guidance\n(Plastic/Not, Dry/Wet Stream, Bin, Steps & Rule)"]
```

---

## Key Features

* **Pure TensorFlow & Keras Vision Transformer (`ViT`):**
  * **8-Step Automated Image Cleaning:** Corrupt-file removal, EXIF orientation fix, RGB channel standardization, blank/low-res filtering, Laplacian blur scoring, MD5 & perceptual `dHash` deduplication, optional CLAHE/denoising, and aspect-preserving `224×224` letterbox resizing.
  * **Keras Augmentation Pipeline:** `RandomFlip` (horizontal & vertical), `RandomRotation`, `RandomZoom`, custom serializable `RandomShear`, `RandomTranslation`, and `RandomContrast`.
  * **2-Stage Fine-Tuning:** `EfficientNetV2B0` spatial patch stem (`training=False` BatchNorm protection) + `Conv2D` patch projection + learnable `AddPositionEmbedding` + 2 `MultiHeadAttention` Transformer encoder blocks + residual skip fusion, evaluated with 2-view Test-Time Augmentation (TTA).
* **Multimodal Packaging Inspection:** Extracts visible barcodes (`cv2.barcode.BarcodeDetector` + OpenFoodFacts API) and printed label/resin text (`pytesseract`).
* **National & State-Aware SWM RAG:** Retrieves both material-specific contamination/preparation clauses and State-specific regulations across India (*All India, Andhra Pradesh, Delhi, Gujarat, Karnataka, Kerala, Maharashtra, Rajasthan, Tamil Nadu, Telangana, Uttar Pradesh, West Bengal*).
* **Clear Actionable Output:** Reports **Plastic or Not**, **Waste Stream** (*Dry Waste / Wet Waste / Domestic Hazardous / Dry Residual Non-Recyclable*), **Disposal Action & Bin** (`RECYCLE` / `COMPOST` / `HAZARDOUS` / `DISPOSE`), **Exact Preparation Steps**, and **SWM & State Rule Citation**.

---

## Model Performance (TrashNet Held-Out Test Set — 368 Images)

| Metric | Score |
| :--- | :---: |
| **Test Accuracy** | **89.13%** |
| **Weighted Precision** | **90.21%** |
| **Weighted Recall** | **89.13%** |
| **Weighted F1-Score** | **89.31%** |

<details>
<summary>Per-Class Test Breakdown (6 Classes)</summary>

| Waste Category | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `cardboard` | 96.49% | 91.67% | 94.02% | 60 |
| `glass` | 89.47% | 90.67% | 90.07% | 75 |
| `metal` | 81.94% | 98.33% | 89.39% | 60 |
| `paper` | 93.51% | 85.71% | 89.44% | 84 |
| `plastic` | 96.61% | 82.61% | 89.06% | 69 |
| `trash` | 62.96% | 85.00% | 72.34% | 20 |

</details>

---

## Repository Structure

```text
├── EcoVisionAI_Vision_Pipeline.ipynb   # Phase 1: Auto-download TrashNet, image cleaning, augmentation & 2-stage ViT training
├── EcoVisionAI_RAG_Pipeline.ipynb      # Phase 2: Standalone SWM FAISS RAG + Barcode/OCR + Groq inference notebook
├── app.py                              # Streamlit web application (ViT + Barcode/OCR + State-aware SWM RAG)
├── swm_rules/
│   └── swm_rules_india.txt             # Verified Indian SWM Rules 2016, PWM Rules & State variations
├── requirements.txt                    # Python package dependencies
└── .gitignore                          # Excludes datasets (data/), weights (models/), reports/, tests/, and .env
```

---

## Quick Start (Execution Order: What to Run First & Next)

| Order | File | What It Does | When to Run |
| :---: | :--- | :--- | :--- |
| **1st** | `pip install -r requirements.txt` + create `.env` | Installs packages & sets `GROQ_API_KEY` | Once during setup |
| **2nd** | **`EcoVisionAI_Vision_Pipeline.ipynb`** | Downloads TrashNet, cleans images, trains ViT & saves `models/` | **Run once** (skip if you already have `models/`) |
| **3rd** | **`app.py`** (`streamlit run app.py`) | Launches the Web UI for image upload + SWM disposal advice | Run anytime (no retraining needed) |
| **3rd (Alt)** | **`EcoVisionAI_RAG_Pipeline.ipynb`** | Runs the same Phase 2 RAG + Barcode/OCR step-by-step in notebook | Optional alternative to `app.py` |

*(Do not run `swm_rules/swm_rules_india.txt`, `requirements.txt`, or `.env` directly—they are loaded automatically by `app.py` and `EcoVisionAI_RAG_Pipeline.ipynb`.)*

---

### Step 1: Clone & Install Dependencies
Python **3.10 – 3.12** is recommended:
```bash
git clone https://github.com/Dinesh4953/4th_year_project.git
cd 4th_year_project
pip install -r requirements.txt
```
*(Optional for packaging OCR on Windows: install [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) to `C:\Program Files\Tesseract-OCR\`. The app runs cleanly even if Tesseract is not installed.)*

### Step 2: Configure Your Groq API Key
Create a `.env` file in the project root using a free API key from [Groq Console](https://console.groq.com/):
```env
GROQ_API_KEY=your_groq_api_key_here
ECOVISION_LLM_MODEL=openai/gpt-oss-20b
```
*(Set `ECOVISION_LLM_MODEL` to any chat model enabled on your Groq account, such as `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, or `qwen/qwen3.8-27b`.)*

### Step 3: Obtain the Trained ViT Model (`models/`)
Because `data/` and `models/` are excluded in `.gitignore`, choose either option:
* **Option A — Train Automatically (Recommended):** Open **`EcoVisionAI_Vision_Pipeline.ipynb`** in VS Code, Jupyter, or Google Colab (T4 GPU) and click **Run All**. It automatically downloads TrashNet (~43 MB), cleans and splits the dataset, trains the `EfficientNetV2B0`-ViT model, and saves `models/ecovision_vit_best.keras` and `models/label_maps.json`.
* **Option B — Use Pretrained Weights (From Releases):** Download `ecovision_model.zip` from [GitHub Releases](https://github.com/Dinesh4953/4th_year_project/releases) and extract `ecovision_vit_best.keras` and `label_maps.json` into a `models/` directory.

### Step 4: Launch the Application
* **Streamlit Web UI:**
  ```bash
  streamlit run app.py
  ```
* **Or Phase 2 RAG Notebook:** Open **`EcoVisionAI_RAG_Pipeline.ipynb`** and click **Run All**.

---

## Contributors

**Department of Computer Science and Engineering (AI & ML)**  
Mohan Babu University, Tirupati, India — **Batch 10**  
* Kaviti Saranya • Maragani Sahithi • Miriyala Dinesh Kumar • Anuma Harshitha  
* **Supervisor:** Ms. B. Rajani, Assistant Professor, Dept. of CSE (AI & ML)
