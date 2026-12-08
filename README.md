# EcoVisionAI: Smart Waste Classification & SWM Disposal System

EcoVisionAI is a regulation-aware waste classification and disposal recommendation framework built with **TensorFlow / Keras (Vision Transformer)**, **OpenCV Barcode + OpenFoodFacts**, **Tesseract OCR**, and **LangChain + FAISS + Groq RAG** grounded in Indian **Solid Waste Management (SWM) Rules, 2016**.

---

## Repository Contents

| File / Folder | Purpose |
| :--- | :--- |
| `EcoVisionAI_Vision_Pipeline.ipynb` | **Phase 1:** Auto-downloads TrashNet (`2,527` images, 6 classes), cleans images, applies Keras augmentation, trains the 2-stage `EfficientNetV2B0`-ViT model, and saves `models/ecovision_vit_best.keras`. |
| `EcoVisionAI_RAG_Pipeline.ipynb` | **Phase 2 (Notebook):** Loads the saved ViT model, scans barcodes/OCR, retrieves Indian SWM rules from FAISS, and generates disposal advice. |
| `app.py` | **Phase 2 (Web App):** Simple Streamlit interface to upload a waste image, choose condition & Indian State/Region, and get instant disposal instructions. |
| `swm_rules/swm_rules_india.txt` | Verified National (SWM Rules 2016 / PWM Rules 2016) & State-wise disposal rules across India. |
| `requirements.txt` | Python dependencies required to run both Phase 1 and Phase 2. |

> **Note on `.gitignore`:** Large datasets (`data/`), trained weights (`models/`), generated plots (`reports/`), and secrets (`.env`) are intentionally excluded from Git. Follow the steps below to set them up on any new laptop.

---

## How to Run on a New Laptop (Step-by-Step)

### Step 1: Clone the Repository
```bash
git clone <YOUR_GITHUB_REPO_URL>
cd quick-darwin
```

### Step 2: Install Python Dependencies
Python **3.10 – 3.12** is recommended (use a clean virtual environment or Conda environment):
```bash
pip install -r requirements.txt
```
*(Optional for packaging OCR text reading on Windows: install [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) to `C:\Program Files\Tesseract-OCR\`. The app still works cleanly without it.)*

### Step 3: Add Your Groq API Key (`.env`)
1. Create a free API key at [Groq Console](https://console.groq.com/).
2. Create a file named `.env` in the project root (`quick-darwin/.env`) and add:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ECOVISION_LLM_MODEL=openai/gpt-oss-20b
   ```
   *(You can also change `ECOVISION_LLM_MODEL` to any active model enabled on your Groq account, such as `openai/gpt-oss-120b` or `qwen/qwen3.8-27b`.)*

### Step 4: Get the Trained ViT Model (`models/`)
Because `models/` is ignored in `.gitignore`, choose **one** of these two options:

* **Option A — Automatic Training (No Extra Download Links Needed):**  
  Open **`EcoVisionAI_Vision_Pipeline.ipynb`** in VS Code / Jupyter (or Google Colab with a free T4 GPU) and click **Run All**.  
  It will automatically:
  1. Download the clean **TrashNet** dataset (~43 MB),
  2. Clean and split the images into `data/cleaned_trashnet/` (`train` / `val` / `test`),
  3. Train the `EfficientNetV2B0`-ViT model, and
  4. Save `models/ecovision_vit_best.keras` and `models/label_maps.json` automatically.

* **Option B — Pretrained Model Download (Skip Training):**  
  Download `ecovision_vit_best.keras` and `label_maps.json` from the project's **GitHub Releases** or shared drive link:  
  * **Download Link:** `<ADD_YOUR_GITHUB_RELEASE_OR_GOOGLE_DRIVE_LINK_HERE>`  
  Create a `models/` folder in the project root and place both files inside:
  ```text
  quick-darwin/
  └── models/
      ├── ecovision_vit_best.keras
      └── label_maps.json
  ```

### Step 5: Run EcoVisionAI

* **Option 1 — Launch the Streamlit Web App:**
  ```bash
  streamlit run app.py
  ```
  Upload any waste photo (`cardboard`, `glass`, `metal`, `paper`, `plastic`, or `trash`), choose **Waste Condition** (`Clean / Dry` or `Dirty / Food or Oil Residue`) and **State / Region**, and click **Classify & Get SWM Disposal Advice**.

* **Option 2 — Run the RAG Notebook Step-by-Step:**  
  Open **`EcoVisionAI_RAG_Pipeline.ipynb`** and click **Run All**.
