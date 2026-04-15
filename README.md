# Crop Disease Prediction and Advisory System

This project is an end-to-end crop disease assistant that combines:

1. Image-based disease classification from leaf photos.
2. Text-based advisory generation using retrieval-augmented generation (RAG).
3. A unified Streamlit interface for diagnosis and agronomy guidance.

The application is designed to run locally for inference after model artifacts are prepared.

## Key Features

- Leaf disease classification using an EfficientNet-B0 vision model.
- Retrieval pipeline using DistilBERT embeddings and FAISS vector search.
- Intent-aware query handling for treatment, prevention, management, and cause questions.
- Gemini-based response generation when API credentials are available.
- Safe fallback to extractive QA when Gemini is unavailable.
- Confidence-aware response fusion between vision and advisory outputs.

## System Architecture

```text
Leaf Image
  -> Vision Pipeline (EfficientNet-B0)
  -> Disease Label + Confidence

User Query
  -> Intent Classifier
  -> Text Embedding (DistilBERT)
  -> FAISS Retrieval
  -> Context Assembly
  -> LLM Generation (Gemini) or QA Fallback

Vision Result + NLP Result
  -> Fusion Layer
  -> Final Response in Streamlit UI
```

## Project Structure

```text
Crop-Disease-Prediction/
├── app/
│   ├── streamlit_app.py
│   └── components/
│       ├── chat_interface.py
│       └── image_uploader.py
├── data/
│   └── faq/
│       └── crop_faq.json
├── models/
│   ├── README.md
│   ├── efficientnet_plantvillage.pt
│   ├── faiss_index.bin
│   ├── faq_chunks.pkl
│   └── distilbert_qa/
├── notebooks/
│   └── training_pipeline.ipynb
├── src/
│   ├── fusion/
│   │   └── fusion_layer.py
│   ├── nlp/
│   │   ├── embedder.py
│   │   ├── intent_classifier.py
│   │   ├── llm_generator.py
│   │   ├── rag_pipeline.py
│   │   ├── reader.py
│   │   └── retriever.py
│   ├── utils/
│   │   ├── config.py
│   │   └── logger.py
│   └── vision/
│       ├── model.py
│       ├── predictor.py
│       └── transforms.py
├── .env
├── .env.example
├── requirements.txt
└── README.md
```

## Technology Stack

- Python 3.10+
- PyTorch and Torchvision for vision modeling
- Transformers and Sentence-Transformers for NLP representation
- FAISS (CPU) for dense retrieval
- Streamlit for web application interface
- Google Gemini API (`google-generativeai`) for generated advisory responses
- Matplotlib, Seaborn, Pandas, NumPy, Scikit-learn for analysis and training support

## Models and Artifacts

### Vision

- Model: EfficientNet-B0
- Dataset: PlantVillage
- Classes: 38 crop disease/healthy classes
- Artifact: `models/efficientnet_plantvillage.pt`

### NLP / RAG

- Embedder: DistilBERT base uncased (`distilbert-base-uncased`)
- Retriever store: FAISS index (`models/faiss_index.bin`)
- Knowledge chunks: pickled FAQ chunks (`models/faq_chunks.pkl`)
- QA fallback model: DistilBERT SQuAD-style QA (`models/distilbert_qa/`)

### Generation

- Primary answer mode: Gemini generation using retrieved context
- Fallback mode: extractive QA if Gemini dependency, API key, or model access is unavailable

## Metrics and Evaluation

The training and evaluation workflow is implemented in `notebooks/training_pipeline.ipynb`.

Tracked metrics include:

- Training loss and validation loss
- Training accuracy and validation accuracy
- Best validation accuracy checkpoint selection
- Multi-epoch history across both training phases

For production reporting, record your final values from notebook outputs and add them to this section.

Suggested reporting template:

- Best validation accuracy: `<value>`
- Final training accuracy: `<value>`
- Final validation loss: `<value>`
- Dataset split: `<train/val/test details>`
- Hardware/runtime: `<example: Colab T4>`

## Configuration

Environment variables are loaded from `.env` via `python-dotenv`.

Important variables:

- `MODEL_DIR` (default: `models`)
- `LOG_LEVEL` (default: `INFO`)
- `CONFIDENCE_THRESHOLD` (default: `0.4`)
- `FAISS_TOP_K` (default: `3`)
- `GEMINI_API_KEY` (required for LLM generation path)

Example `.env`:

```env
MODEL_DIR=models
LOG_LEVEL=INFO
CONFIDENCE_THRESHOLD=0.4
FAISS_TOP_K=3
GEMINI_API_KEY=your_key_here
```

## Installation and Setup

### 1. Clone and create environment

```bash
git clone <your-repository-url>
cd Crop-Disease-Prediction
python -m venv venv
```

On Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment

Create `.env` in project root and set at least:

```env
GEMINI_API_KEY=your_key_here
```

If no key is provided, the app still works using QA fallback.

### 4. Prepare model artifacts

Run the notebook `notebooks/training_pipeline.ipynb` in Colab and place generated artifacts in `models/`.

### 5. Run the application

```bash
streamlit run app/streamlit_app.py
```

## Runtime Behavior

- If vision confidence is low, the UI warns users to verify diagnosis.
- If retrieval returns no chunks above threshold, a no-match response is shown.
- If Gemini generation fails, the system logs the error and falls back to QA.
- Chat answers are cached for repeated queries to improve responsiveness.

## Troubleshooting

- `ModuleNotFoundError`: ensure the correct virtual environment is active and dependencies are installed.
- Missing models/artifacts: verify files in `models/` match expected names.
- Gemini errors (404 or auth): check `GEMINI_API_KEY`, account model access, and package compatibility.
- Repeated stale responses: clear chat history and restart Streamlit after major code changes.

## Future Improvements

- Migrate from deprecated `google.generativeai` to the latest Gemini SDK client.
- Add explicit test split metrics to README from notebook runs.
- Expand FAQ knowledge base for better retrieval diversity.
- Add automated evaluation suite for intent-specific question quality.
