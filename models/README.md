# models/

This directory holds trained model artifacts downloaded from Google Colab.

## Required files after running the training notebook:

| File | Size (approx) | Description |
|---|---|---|
| `efficientnet_plantvillage.pt` | ~20 MB | Trained EfficientNet-B0 weights |
| `faiss_index.bin` | ~1 MB | FAISS vector index for FAQ retrieval |
| `faq_chunks.pkl` | <1 MB | Serialized FAQ chunk list |
| `distilbert_qa/` | ~260 MB | Fine-tuned DistilBERT QA model directory |

## How to get these files

1. Open `notebooks/training_pipeline.ipynb` in Google Colab
2. Run all sections top-to-bottom (T4 GPU runtime)
3. All artifacts are auto-saved to `My Drive/crop_disease_artifacts/`
4. Download and place them in this `models/` directory
5. Run `streamlit run app/streamlit_app.py`

## Directory structure after download:
```
models/
├── efficientnet_plantvillage.pt
├── faiss_index.bin
├── faq_chunks.pkl
└── distilbert_qa/
    ├── config.json
    ├── pytorch_model.bin
    ├── tokenizer_config.json
    ├── vocab.txt
    └── tokenizer.json
```
