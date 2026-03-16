# 🛡️ FakeGuard — AI Fake Review & Spam Detector

## Project Structure

```
ml_project/
├── app.py                          # Streamlit entry point
├── requirements.txt
├── setup.py
├── artifacts/                      # Auto-generated outputs
│   ├── raw_reviews.csv
│   └── model_report.json
├── notebook/data/                  # Exploration notebooks
├── src/
│   ├── __init__.py
│   ├── logger.py                   # Centralized logging
│   ├── exception.py                # Custom exception handler
│   ├── utils.py                    # Shared helpers (patterns, sentiment, stats)
│   ├── components/
│   │   ├── __init__.py
│   │   ├── data_ingestion.py       # Load CSV / demo data
│   │   ├── data_transformation.py  # Feature extraction (spam, fake, anomaly)
│   │   └── model_trainer.py        # Threshold-based verdict + report
│   └── pipeline/
│       ├── __init__.py
│       ├── predict_pipeline.py     # Single review inference
│       └── train_pipeline.py       # Batch CSV analysis
└── logs/                           # Auto-generated log files
```

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
``` 