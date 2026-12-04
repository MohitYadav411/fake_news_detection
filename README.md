# 🛡️ FakeNewsAI — Fake News Detection System

An end-to-end **Machine Learning & Natural Language Processing (NLP)** web application that classifies news headlines, articles, and claims as **Real** or **Fake** with confidence scores, inference latency tracking, and a full relational audit trail.

Built with **Streamlit**, **Scikit-learn**, **PyTorch**, **Hugging Face Transformers**, **NLTK**, and **SQLite**, the system supports **11 trained AI models** organized into computational tiers plus a **Majority-Vote Ensemble**.

---

## 📑 Table of Contents

- [Key Features](#-key-features)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Setup & Installation](#-setup--installation)
- [Dataset & Model Training](#-dataset--model-training)
- [Running the Application & Tests](#-running-the-application--tests)
- [Database Schema Overview](#-database-schema-overview)
- [Model Performance Metrics](#-model-performance-metrics)
- [Known Limitations](#-known-limitations)
- [Authors](#-authors)

---

## ✨ Key Features

- **11 AI Models + Ensemble Voting:**
  - **Basic Tier:** Naive Bayes, Decision Tree, Logistic Regression, ALBERT
  - **Intermediate Tier:** Random Forest, Support Vector Machine (SVM), ELECTRA
  - **Hardcore Tier:** Bidirectional LSTM, BERT, DistilBERT, RoBERTa
  - **Ensemble:** Majority-vote consensus across all 11 models
- **User Authentication & Guest Mode:**
  - Clean **Login** and **Create Account** tabs on the main page (`PBKDF2-SHA256` salted password hashing).
  - User-specific **Prediction History** and CSV export.
  - **Continue as Guest** option for quick demos (prompts guests to log in when accessing Prediction History or Model Comparison).
- **Smart Input Validation:**
  - Automatically detects raw URLs (`http://`, `https://`, `www.`) and alerts users to paste article text.
  - Validates English-language input before running inference.
- **Admin Dashboard (`pages/admin.py`):**
  - Password-protected portal for reviewing borderline predictions (`confidence < 65%`), managing datasets, triggering model training, and viewing system logs.
- **Visual Analytics & Explainability:**
  - Model comparison charts, confusion matrices, ROC curves, top predictive features, and Real vs. Fake word clouds.

---

## 🧰 Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend / UI** | Streamlit, Custom Dark-Mode CSS |
| **NLP & Preprocessing** | NLTK (tokenization, stopwords, WordNet lemmatization), Regex |
| **Classical ML** | Scikit-learn (`TfidfVectorizer`, NB, DT, LR, RF, SVM), Joblib |
| **Deep Learning** | PyTorch (`LSTMClassifier`), Hugging Face Transformers (BERT, DistilBERT, RoBERTa, ALBERT, ELECTRA) |
| **Database** | SQLite (`data/app.db`) |
| **Visualization** | Matplotlib, Seaborn, WordCloud, Pandas, NumPy |

---

## 📁 Project Structure

```text
fake_news_detection/
├── app.py                     # Main Streamlit application (Auth, Check News, History, Comparison)
├── pages/
│   └── admin.py               # Admin Dashboard (Review queue, Datasets, Training, System Logs)
├── src/
│   ├── db.py                  # SQLite schema initialization & user authentication helpers
│   ├── preprocessing.py       # Text cleaning, stopword removal, lemmatization, language check
│   ├── features.py            # TF-IDF vectorization & artifact persistence
│   ├── train.py               # Classical ML training pipeline (--tier all)
│   ├── train_hardcore.py      # Deep learning training pipeline (LSTM & Transformers)
│   ├── predict.py             # Unified inference engine across all 11 models
│   ├── evaluate.py            # Accuracy, Precision, Recall, F1, Confusion Matrix
│   ├── history.py             # Query logging, FEATURE_VECTOR tracking, KPIs & CSV export
│   ├── views.py               # Shared Streamlit UI views & analytics charts
│   ├── analytics.py           # System event logging
│   └── ui_theme.py            # Custom dark-mode styling & badges
├── data/
│   ├── raw/                   # Real labeled datasets (Fake.csv, True.csv)
│   ├── synthetic/             # Demo-only synthetic data (never used for training)
│   └── app.db                 # SQLite database (auto-created on startup)
├── models/                    # Saved .joblib, .pt, Transformer weights & *_metrics.json
├── tests/                     # Unit and integration tests (pytest)
├── requirements.txt           # Python dependencies
└── README.md
```

---

## ⚙️ Setup & Installation

1. **Clone the repository** and navigate to the project root:
   ```bash
   git clone <your-repo-url>
   cd fake_news_detection
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Initialize the SQLite database:**
   ```bash
   python src/db.py
   ```

---

## 📊 Dataset & Model Training

The models are trained on the **ISOT / Kaggle "Fake and Real News Dataset"** (`data/raw/True.csv` and `data/raw/Fake.csv`). Place these files in `data/raw/` before training (do not commit large CSVs or model weights to version control).

1. **Train Classical ML Models** (Naive Bayes, Decision Tree, Logistic Regression, Random Forest, SVM):
   ```bash
   python src/train.py --tier all
   ```
   Saves `.joblib` model artifacts, `tfidf_vectorizer.joblib`, and evaluation metrics to `models/`.

2. **Train Deep Learning & Transformer Models** (LSTM, BERT, DistilBERT, RoBERTa, ALBERT, ELECTRA):
   ```bash
   python src/train_hardcore.py
   ```
   *Note: Training Transformer models is significantly faster on a CUDA-enabled GPU.*

---

## 🚀 Running the Application & Tests

Launch the Streamlit web app from the repository root:
```bash
streamlit run app.py
```

- **Local Access:** [http://localhost:8501](http://localhost:8501)
- **Network Access (other devices on the same Wi-Fi):** `http://<YOUR_COMPUTER_IP>:8501`

Run the test suite with:
```bash
pytest
```

---

## 🗄️ Database Schema Overview

All application data is stored in `data/app.db` across **9 relational tables**:

- `USER` — User accounts, roles (`admin`, `user`), and salted password hashes.
- `NEWS_QUERY` — Raw and preprocessed news text linked to `user_id`.
- `FEATURE_VECTOR` — Feature extraction method (`TF-IDF`, `LSTM Sequence`, `Transformer Tokenizer`) and `vector_ref`.
- `MODEL` — Registered models, tiers, and benchmark scores.
- `PREDICTION_RESULT` — Predicted label (`Real` / `Fake`), confidence %, status, and inference latency.
- `HISTORY_LOG` — Timestamped audit trail of predictions.
- `SYSTEM_LOG` — Application, predictor, and training event logs.
- `DATASET_METADATA` — Dataset record counts, splits, and file paths.
- `MODEL_VERSION` — Training run history and versioned metrics.

---

## 📈 Model Performance Metrics

Evaluated on the hold-out test set:

| Tier | Model | Accuracy | Precision | Recall | F1 Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Basic | Naive Bayes | 95.55% | 95.68% | 95.81% | 95.74% |
| Basic | Decision Tree | 99.61% | 99.81% | 99.43% | 99.62% |
| Basic | Logistic Regression | 99.26% | 99.32% | 99.28% | 99.30% |
| Intermediate | Random Forest | 99.63% | 99.77% | 99.52% | 99.64% |
| Intermediate | SVM | 99.41% | 99.42% | 99.45% | 99.43% |
| Hardcore | LSTM | 53.70% | 54.71% | 65.96% | 59.81% |
| Hardcore | BERT | 99.26% | 99.29% | 99.29% | 99.29% |

*(Note: The LSTM model was trained for a short duration on a smaller subset for demonstration; training for more epochs on a GPU improves its accuracy.)*

---

## ⚠️ Known Limitations

- **Text-Only Analysis:** Analyzes English text only; does not verify images, videos, or non-English articles.
- **Satire & Irony:** Lexical models can confuse intentional satire (e.g., *The Onion*) with malicious fake news.
- **No Live Web Fact-Checking:** Detects linguistic patterns learned from historical datasets rather than querying live external news APIs.
- **Short Inputs:** Very short inputs (e.g., single words) lack enough context for reliable classification.

---

## 👥 Authors

*Built as a final-year Bachelor's (BCA) data science project submitted to **Gujarat Technological University**.*  
**By Mohit, Shubham, Karan**
