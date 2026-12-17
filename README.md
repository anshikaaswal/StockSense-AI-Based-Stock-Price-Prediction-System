# StockSense – AI-Based Stock Price Prediction System

> Predict the next trading day's closing price of **Reliance Industries Limited (NSE: RELIANCE.NS)** using historical market data and machine learning.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)
- [Pipeline Overview](#pipeline-overview)
- [Configuration](#configuration)
- [Testing](#testing)
- [Roadmap](#roadmap)
- [License](#license)

---

## 🎯 Overview

StockSense is an end-to-end machine learning system that forecasts the next trading day's closing price for RELIANCE.NS. The pipeline is modular and separated into distinct concerns:

1. **Data Collection** – Download historical OHLCV data from Yahoo Finance
2. **Preprocessing** – Clean data, handle missing values, split train/test
3. **Feature Engineering** – Create technical indicators (SMA, EMA, RSI, MACD, Bollinger Bands), lag features, and rolling statistics
4. **Model Training** – Train an XGBoost regressor with optional hyperparameter tuning
5. **Evaluation** – Compute regression metrics (MAE, RMSE, MAPE, R²) and generate visualizations
6. **Prediction** – Forecast the next day's closing price using the trained model

---

## 🛠 Technology Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.10+ |
| Data Manipulation | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Model Serialization | Joblib |
| Data Collection | yfinance |
| Visualization | Plotly |
| Application | Streamlit |
| Configuration | PyYAML |
| Testing | Pytest |
| Environment | python-dotenv |

---

## 📁 Project Structure

```
StockSense-AI-Based-Stock-Price-Prediction-System/
├── data/
│   ├── raw/               # Raw OHLCV data from yfinance
│   ├── processed/         # Cleaned and feature-engineered data
│   └── external/          # External data sources
├── models/
│   ├── trained/           # Serialized XGBoost models (.pkl)
│   └── metadata/          # Training metadata and hyperparameters
├── visualizations/
│   ├── price_charts/
│   ├── feature_importance/
│   └── evaluation/
├── src/
│   ├── __init__.py
│   ├── data_collection.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── evaluation.py
│   ├── prediction.py
│   └── utils.py
├── app/
│   ├── main.py
│   ├── components/
│   └── pages/
├── config/
│   ├── config.yaml
│   └── logging.yaml
├── notebooks/
├── scripts/
│   ├── run_pipeline.py
│   └── download_data.py
├── tests/
│   ├── __init__.py
│   ├── test_data_collection.py
│   ├── test_preprocessing.py
│   ├── test_feature_engineering.py
│   ├── test_model_training.py
│   └── test_evaluation.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
└── LICENSE
```

---

## 🚀 Setup & Installation

### 1. Clone the Repository

```bash
git clone https://github.com/anshikaaswal/StockSense-AI-Based-Stock-Price-Prediction-System.git
cd StockSense-AI-Based-Stock-Price-Prediction-System
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment

```bash
cp .env.example .env
# Edit .env with your preferred settings
```

---

## 💻 Usage

### Option A: Run the Full Training Pipeline

```bash
python scripts/run_pipeline.py
```

This will:
1. Download RELIANCE.NS data from yfinance
2. Clean and split the data
3. Engineer technical features
4. Train an XGBoost model
5. Evaluate and save metrics + visualizations

### Option B: Download Data Only

```bash
python scripts/download_data.py
```

### Option C: Launch the Streamlit Dashboard

```bash
streamlit run app/main.py
```

Then navigate to `http://localhost:8501` in your browser.

### Option D: Run Unit Tests

```bash
pytest tests/
```

---

## 🔄 Pipeline Overview

| Stage | Module | Input | Output |
|-------|--------|-------|--------|
| Data Collection | `src/data_collection.py` | yfinance API | `data/raw/reliance_raw.csv` |
| Preprocessing | `src/preprocessing.py` | Raw CSV | `data/processed/train.csv`, `test.csv` |
| Feature Engineering | `src/feature_engineering.py` | Clean data | `X_train.csv`, `y_train.csv`, `X_test.csv`, `y_test.csv` |
| Model Training | `src/model_training.py` | Features + Target | `models/trained/xgboost_reliance.pkl` |
| Evaluation | `src/evaluation.py` | Model predictions | Metrics + `visualizations/evaluation/` |
| Prediction | `src/prediction.py` | Trained model + latest data | Next-day closing price |

---

## ⚙️ Configuration

Edit `config/config.yaml` to adjust:

- **Data settings**: Ticker symbol, date range
- **Preprocessing**: Train/test split ratio, random state
- **Feature engineering**: SMA/EMA windows, RSI period, lag periods
- **Model**: XGBoost hyperparameters, tuning toggle
- **Evaluation**: Metrics to compute, plot saving

Logging is configured in `config/logging.yaml`.

---

## 🧪 Testing

Unit tests are located in the `tests/` directory, one test file per source module:

```bash
# Run all tests
pytest tests/

# Run with verbose output
pytest tests/ -v

# Run a specific test file
pytest tests/test_preprocessing.py -v
```

---

## 🗺 Roadmap

- [ ] Integrate real-time prediction via Streamlit UI
- [ ] Add walk-forward backtesting
- [ ] Include NSE sectoral indices (NIFTY 50, BANKNIFTY) as features
- [ ] Add sentiment analysis from financial news
- [ ] Dockerize the application
- [ ] Deploy to Streamlit Cloud / AWS

---

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## 🤝 Contributing

Contributions are welcome! Please open an issue or submit a pull request.

---

**Built with ❤️ using Python, XGBoost, and Streamlit**
