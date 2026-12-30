"""Project configuration: paths, tickers, and model hyperparameters."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
GRAPHS_DIR = OUTPUTS_DIR / "graphs"
REPORTS_DIR = BASE_DIR / "reports"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

METRICS_PATH = MODELS_DIR / "model_metrics.json"
SUMMARY_CSV_PATH = PROCESSED_DATA_DIR / "company_summary.csv"

# 5 NSE large-cap companies (featured: TCS, Infosys, Reliance + HDFC Bank, Wipro)
COMPANIES: dict[str, dict[str, str]] = {
    "TCS.NS": {"name": "TCS", "full_name": "Tata Consultancy Services", "sector": "IT Services"},
    "INFY.NS": {"name": "Infosys", "full_name": "Infosys Limited", "sector": "IT Services"},
    "RELIANCE.NS": {"name": "Reliance", "full_name": "Reliance Industries", "sector": "Energy & Conglomerate"},
    "HDFCBANK.NS": {"name": "HDFC Bank", "full_name": "HDFC Bank Limited", "sector": "Banking & Finance"},
    "WIPRO.NS": {"name": "Wipro", "full_name": "Wipro Limited", "sector": "IT Services"},
}

HISTORY_YEARS = 5
TRAIN_SPLIT_RATIO = 0.80
LOOKBACK_WINDOW = 60
LSTM_EPOCHS = 25
LSTM_BATCH_SIZE = 32
RANDOM_SEED = 42


def ticker_slug(ticker: str) -> str:
    """Convert a Yahoo Finance ticker like 'TCS.NS' into a safe filename slug."""
    return ticker.lower().replace(".", "_").replace("^", "").replace("-", "_")


def ensure_directories() -> None:
    """Create all required project directories if they do not already exist."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        GRAPHS_DIR,
        REPORTS_DIR,
        NOTEBOOKS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
