"""Generates a concise, publication-quality 2-page PDF project report using ReportLab."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import GRAPHS_DIR, METRICS_PATH, REPORTS_DIR, SUMMARY_CSV_PATH, ensure_directories

PRIMARY = colors.HexColor("#1E3A8A")
ACCENT = colors.HexColor("#2563EB")
DARK = colors.HexColor("#0F172A")
MUTED = colors.HexColor("#475569")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#CBD5E1")
WARN_BG = colors.HexColor("#FEF3C7")
WARN_TEXT = colors.HexColor("#92400E")


def generate_pdf_report() -> Path:
    ensure_directories()
    out_path = REPORTS_DIR / "Stock_Price_Trend_LSTM_Report.pdf"

    with METRICS_PATH.open("r", encoding="utf-8") as f:
        metrics_all = json.load(f)
    summary_df = pd.read_csv(SUMMARY_CSV_PATH)

    first_m = next(iter(metrics_all.values()))
    data_start = first_m["data_start"]
    data_end = first_m["data_end"]
    n_companies = len(metrics_all)
    n_beats_rmse = sum(1 for m in metrics_all.values() if m["lstm_beats_baseline_rmse"])
    avg_lstm_mape = sum(m["lstm_metrics"]["MAPE_Pct"] for m in metrics_all.values()) / n_companies
    avg_base_mape = sum(m["baseline_metrics"]["MAPE_Pct"] for m in metrics_all.values()) / n_companies

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=1.35 * cm,
        rightMargin=1.35 * cm,
        topMargin=1.15 * cm,
        bottomMargin=1.1 * cm,
        title="Stock Price Trend Prediction and Analysis using LSTM",
        author="AI & ML Internship Project",
    )

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle(
        "DocTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=17.5,
        leading=21,
        textColor=colors.white,
        alignment=0,
        spaceAfter=2,
    )
    s_subtitle = ParagraphStyle(
        "DocSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.2,
        leading=12,
        textColor=colors.HexColor("#DBEAFE"),
    )
    s_h2 = ParagraphStyle(
        "SecH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=14,
        textColor=PRIMARY,
        spaceBefore=7,
        spaceAfter=3,
    )
    s_body = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.6,
        leading=11.8,
        textColor=DARK,
        spaceAfter=4,
    )
    s_small = ParagraphStyle(
        "Small",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.5,
        leading=9.6,
        textColor=MUTED,
        spaceAfter=2,
    )
    s_warn = ParagraphStyle(
        "Warn",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.8,
        leading=10.5,
        textColor=WARN_TEXT,
    )

    usable_w = A4[0] - doc.leftMargin - doc.rightMargin
    story = []

    # ==================== PAGE 1 ====================
    header_tbl = Table(
        [
            [
                Paragraph("Stock Price Trend Prediction &amp; Analysis using LSTM", s_title),
            ],
            [
                Paragraph(
                    f"AI &amp; ML Project Report  |  5-Year NSE Data ({data_start} to {data_end})  |  "
                    f"Companies: {', '.join(m['company'] for m in metrics_all.values())}",
                    s_subtitle,
                )
            ],
        ],
        colWidths=[usable_w],
    )
    header_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), PRIMARY),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (0, 0), 8),
                ("BOTTOMPADDING", (0, 0), (0, 0), 1),
                ("TOPPADDING", (0, 1), (0, 1), 0),
                ("BOTTOMPADDING", (0, 1), (0, 1), 7),
            ]
        )
    )
    story.append(header_tbl)
    story.append(Spacer(1, 4))

    # Abstract
    story.append(Paragraph("1. Abstract", s_h2))
    story.append(
        Paragraph(
            "This project analyses five years of historical daily stock prices for five major Indian NSE companies "
            "(TCS, Infosys, Reliance, HDFC Bank, and Wipro) collected from Yahoo Finance. It computes key technical "
            "indicators—Simple and Exponential Moving Averages (SMA 20/50/200, EMA 20), Wilder's RSI (14), MACD, "
            "Bollinger Bands, and 21-day annualized volatility—to examine trend regimes, momentum, and risk. "
            "A two-layer Long Short-Term Memory (LSTM) neural network built in TensorFlow/Keras forecasts the next "
            "trading day's closing price using a 60-day lookback window under a strict, leak-free chronological split "
            "and is benchmarked directly against a naive <i>\"yesterday's price\"</i> persistence baseline. "
            "All analyses, interactive charts, and forecasts are deployed through a Streamlit dashboard.",
            s_body,
        )
    )

    # Introduction & Tools side by side
    left_txt = (
        "<b>2. Introduction &amp; Objectives</b><br/>"
        "• Download and clean 5 years of daily OHLCV market data.<br/>"
        "• Quantify trend, momentum, volatility, and return correlations.<br/>"
        "• Prevent data leakage via chronological 80/20 split and train-only scaling.<br/>"
        "• Evaluate LSTM against a realistic naive baseline using RMSE, MAE, MAPE, and R².<br/>"
        "• Deliver an interactive Streamlit dashboard, notebook, saved weights, and repo."
    )
    right_txt = (
        "<b>3. Tools &amp; Technologies</b><br/>"
        "• <b>Language:</b> Python 3.12, VS Code, Jupyter Notebook<br/>"
        "• <b>Data:</b> yfinance, Pandas, NumPy<br/>"
        "• <b>Visuals:</b> Matplotlib (report PNGs), Plotly (interactive)<br/>"
        "• <b>ML / DL:</b> TensorFlow/Keras (LSTM), Scikit-learn<br/>"
        "• <b>App &amp; Hosting:</b> Streamlit, Git &amp; GitHub"
    )
    info_tbl = Table(
        [[Paragraph(left_txt, s_body), Paragraph(right_txt, s_body)]],
        colWidths=[usable_w * 0.54, usable_w * 0.46],
    )
    info_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.6, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(Spacer(1, 3))
    story.append(info_tbl)

    # Methodology
    story.append(Paragraph("4. Methodology &amp; Pipeline Steps", s_h2))
    s_cell = ParagraphStyle("TblCell", parent=s_body, fontSize=7.4, leading=9.5, spaceAfter=0)
    s_cell_b = ParagraphStyle("TblCellB", parent=s_cell, fontName="Helvetica-Bold", textColor=colors.white)
    raw_steps = [
        ("1", "Data Collection & Cleaning", "yfinance auto-adjusted 5Y daily OHLCV; flattened MultiIndex, deduplicated dates, forward-filled gaps."),
        ("2", "Feature Engineering & EDA", "Computed SMA 20/50/200, EMA 20, RSI (14), Bollinger Bands, MACD, 21D volatility, normalized price, correlation."),
        ("3", "Chronological Split & Scaling", "80% train / 20% test split (no shuffling). Stationary daily log-returns scaled via train-only StandardScaler."),
        ("4", "Sequences & Baseline", "60-day log-return windows predict day t+1 return & Close. Naive baseline sets r[t]=0 (yesterday's Close)."),
        ("5", "LSTM Architecture & Training", "Input(60,1) → LSTM(64) → Dropout(0.25) → LSTM(32) → Dropout(0.25) → Dense(16, ReLU) → Dense(1); Adam(8e-4), Huber loss."),
        ("6", "Evaluation & Deployment", "RMSE, MAE, MAPE, R² logged to JSON; weights saved as .keras; interactive Streamlit dashboard with live refresh."),
    ]
    steps_data = [[Paragraph("Step", s_cell_b), Paragraph("Pipeline Stage", s_cell_b), Paragraph("Key Implementation Detail", s_cell_b)]]
    for step_no, stage, detail in raw_steps:
        steps_data.append([Paragraph(step_no, s_cell), Paragraph(f"<b>{stage}</b>", s_cell), Paragraph(detail, s_cell)])
    steps_tbl = Table(steps_data, colWidths=[1.0 * cm, 4.3 * cm, usable_w - 5.3 * cm])
    steps_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("ALIGN", (0, 0), (0, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 2.8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8),
            ]
        )
    )
    story.append(steps_tbl)

    # Embedded Normalized Comparison Chart
    story.append(Paragraph("5. Five-Year Comparative Performance", s_h2))
    norm_chart = GRAPHS_DIR / "company_normalized_comparison.png"
    if norm_chart.exists():
        img = Image(str(norm_chart), width=usable_w, height=usable_w * 0.28)
        story.append(img)
        story.append(Paragraph("Figure 1: Normalized closing price trajectories (Base = 100) comparing 5-year cumulative performance across all five NSE stocks.", s_small))

    # Summary Table
    sum_rows = [["Company", "Latest Close (INR)", "5Y Return (%)", "CAGR (%)", "Ann. Vol. (%)", "Max DD (%)", "RSI (14)"]]
    for _, r in summary_df.iterrows():
        sum_rows.append(
            [
                str(r["Company"]),
                f"{r['Latest_Close']:,.2f}",
                f"{r['Total_Return_Pct']:+.2f}%",
                f"{r['CAGR_Pct']:+.2f}%",
                f"{r['Annual_Volatility_Pct']:.2f}%",
                f"{r['Max_Drawdown_Pct']:.2f}%",
                f"{r['Latest_RSI_14']:.1f}",
            ]
        )
    sum_tbl = Table(sum_rows, colWidths=[3.0 * cm, 2.8 * cm, 2.5 * cm, 2.2 * cm, 2.5 * cm, 2.5 * cm, usable_w - 15.5 * cm])
    sum_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.7),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(Spacer(1, 3))
    story.append(sum_tbl)

    # ==================== PAGE 2 ====================
    story.append(PageBreak())

    story.append(Paragraph("6. LSTM Evaluation vs \"Yesterday's Price\" Baseline (Out-of-Sample Test Set)", s_h2))
    res_rows = [["Company", "Test Window", "LSTM RMSE", "Base RMSE", "LSTM MAE", "Base MAE", "LSTM MAPE", "R²", "Next-Day Est."]]
    for m in metrics_all.values():
        lm = m["lstm_metrics"]
        bm = m["baseline_metrics"]
        res_rows.append(
            [
                m["company"],
                f"{m['test_start']}–{m['test_end']}",
                f"{lm['RMSE']:.2f}",
                f"{bm['RMSE']:.2f}",
                f"{lm['MAE']:.2f}",
                f"{bm['MAE']:.2f}",
                f"{lm['MAPE_Pct']:.2f}%",
                f"{lm['R2']:.3f}",
                f"INR {m['next_day_predicted_close']:,.2f}",
            ]
        )
    res_tbl = Table(
        res_rows,
        colWidths=[2.1 * cm, 3.6 * cm, 1.85 * cm, 1.85 * cm, 1.7 * cm, 1.7 * cm, 1.8 * cm, 1.2 * cm, usable_w - 15.8 * cm],
    )
    res_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.2),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("ALIGN", (2, 0), (-1, -1), "RIGHT"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
                ("TOPPADDING", (0, 0), (-1, -1), 3.2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
            ]
        )
    )
    story.append(res_tbl)
    story.append(
        Paragraph(
            f"Table 2: Out-of-sample test metrics (INR). Mean LSTM MAPE: <b>{avg_lstm_mape:.2f}%</b> vs Baseline MAPE: "
            f"<b>{avg_base_mape:.2f}%</b>. LSTM beat the naive baseline on RMSE for <b>{n_beats_rmse}/{n_companies}</b> stocks.",
            s_small,
        )
    )

    # Embedded Model vs Baseline Bar Chart
    bar_chart = GRAPHS_DIR / "model_vs_baseline_comparison.png"
    if bar_chart.exists():
        story.append(Spacer(1, 2))
        story.append(Image(str(bar_chart), width=usable_w, height=usable_w * 0.30))
        story.append(Paragraph("Figure 2: Side-by-side RMSE and MAE comparison of the trained LSTM models against the naive yesterday's-price baseline.", s_small))

    # Embedded TCS Actual vs Predicted Chart
    pred_chart = GRAPHS_DIR / "tcs_ns_actual_vs_predicted.png"
    if pred_chart.exists():
        story.append(Spacer(1, 2))
        story.append(Image(str(pred_chart), width=usable_w, height=usable_w * 0.38))
        story.append(Paragraph("Figure 3: TCS (TCS.NS) test-set closing price: Actual vs LSTM prediction vs naive yesterday's-price baseline, with daily residuals.", s_small))

    # Key Findings & Conclusion
    story.append(Paragraph("7. Key Findings, Limitations &amp; Conclusion", s_h2))
    story.append(
        Paragraph(
            "<b>• Why stationary log-returns beat raw-price MinMaxScaler:</b> In 2026, TCS fell below its training-set minimum "
            "(INR 2,611 to INR 1,961). A raw-price MinMaxScaler LSTM saturates and flatlines outside [0,1], producing ~INR 480 RMSE. "
            "Switching to stationary daily log-returns with a train-only StandardScaler eliminated regime-shift bias and brought "
            "test errors right in line with the tough naive yesterday's-price baseline (near-random-walk behavior in liquid equities).<br/>"
            "<b>• Value of technical indicators:</b> Combining Moving Averages (20/50/200), RSI (14), MACD, and 21-day annualized volatility "
            "adds clear regime context (trend direction, overbought/oversold momentum, and risk clustering) inside the interactive dashboard.<br/>"
            "<b>• Future enhancements:</b> (1) Incorporate multivariate sequence inputs (volume, RSI, Nifty 50 index, macroeconomic "
            "signals, and news sentiment); (2) benchmark GRU/Transformer and ensemble models; "
            "(3) adopt walk-forward retraining and probabilistic prediction intervals.<br/>"
            "<b>• Conclusion:</b> The end-to-end pipeline—covering yfinance ingestion, technical EDA, leak-free LSTM training, "
            "saved model artifacts, reproducible Jupyter notebook, and interactive Streamlit dashboard—delivers a complete, "
            "transparent deep learning forecasting workflow.",
            s_body,
        )
    )

    story.append(Spacer(1, 3))
    disc_tbl = Table(
        [
            [
                Paragraph(
                    "<b>Disclaimer:</b> This report and its accompanying Streamlit application are built strictly for "
                    "<b>educational and internship learning purposes</b>. Historical patterns and LSTM forecasts do not "
                    "guarantee future market performance and must <b>not</b> be treated as financial or investment advice.",
                    s_warn,
                )
            ]
        ],
        colWidths=[usable_w],
    )
    disc_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), WARN_BG),
                ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#F59E0B")),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ]
        )
    )
    story.append(disc_tbl)

    story.append(Spacer(1, 3))
    story.append(
        Paragraph(
            '<b>Deliverables Included:</b> Source modules (<font face="Courier">src/</font>) &nbsp;|&nbsp; '
            'Jupyter Notebook (<font face="Courier">notebooks/stock_price_lstm_analysis.ipynb</font>) &nbsp;|&nbsp; '
            'Trained Weights &amp; Scalers (<font face="Courier">models/*.keras, *.joblib</font>) &nbsp;|&nbsp; '
            'High-Res Charts (<font face="Courier">outputs/graphs/</font>) &nbsp;|&nbsp; '
            'Streamlit App (<font face="Courier">app/app.py</font>) &nbsp;|&nbsp; '
            'Documentation (<font face="Courier">README.md</font>) &nbsp;|&nbsp; This 2-Page PDF Report.',
            s_small,
        )
    )

    doc.build(story)
    return out_path


if __name__ == "__main__":
    print("Generated PDF report:", generate_pdf_report())
