
# Film Investment Intelligence & Greenlight Dashboard

An interactive machine learning and business intelligence dashboard designed to explore historical film performance, predict box office revenue, classify financial risk and support film project screening.

## Project Overview

The project combines predictive analytics, financial scenario modelling and interactive data visualisation to explore decision-making in the film industry.

The dashboard analyses 4,850 historical film records and integrates revenue forecasting, risk classification and a composite greenlight scoring framework within a single analytical platform.

## Business Objectives

- Estimate potential box office revenue.
- Assess the probability of revenue falling below production budget.
- Compare conservative, expected and upside ROI scenarios.
- Evaluate historical market fit and project viability.
- Rank film candidates using a composite greenlight score.
- Present complex machine learning outputs through an accessible executive dashboard.

## Dashboard Features

### 1. Executive Overview

- Portfolio-level KPI monitoring
- Risk distribution analysis
- Historical greenlight score trends
- Ranked greenlight candidates

![Executive Overview](screenshots/Executive%20overview.png)

### 2. Financial & ROI Analysis

- Predicted revenue and production budget analysis
- Conservative, expected and upside ROI scenarios
- Interactive budget versus predicted revenue visualisation
- Median expected ROI analysis

![Financial and ROI Analysis](screenshots/Financial%20%26%20ROI%20analysis.png)

### 3. Risk & Greenlight Decisions

- Low, medium and high-risk classifications
- Interactive film comparison
- Ranked candidate explorer
- Market fit and loss probability analysis

![Risk and Greenlight](screenshots/Risk%20%26%20greenlight%20decisions.png)

### 4. Machine Learning Performance

- Revenue prediction evaluation
- Risk classification evaluation
- Greenlight scoring methodology
- Model assumptions and limitations

![Machine Learning Performance](screenshots/Machine%20learning%20performance.png)

## Technical Architecture

```mermaid
flowchart TD
    A[Historical Film Datasets] --> B[Data Cleaning and Integration]
    B --> C[Feature Engineering]
    C --> D[Data Preprocessing]
    D --> E[Revenue Regression Model]
    D --> F[Risk Classification Model]
    E --> G[ROI Scenario Modelling]
    F --> H[Loss Probability]
    G --> I[Greenlight Scoring Framework]
    H --> I
    J[Market Fit Proxy] --> I
    I --> K[Streamlit Dashboard]
```

## Machine Learning Methodology

### Data Preparation

- Multi-source dataset integration
- Missing-value handling
- Outlier treatment
- Numerical feature scaling
- Categorical feature encoding
- Logarithmic revenue and budget transformation
- Feature engineering

### Revenue Prediction

The revenue prediction model uses a Histogram Gradient Boosting Regressor to estimate film revenue from numerical and categorical features.

### Risk Classification

A Histogram Gradient Boosting Classifier estimates the probability of revenue falling below production budget.

Film records are classified into three categories:

| Risk Category | Estimated Loss Probability |
|---|---|
| Low | Up to 33% |
| Medium | Above 33% to 66% |
| High | Above 66% |

## Greenlight Scoring Framework

The composite greenlight score ranges from 0 to 100 and combines three weighted components.

| Component | Weight |
|---|---:|
| Expected ROI | 55% |
| Loss-risk score | 30% |
| Market fit proxy | 15% |

Higher scores indicate stronger model-based project screening results.

## Model Performance

The original pipeline uses an 80/20 train-test split.

| Evaluation Metric | Result |
|---|---:|
| Revenue Mean Absolute Error | $50.38M |
| Revenue R² (log scale) | 0.572 |
| Risk Classification ROC-AUC | 0.832 |
| Training Records | 2,617 |
| Testing Records | 655 |

Results represent the observed historical evaluation run and may vary across datasets and software versions.

## ROI Scenario Modelling

Three scenarios are generated using the predicted revenue:

| Scenario | Revenue Multiplier |
|---|---:|
| Conservative | 75% |
| Expected | 100% |
| Upside | 135% |

ROI is calculated as the difference between estimated gross revenue and production budget, divided by production budget.

These scenarios are illustrative modelling assumptions rather than statistical prediction intervals or estimates of net profit.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Application and analytical development |
| Pandas | Data transformation and analysis |
| NumPy | Numerical calculations |
| Scikit-learn | Machine learning |
| Streamlit | Interactive dashboard development |
| Plotly | Interactive data visualisation |
| CSS | Dashboard styling |
| GitHub | Version control and project documentation |

## Project Structure

```text
film-investment-intelligence/
├── .streamlit/
│   └── config.toml
├── screenshots/
├── data/
├── app_professional.py
├── model_pipeline.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/Nimesha27/film-investment-intelligence.git
cd film-investment-intelligence
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Prepare the datasets

Create a data directory containing the following datasets:

- tmdb_5000_movies.csv
- tmdb_5000_credits.csv
- tmdb_movies_data.csv
- dataset_1_collected_data.csv

Dataset redistribution is subject to the original source licences. The application requires these files to execute the complete data pipeline.

### 4. Launch the dashboard

```bash
python -m streamlit run app_professional.py
```

## Model Limitations

- The project uses historical film data.
- Features such as popularity, ratings and vote counts may contain post-release information.
- Historical evaluation does not establish prospective performance for unreleased films.
- The random train-test split may not reflect future market conditions.
- Market fit is an approximate proxy.
- Financial calculations exclude marketing, distribution and other operational costs.
- Greenlight scores are analytical screening indicators, not definitive investment recommendations.

## Future Enhancements

- Time-based model validation
- Pre-release feature modelling
- Feature importance and explainable AI
- Prediction uncertainty estimation
- Additional data sources
- Real-time film industry analytics
- Cloud deployment

## Author

**Sanduni Nimesha Gunasekara**

MSc Big Data Analytics | Data Analytics | Machine Learning | Business Intelligence
