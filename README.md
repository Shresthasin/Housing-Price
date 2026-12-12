# Kathmandu Valley House Price Estimator

An end-to-end Machine Learning project that estimates residential property prices across Kathmandu Valley, Nepal.

This project cleans messy Nepali property listings, performs exploratory data analysis, compares multiple regression models, and deploys the final model through a **FastAPI backend** and **Streamlit frontend**.

Each prediction includes:
- Estimated property price in NPR.
- An 80% prediction range.
- Similar historical property listings.
- Feature-level price adjustments.
- A plain-English explanation of the prediction.

---

## Results at a Glance

| Metric | Result |
|---|---:|
| Raw listings | 2,211 |
| Cleaned listings | 938 |
| Final model | Linear Regression (Log-transformed target) |
| 5-Fold Cross-Validation R² | 0.74 ± 0.05 |
| Baseline R² (Land Area Only) | 0.64 |
| Test Set R² | 0.82 |
| Median Test Error | 14% |
| Predictions within 20% error | 65% |
| Predictions within 30% error | 82% |
| 80% Prediction Range Coverage | 84% |

**Model selection:** Linear Regression was selected for its competitive performance, simplicity, and interpretability.

> **Note:** The test set performed better than cross-validation. Since the baseline also performed better on the test split, cross-validation provides a more reliable estimate of generalization performance.

---

## Dataset

- **Source:** Kaggle
- **Collection period:** April 2020
- **Geographical coverage:** Nepal
- **Target variable:** Property asking price (NPR)

The original dataset contained 2,211 property listings.

Two other datasets were investigated but excluded:

- A dataset with only 37 records.
- A dataset with 1,000 records across five cities, where land cost per square foot was identical within each city, suggesting generated data rather than authentic listings.

The final dataset focuses on houses for sale in Kathmandu, Lalitpur, and Bhaktapur.

The original file is not included in this repository. To rerun the cleaning
notebook, download it from Kaggle (link below) and place it in `data/raw/`.
The cleaned dataset used by the model and the API is in `data/processed/`.

**Note:** The model uses historical asking prices from 2020, not actual transaction prices or current market values.

---

## Data Cleaning and Preprocessing

Data cleaning was implemented in `src/cleaning.py` and explored in `notebooks/01_explore_raw_data.ipynb`.

### Cleaning Pipeline

| Processing Step | Remaining Listings |
|---|---:|
| Original dataset | 2,211 |
| Kathmandu, Lalitpur and Bhaktapur | 2,000 |
| Houses for sale only | 967 |
| Removed 4 impossible prices | 963 |
| Removed unreadable land areas and land-only listing | 957 |
| Removed implausible price-per-aana listings | **938** |

### Key Preprocessing Decisions

- Converted land measurements from Aana, Ropani, Paisa, Daam, Dhur and square feet into Aana.
- Handled traditional Ropani-Aana-Paisa-Daam measurements.
- Used price per Aana to identify implausible listings.
- Treated zero values in bedrooms, bathrooms and road width as missing values.
- Created a `road_width_missing` indicator.
- Converted road widths from meters to feet.
- Extracted neighborhoods from property addresses.
- Grouped neighborhoods with fewer than five listings into `other`.
- Excluded columns with excessive missing values or limited predictive value.
- Performed imputation, scaling and categorical encoding inside the Scikit-learn pipeline to prevent data leakage.

---

## Exploratory Data Analysis

The exploratory analysis investigated:

- Property price distributions.
- Land area and property price relationships.
- Neighborhood-level price differences.
- Road width and price-per-aana relationships.
- Missing values and unusual observations.
- Relationships between property characteristics and asking prices.

Land area was identified as the strongest individual predictor of property prices.

---

## Model Development

The cleaned dataset was divided into:

- **Training set:** 750 listings (80%).
- **Test set:** 188 listings (20%).

Multiple regression algorithms were evaluated using 5-fold cross-validation.

The target variable was log-transformed to handle the skewed distribution of property prices.

### Model Comparison

| Model | Cross-Validation R² | RMSE (Log) |
|---|---:|---:|
| Mean Baseline | -0.01 | 0.62 |
| Land Area Only | 0.64 ± 0.05 | 0.37 |
| KNN (k=7) | 0.65 ± 0.05 | 0.37 |
| Random Forest | 0.72 ± 0.04 | 0.32 |
| Gradient Boosting | 0.74 ± 0.04 | 0.31 |
| **Linear Regression** | **0.74 ± 0.05** | **0.31** |

### Why Linear Regression?

Linear Regression was selected because:

- It achieved competitive cross-validation performance.
- Its coefficients provide interpretable feature-level explanations.
- Individual feature adjustments can be calculated directly.
- It is simpler to maintain and deploy.

### Feature Importance and Ablation

| Features Included | Cross-Validation R² |
|---|---:|
| All features | 0.741 |
| Without facing direction | 0.738 |
| Without neighborhood | 0.727 |
| Without categorical features | 0.717 |

Land area dominates price prediction, while neighborhood and road type provide additional predictive information.

Facing direction contributes very little to model performance.

These relationships describe patterns in historical listings, not proven causes of property prices.

---

## Application Architecture

The application separates data processing, model training, prediction services and frontend functionality.

### Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Database Analysis | SQL |
| Backend | FastAPI |
| Frontend | Streamlit |
| Model Serialization | Joblib |
| Local LLM | Ollama (Llama 3.2) |
| Version Control | Git, GitHub |

---

## FastAPI Backend

The FastAPI backend loads the trained model once and exposes endpoints for predictions, health checks and explanations.

### API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Checks API availability |
| `/choices` | GET | Returns available cities, neighborhoods and road types |
| `/predict` | POST | Generates a property price estimate |
| `/explain` | POST | Returns a prediction with a written explanation |

### Example Request

```json
{
  "land_aana": 4,
  "city": "Kathmandu",
  "neighborhood": "Budhanilkantha",
  "road_type": "Blacktopped",
  "road_width_ft": 13,
  "bedrooms": 5,
  "bathrooms": 4,
  "floors": 3,
  "parking": 1
}
```

### Example Response

```json
{
  "estimate_npr": 26484874,
  "low_npr": 19506956,
  "high_npr": 35970112,
  "drivers": [
    {
      "feature": "land area",
      "value": "4 aana",
      "effect_pct": -16.3
    }
  ],
  "comparables": ["..."],
  "notes": []
}
```

### API Features

- Input validation and clear error messages.
- Support for optional property attributes.
- Consistent preprocessing between training and prediction.
- Automatic missing-value handling.
- Prediction ranges based on observed model errors.
- Similar property retrieval from historical listings.

---

## Explainable Predictions

A key feature of this project is generating understandable explanations without allowing an LLM to invent information about property prices.

The application separates factual calculations from natural-language generation.

### How It Works

**1. Programmatic Calculations**

Python generates all factual information:

- Estimated property price.
- Lower and upper prediction boundaries.
- Feature adjustments calculated from model coefficients.
- Three similar historical property listings.
- Comparisons between the estimated price and comparable listings.

**2. LLM-Generated Introduction**

Ollama running Llama 3.2 generates a short, two-to-three-sentence introduction.

The LLM receives only property details and the largest calculated adjustments. It does not calculate prices or determine feature effects.

**3. Grounding and Validation**

- A validation check rejects introductions containing unsupported numerical values.
- If the LLM is unavailable or fails validation, the application returns the factual explanation without the generated introduction.

This approach keeps numerical explanations deterministic while using an LLM for natural-language presentation.

---

## Streamlit Frontend

The Streamlit application provides an interactive interface for estimating property prices.

### Features

- Enter land area in Aana, Ropani or square feet.
- Select city and neighborhood.
- Provide optional property details.
- View estimated property prices in NPR.
- See lower and upper prediction ranges.
- Understand which features influence the estimate.
- Explore similar historical property listings.
- Read automatically generated explanations.

Optional fields can be left blank. Missing values are handled by the preprocessing pipeline, although predictions become less specific when information is unavailable.

The application also includes API connection handling and retry logic.

---

## Installation and Setup

### Prerequisites

- Python 3.10+
- Git
- pip

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git

cd YOUR-REPOSITORY
```

### 2. Create a Virtual Environment

```bash
python3 -m venv venv

source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the FastAPI Backend

```bash
uvicorn api.main:app --reload
```

API URL: `http://127.0.0.1:8000`

Interactive API documentation: `http://127.0.0.1:8000/docs`

### 5. Run the Streamlit Frontend

Open another terminal, activate the virtual environment and execute:

```bash
streamlit run app/streamlit_app.py
```

Application URL: `http://localhost:8501`

### 6. Optional: Enable LLM Explanations

Install Ollama and download the Llama 3.2 model:

```bash
ollama pull llama3.2
```

Keep Ollama running while using the application.

The estimator works without Ollama. Only the automatically generated introductory text will be unavailable.

**Compatibility:** The model was serialized using Scikit-learn 1.7.2. Use the pinned dependency versions in `requirements.txt`.

---

## Project Structure

```
├── data/
│   ├── raw/          original Kaggle file (not included, see Dataset)
│   └── processed/    cleaned dataset used by the model and the API
├── notebooks/        cleaning, EDA, SQL analysis and modeling
├── src/cleaning.py   area-unit conversion
├── models/           saved model, prediction-range factors, explanation data
├── api/              FastAPI service and explanation logic
├── app/              Streamlit app
└── requirements.txt
```

## Limitations

- **Historical data:** Uses April 2020 asking prices, not current market prices.
- **Limited dataset:** Only 938 listings remained after cleaning.
- **Uneven geographical coverage:** Bhaktapur contains only 25 listings, making predictions less reliable.
- **Asking prices:** Listed prices may differ from actual transaction prices.
- **Outliers:** Some expensive commercial locations, including Newroad and Durbarmarg, were excluded.
- **Data quality:** Some incorrectly categorized land or rental listings may remain.
- **Prediction errors:** Approximately 18% of test predictions had errors greater than 30%.
- **Regression limitations:** The model tends to overestimate cheaper properties and underestimate more expensive properties.
- **Location limitations:** No geographical coordinates were available, so location is represented using neighborhood labels.
- **Feature interpretation:** Model adjustments describe statistical relationships, not proven causes of property prices.

---

## Future Improvements

- Collect more recent Kathmandu Valley property listings.
- Incorporate geographical coordinates and distances to the Ring Road and city center.
- Increase the number of listings from underrepresented neighborhoods.
- Explore additional feature engineering and nonlinear regression models.
- Retrain the model without facing direction.
- Integrate Gemini or OpenAI as alternative LLM explanation providers.
- Deploy the FastAPI backend and Streamlit frontend for public access.

---

## Dataset Attribution

- **Dataset:** Nepali Housing Price Dataset
- **Author:** Sagyam Thapa
- **Platform:** Kaggle
- **Source:** [Nepali Housing Price Dataset on Kaggle](https://www.kaggle.com/datasets/sagyamthapa/nepali-housing-price-dataset/data)

The dataset was collected in April 2020 and contains historical property asking prices. Refer to the original dataset license for usage and redistribution conditions.



