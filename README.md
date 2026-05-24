# House Price Prediction

A machine learning project that performs data cleaning, exploratory data analysis (EDA), regression, and classification on California housing data.

## Project Overview

This project analyzes housing data features to:
1. Conduct univariate, bivariate, and multivariate analysis of features.
2. Build a **Linear Regression** model to predict house values (`median_house_value`).
3. Build a **Random Forest Classifier** to classify houses as "High Value" (above median price) or "Low Value".

## Dataset

The analysis is performed on housing dataset containing the following attributes:
- `longitude` / `latitude`: Geographical location of the households.
- `housing_median_age`: Median age of households in a block.
- `total_rooms` / `total_bedrooms`: Count of rooms and bedrooms in a block.
- `population` / `households`: Population count and number of households.
- `median_income`: Median income of households in a block (in tens of thousands of USD).
- `median_house_value`: Median house value in a block (Target variable for regression).

## Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/shekhda-shubham/House-price-prediction.git
   cd House-price-prediction
   ```

2. **Set up virtual environment**:
   ```bash
   python -m venv venv
   ```

3. **Activate the environment**:
   - **Windows (CMD)**:
     ```cmd
     venv\Scripts\activate.bat
     ```
   - **Windows (PowerShell)**:
     ```powershell
     venv\Scripts\Activate.ps1
     ```
   - **macOS/Linux**:
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the analysis and train the models:
```bash
python "House price prediction.py"
```

To run the interactive notebook:
```bash
jupyter notebook "House price prediction.ipynb"
```

## Model Results

- **Linear Regression R²**: `~0.636`
- **Random Forest Classifier Accuracy**: `~0.825`
