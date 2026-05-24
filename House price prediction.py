
import pandas as pd
import matplotlib.pyplot as plt     
import seaborn as sns               


# Step 2: Load Dataset
# Make sure CSV file is in same folder
dataframe = pd.read_csv("House price prediction.csv")

# Display first few rows
print("First 5 rows of dataset:")
print(dataframe.head())

# Show dataset size (rows, columns)
print("\nDataset Shape:")
print(dataframe.shape)

# Show column names
print("\nColumn Names:")
print(dataframe.columns)


# Step 3: Dataset Information
# Shows datatype, non-null values, memory usage
print("\nDataset Summary:")
dataframe.info()


# Step 4: Check Missing Values
# Identify if any column has null values
print("\nChecking Missing Values:")
print(dataframe.isnull().sum())


# Step 5: Handle Missing Values
# Drop columns that are entirely missing (e.g., Unnamed columns)
dataframe = dataframe.dropna(axis=1, how='all')
# Replace missing numeric values with column mean
dataframe = dataframe.fillna(dataframe.mean(numeric_only=True))

print("\nMissing Values After Cleaning:")
print(dataframe.isnull().sum())


# ================================
# UNIVARIATE ANALYSIS (Single Column)
# ================================

# Step 6: Distribution of House Prices
plt.figure(figsize=(6,4))
plt.hist(dataframe["median_house_value"], bins=20)
plt.title("Median House Value Distribution")
plt.xlabel("House Value")
plt.ylabel("Frequency")
plt.show()


# Step 7: Distribution of Income
plt.figure(figsize=(6,4))
plt.hist(dataframe["median_income"], bins=20)
plt.title("Median Income Distribution")
plt.xlabel("Income")
plt.ylabel("Frequency")
plt.show()


# Step 8: Housing Age Distribution
plt.figure(figsize=(6,4))
plt.hist(dataframe["housing_median_age"], bins=20)
plt.title("Housing Median Age Distribution")
plt.show()


# Step 9: Total Rooms Distribution
plt.figure(figsize=(6,4))
plt.hist(dataframe["total_rooms"], bins=20)
plt.title("Total Rooms Distribution")
plt.show()


# Step 10: Total Bedrooms Distribution
plt.figure(figsize=(6,4))
plt.hist(dataframe["total_bedrooms"], bins=20)
plt.title("Total Bedrooms Distribution")
plt.show()


# Step 11: Population Distribution
plt.figure(figsize=(6,4))
plt.hist(dataframe["population"], bins=20)
plt.title("Population Distribution")
plt.show()


# Step 12: Households Distribution
plt.figure(figsize=(6,4))
plt.hist(dataframe["households"], bins=20)
plt.title("Households Distribution")
plt.show()


# ================================
# BIVARIATE ANALYSIS (Relation Between 2 Variables)
# ================================

# Step 13: Income vs House Value
# Shows how income affects house price
plt.figure(figsize=(8,5))
sns.scatterplot(x="median_income", y="median_house_value", data=dataframe)
plt.title("Income vs House Value")
plt.xlabel("Median Income")
plt.ylabel("House Value")
plt.show()


# Step 14: Location Analysis
# Shows geographical distribution of houses
plt.figure(figsize=(8,5))
sns.scatterplot(x="longitude", y="latitude", data=dataframe)
plt.title("House Locations (Longitude vs Latitude)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.show()


# ================================
# MULTIVARIATE ANALYSIS
# ================================

# Step 15: Correlation Heatmap
# Shows relationship between all numerical columns
plt.figure(figsize=(8,6))

# Select only numeric columns
numeric_data = dataframe.select_dtypes(include=['float64','int64'])

# Plot heatmap
sns.heatmap(numeric_data.corr(), annot=True, cmap="coolwarm")

plt.title("Correlation Heatmap of Housing Data")
plt.show()


# ================================
# PREDICTIVE MODELING (REGRESSION)
# ================================

# Step 16: Prepare Data & Train Regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

print("\n--- Regression Model (Predicting House Value) ---")

# Use numeric data from earlier, drop the target to get features
X = numeric_data.drop(columns=['median_house_value'])
y = numeric_data['median_house_value']

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a Linear Regression model
reg_model = LinearRegression()
reg_model.fit(X_train, y_train)

# Make predictions
y_pred_reg = reg_model.predict(X_test)

# Evaluate the model
print("Mean Squared Error:", mean_squared_error(y_test, y_pred_reg))
print("R-squared:", r2_score(y_test, y_pred_reg))


# ================================
# PREDICTIVE MODELING (CLASSIFICATION)
# ================================

# Step 17: Prepare Data & Train Classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

print("\n--- Classification Model (High vs Low House Value) ---")

# Convert target to categories: 1 if above median price, else 0
median_value_threshold = numeric_data['median_house_value'].median()
y_class = (numeric_data['median_house_value'] > median_value_threshold).astype(int)

# Split the dataset for classification
Xc_train, Xc_test, yc_train, yc_test = train_test_split(X, y_class, test_size=0.2, random_state=42)

# Train a Random Forest Classifier
clf_model = RandomForestClassifier(random_state=42, n_estimators=100)
clf_model.fit(Xc_train, yc_train)

# Make predictions
y_pred_clf = clf_model.predict(Xc_test)

# Evaluate the model
print("Accuracy:", accuracy_score(yc_test, y_pred_clf))
print("\nClassification Report:\n", classification_report(yc_test, y_pred_clf))



