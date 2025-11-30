import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import os

def run_house_price_prediction():
    file_path = 'train.csv'
    if not os.path.exists(file_path):
        print("🚨 Error: 'train.csv' not found.")
        print("Please ensure the file, downloaded from the Kaggle link, is in the same directory as this script.")
        return

    try:
        data = pd.read_csv(file_path)
    except Exception as e:
        print(f"🚨 Error loading data: {e}")
        return    
    features = ['GrLivArea', 'BedroomAbvGr', 'FullBath']
    target = 'SalePrice'

    X = data[features]
    y = data[target]
    X = X.fillna(X.mean())
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    print("\n" + "="*50)
    print(" LINEAR REGRESSION MODEL RESULTS ")
    print("="*50)
    print("\n## Model Coefficients")
    print("-" * 25)

    for feature, coef in zip(features, model.coef_):
        print(f"  {feature:<15}: ${coef:,.2f}")
    print(f"  {'Intercept':<15}: ${model.intercept_:,.2f}")

    print("\n## Evaluation on Test Data (20%)")
    print("-" * 35)
    print(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}")
    print(f"R-squared (R²): {r2:.4f} (Proportion of variance explained)")
    
    print("\n---")
    
  
    sample_house = pd.DataFrame({
        'GrLivArea': [2000],   
        'BedroomAbvGr': [3],   
        'FullBath': [2]       
    })
    predicted_price = model.predict(sample_house)[0]
    
    print("## Example Prediction")
    print(f"Predicting price for a 2,000 sq ft, 3-bed, 2-bath house:")
    print(f"Predicted Price: ${predicted_price:,.2f}")
    print("="*50)

if __name__ == "__main__":
    run_house_price_prediction()