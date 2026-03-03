from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np

def evaluate_model(model, X_test, y_test):
    
    # Predictions
    y_pred = model.predict(X_test)

    # Metrics
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)

    print("Model Evaluation Results")
    print("------------------------")
    print(f"R2 Score : {r2}")
    print(f"MAE      : {mae}")
    print(f"MSE      : {mse}")
    print(f"RMSE     : {rmse}")

    return r2, mae, mse, rmse