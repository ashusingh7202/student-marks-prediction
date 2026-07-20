"""
Student Marks Prediction Using Machine Learning
-------------------------------------------------
A beginner-friendly AI/ML mini project that predicts a student's marks
based on the number of study hours, using Linear Regression.

Technologies: Python, Pandas, Scikit-learn, Matplotlib
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def load_data(csv_path="study_hours_marks.csv"):
    """Step 1: Data Collection - Load the dataset from a CSV file."""
    data = pd.read_csv(csv_path)
    print("Dataset loaded successfully!")
    print(data.head(), "\n")
    return data


def train_model(data):
    """Step 2: Prepare data and train a Linear Regression model."""
    X = data[["Hours"]]   # Feature (independent variable)
    y = data["Marks"]     # Target (dependent variable)

    # Split data into training and testing sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Create and train the Linear Regression model
    model = LinearRegression(fit_intercept=False)
    model.fit(X_train, y_train)

    print("Model training complete!")
    print(f"Coefficient (slope): {model.coef_[0]:.2f}")
    print(f"Intercept: {model.intercept_:.2f}\n")

    return model, X_train, X_test, y_train, y_test


def evaluate_model(model, X_test, y_test):
    """Step 3: Evaluate the model's performance on test data."""
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("Model Evaluation on Test Data:")
    print(f"Mean Absolute Error (MAE): {mae:.2f}")
    print(f"Mean Squared Error (MSE): {mse:.2f}")
    print(f"R^2 Score: {r2:.2f}\n")

    return y_pred


def predict_marks(model, hours):
    """Step 4: Predict marks for a given number of study hours."""
    predicted = model.predict([[hours]])[0]
    predicted = max(0, min(100, predicted))  # keep result within 0-100
    print()
    print(f"Predicted marks for {hours} study hours: {predicted:.2f}")
    return predicted


def plot_results(data, model):
    """Step 5: Visualize the regression line against actual data points."""
    plt.figure(figsize=(8, 5))
    plt.scatter(data["Hours"], data["Marks"], color="blue", label="Actual Data")
    plt.plot(data["Hours"], model.predict(data[["Hours"]]), color="red", label="Regression Line")
    plt.title("Student Marks Prediction - Study Hours vs Marks")
    plt.xlabel("Study Hours")
    plt.ylabel("Marks")
    plt.legend()
    plt.grid(True)
    plt.savefig("prediction_plot.png")
    print("\nPlot saved as 'prediction_plot.png'")
    plt.show()


def main():
    print("=" * 55)
    print(" STUDENT MARKS PREDICTION USING MACHINE LEARNING")
    print("=" * 55, "\n")

    # Step 1: Load data
    data = load_data()

    # Step 2: Train model
    model, X_train, X_test, y_train, y_test = train_model(data)

    # Step 3: Evaluate model
    evaluate_model(model, X_test, y_test)

    # Step 4: Predict marks for custom user input
    try:
        user_hours = float(input("Enter study hours (Per day) to predict marks: "))
        predict_marks(model, user_hours)
    except ValueError:
        print("Invalid input. Using a default value of 5 study hours.")
        predict_marks(model, 5)

    # Step 5: Visualize results
    plot_results(data, model)


if __name__ == "__main__":
    main()
