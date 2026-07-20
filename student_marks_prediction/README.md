# Student Marks Prediction Using Machine Learning

A beginner-friendly AI/ML mini project that predicts a student's marks based on
the number of study hours, using the **Linear Regression** algorithm.

## Project Description
This project demonstrates the basic concepts of Machine Learning: collecting
data, training a model, testing it, and making predictions.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Matplotlib (for visualization)

## Key Features
- Takes study hours as input
- Predicts expected marks
- Simple and beginner-friendly AI project
- Demonstrates supervised machine learning

## Project Structure
```
student_marks_prediction/
├── student_marks_predictor.py   # Main script (training + prediction)
├── study_hours_marks.csv        # Sample dataset
├── requirements.txt             # Python dependencies
├── README.md                    # This guide
└── .vscode/
    └── launch.json               # VS Code run configuration
```

---

## How to Run This Project (Step-by-Step)

### 1. Install Prerequisites
Make sure you have **Python 3.8+** installed. Check with:
```bash
python --version
```
If not installed, download it from https://www.python.org/downloads/
(On Windows, check "Add Python to PATH" during installation.)

Also install **VS Code** from https://code.visualstudio.com/, and install the
official **Python extension** (by Microsoft) from the Extensions panel inside
VS Code.

### 2. Extract the Project
Unzip the provided `student_marks_prediction.zip` file to any folder on your
computer.

### 3. Open the Project in VS Code
- Open VS Code
- Go to `File > Open Folder`
- Select the extracted `student_marks_prediction` folder

### 4. Create a Virtual Environment (Recommended)
Open the VS Code integrated terminal (`Terminal > New Terminal`) and run:

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 5. Install Dependencies
With the virtual environment active, run:
```bash
pip install -r requirements.txt
```

### 6. Run the Project
You have two options:

**Option A: Using the terminal**
```bash
python student_marks_predictor.py
```

**Option B: Using VS Code's Run button**
- Open `student_marks_predictor.py`
- Click the ▶ "Run Python File" button in the top-right corner
  (or press `F5` — this uses the included `.vscode/launch.json` config)

### 7. Using the Program
- The script will load the dataset, train the Linear Regression model, and
  print evaluation metrics (MAE, MSE, R² score) in the terminal.
- You'll be prompted to enter a number of study hours, e.g.:
  ```
  Enter study hours to predict marks: 6.5
  ```
- It will print the predicted marks for that input.
- A graph window will open showing the actual data points and the regression
  line. It's also saved as `prediction_plot.png` in the project folder.

---

## Learning Outcomes
- Understanding Machine Learning basics
- Working with datasets using Pandas
- Training and testing ML models with Scikit-learn
- Making predictions using a trained AI model
- Visualizing regression results with Matplotlib

## Possible Extensions (Optional Ideas)
- Add more features (e.g., attendance, assignment scores) for multiple
  linear regression
- Build a simple GUI or web app (Flask/Streamlit) around the model
- Try other algorithms (Polynomial Regression, Decision Trees) and compare
  results

## Project Level
Beginner (Mini Project)
