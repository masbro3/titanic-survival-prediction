#  Titanic Survival Prediction

A machine learning project that predicts whether a Titanic passenger survived, using Python, pandas, and scikit-learn (Random Forest). Built as a practice project to learn the basics of data cleaning and classification.

##  Results
- Accuracy: **82.12%** on a held-out test set (80/20 split)
- Includes a confusion matrix and classification report

##  What it does
- Cleans the data (drops unused columns, fills missing `Age` and `Embarked` values)
- Encodes text columns (`Sex`, `Embarked`) into numbers
- Trains a `RandomForestClassifier`
- Evaluates the model and predicts survival for a custom passenger

##  Getting Started

### Prerequisites
- Python 3.x

### Installation
1. Clone this repository:
   ```bash
   git clone https://github.com/masbro3/titanic-survival-prediction.git
   cd titanic-survival-prediction
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Download `train.csv` from the Kaggle competition [Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic/data) and place it in the project folder.
4. Run:
   ```bash
   python titanic_model.py
   ```

##  Workflow
1. Load and clean data with pandas
2. Split into train and test sets
3. Train a Random Forest model
4. Evaluate with accuracy, confusion matrix, and classification report
5. Predict on new passenger data

##  What I Learned
- Data cleaning and feature encoding with pandas
- Training and evaluating a classifier with scikit-learn
- Reading a confusion matrix and classification report

##  Author
[@masbro3](https://github.com/masbro3)