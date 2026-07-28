# Titanic Survivors Predictor

## Description
This project predicts the survival of passengers on the Titanic using a machine learning model. The model is trained on the classic Titanic dataset, which contains information about passengers such as age, sex, class, fare, and family size. The goal is to predict whether a passenger survived (1) or did not survive (0) the sinking.

## Dataset
The dataset used is the Titanic dataset, stored in `data/Titanic-Dataset.csv`. It contains the following features:
- PassengerId: Unique ID for each passenger
- Survived: Survival status (0 = No, 1 = Yes)
- Pclass: Ticket class (1 = 1st, 2 = 2nd, 3 = 3rd)
- Name: Passenger's full name
- Sex: Gender
- Age: Age in years

- SibSp: Number of siblings/spouses aboard
- Parch: Number of parents/children aboard
- Ticket: Ticket number
- Fare: Passenger fare
- Cabin: Cabin number
- Embarked: Port of embarkation (C = Cherbourg, Q = Queenstown, S = Southampton)

## Installation
To run this project, you need to have Python installed along with the required libraries. You can install the dependencies using pip:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```

## Usage
1. Ensure you have the dataset `data/Titanic-Dataset.csv` in the project directory.
2. Run the training script:
   ```bash
   python src/train.py
   ```
3. The script will:
   - Load and preprocess the data (handle missing values, feature engineering)
   - Split the data into training and testing sets
   - Train a Random Forest Classifier
   - Evaluate the model's accuracy on the test set
   - Save the trained model to `model.joblib`

## Model Details
The model used is a Random Forest Classifier from scikit-learn. The following preprocessing steps are applied:
- Dropping rows with missing values
- Applying a logarithmic transformation to the Fare feature to reduce skewness
- Creating new features:
  - `family_size`: SibSp + Parch + 1 (the passenger themselves)
  - `fare_per_person`: Fare divided by family_size
- Selecting only numeric features for training

## Results
After training, the script prints the accuracy score on the test set. Typical accuracy ranges between 80% and 85%, depending on the random split of the data.

## Files
- `data/Titanic-Dataset.csv`: The dataset used for training and testing.
- `src/train.py`: The main script that loads data, trains the model, evaluates it, and saves the model.
- `model.joblib`: The trained Random Forest Classifier model (generated after running `train.py`).
- `README.md`: This file.

## License
This project is provided for educational purposes.