# airline-satisfaction-mining

# Airline Passenger Satisfaction Prediction

Mining and Predictive Analytics (COMP 30044.1), Middle East College, Fall 2026. Author: Mohsin Haidar Fuad.

## About the project

This project predicts whether an airline passenger will be satisfied or neutral/dissatisfied with their flight. It is a binary classification task that follows the CRISP-DM methodology: problem understanding, data understanding, data preparation, modelling, evaluation and deployment.

## Dataset

The data is the Airline Passenger Satisfaction dataset from Kaggle (teejmahal20). The training file used here has 103,904 passengers and 25 columns, including passenger details, flight details, 14 service ratings from 0 to 5, and the target column "satisfaction". Only Arrival Delay in Minutes has missing values (310 rows).

## What the notebook does

The notebook covers exploratory data analysis (graphs, correlation matrix, Pearson correlation and p-values), preprocessing (median imputation, label encoding, standard scaling), a comparison of alternative preprocessing methods using a baseline logistic regression, k-means clustering for passenger segments, and two tuned predictive models: logistic regression and random forest.

## Results

Random forest was the best model, with 96.28% accuracy, 96.88% precision, 94.45% recall, 95.65% F1 and 0.994 ROC-AUC on the test set. Logistic regression reached 87.67% accuracy and 85.54% F1. The most important features were online boarding, inflight wifi service, class and type of travel.

## Files

- `notebook.ipynb`: the full project notebook (rename if you changed it)
- `train.csv`: the dataset
- `app.py`: the Streamlit app that predicts satisfaction from passenger details
- `model.pkl`: a lighter random forest (100 trees, 95.32% test accuracy) saved for the app
- `requirements.txt`: the libraries the app needs

## Run it

Live app: PASTE YOUR STREAMLIT LINK HERE

To run locally, install the requirements with `pip install -r requirements.txt` and start the app with `streamlit run app.py`. To rerun the analysis, open the notebook in Google Colab, upload `train.csv`, and run the cells from top to bottom.
