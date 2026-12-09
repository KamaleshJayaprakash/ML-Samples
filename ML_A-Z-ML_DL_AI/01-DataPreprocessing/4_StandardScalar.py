# Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load the Iris dataset
df = pd.read_csv('D:/VsCodeProjects/ML-Samples/ML_A-Z-ML_DL_AI/DATA/iris.csv')

# Separate features and target
X = df.drop('target', axis=1)
Y = df['target']

# Split the dataset into an 80-20 training-test set
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
print('X_train : ', X_train)
print('X_test : ', X_test)
print('Y_train : ', Y_train)
print('Y_test : ', Y_test)

# Apply feature scaling on the training and test sets
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# Print the scaled training and test sets
print("Scaled Training Set:")
print(X_train)
print("\nScaled Test Set:")
print(X_test)