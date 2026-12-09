# Importing the necessary libraries
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder


# Load the dataset
dataset = pd.read_csv('D:/VsCodeProjects/ML-Samples/ML_A-Z-ML_DL_AI/DATA/titanic.csv')

# Identify the categorical data
X = dataset.iloc[:, :-1]
y = dataset.iloc[:,-1]
print(X)
print(y)
print(dataset.columns)
categorical_features = ['Sex','Embarked','Pclass']

# Implement an instance of the ColumnTransformer class
ct = ColumnTransformer(transformers=[('encoder', OneHotEncoder(), categorical_features)], remainder='passthrough')

# Apply the fit_transform method on the instance of ColumnTransformer
dataset_ct = ct.fit_transform(dataset)

# Convert the output into a NumPy array
dataset_array = np.array(dataset_ct)
print(dataset_array)
transformed_df = pd.DataFrame(dataset_array)
print(transformed_df.columns)

# Use LabelEncoder to encode binary categorical data
le = LabelEncoder()
y = le.fit_transform(dataset['Survived'])

# Print the updated matrix of features and the dependent variable vector
print("Updated matrix of features: \n", dataset_array)
print("Updated matrix of features: \n", transformed_df)
print("Updated dependent variable vector: \n", y)
