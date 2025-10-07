#Steps of Machine Learning

#Gather the data and load into the program
#Data preprocessing - prepare the data for further machine learning projects (Prepare that data for different/future learnining projects) (Null values > Remove/replace | Numerical (Turning strings like yes or no into numerical values))
#Define Input and Output so basially just removing the unwanted rows and columns (eg. Parents/children abroad, remove it) then the important rows and columns that are over, try to split them into input and output.
#Split the data into two parts (Testing data and training data). 75-80% lets say goes to training the AI, so 20-25% will go to the testing of that AI 
#After that select the learning algorithm of the training of the model
#Then perform predictions and check if it's predictions match with the real result and calculate it's accuracy. Keep doing these steps until your AI becomes unimaginably smart.

import pandas as pd
import numpy as np

#input=features-x
#output=target-y

data=pd.read_csv("/Users/Tanishq/Desktop/Datascience/lesson7/CSVdata.csv")

print(data.info())

x=data.iloc[:,:-1].values #except last column
y=data.iloc[:,-1].values #ONLY the last column
print("input: ")

print(x)

print("output: ")
print(y) 
from sklearn.impute import SimpleImputer #Helps to replace the missing values with different values

imputer=SimpleImputer(missing_values=np.nan,strategy="mean") #initialising

x[:,1:3]=imputer.fit_transform(x[:,1:3]) #fit_transform = transfers the null values with the mean values
print(x)

from sklearn.preprocessing import LabelEncoder #transform the objective datatype (strings like true or false) into numerical values

le=LabelEncoder()

y=le.fit_transform(y)
print(y)

#scikit is a machine learning library
from sklearn.compose import ColumnTransformer #ColumnTransformer = makes a table of objective data into numerical data
from sklearn.preprocessing import OneHotEncoder #

ct=ColumnTransformer(transformers=[("encoder",OneHotEncoder(),[0])],remainder="passthrough") #transforming
x=pd.DataFrame(ct.fit_transform(x)) #fit our input data

print(x)

from sklearn.model_selection import train_test_split 

xtrain,xtest,ytrain,ytest=train_test_split(x,y,test_size=0.2,random_state=1)
print(xtrain.shape)
print(xtest.shape)
print(ytrain.shape)
print(ytest.shape)




