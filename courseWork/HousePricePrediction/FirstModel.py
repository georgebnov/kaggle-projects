import os
import pandas as pd
import kagglehub
from datetime import datetime


#data_dir = kagglehub.dataset_download("dansbecker/melbourne-housing-snapshot")
#print("Dataset dir:", data_dir, "\nFiles:", os.listdir(data_dir))

melbourne_data = pd.read_csv("/Users/george/programming/kaggle/courseWork/HousePricePrediction/melb_data.csv")
# melbourne_data.columns -> will give out the columns
# print(melbourne_data.columns)

#to drop na values we do -> melbourne_data.dropna(axis=0) I still dont knwo what the axis are doing but whatever
melbourne_data = melbourne_data.dropna(axis=0)

#selecting prediction target (most of the times "y" cause linear algebra) We save price as thats what we are lookign for and want to predict
y = melbourne_data.Price

#chosing features which will be used to make the prediction, (determine the price in our case), we can save them like an array
melbourne_features = ['Rooms', 'Bathroom', 'Landsize', 'Lattitude', 'Longtitude']

#so again as linear algebra this data is called "x"
x = melbourne_data[melbourne_features]

#if we describe it:
print(x.describe())

#but we can also use .head() to get the first couple of rows of the data
print(x.head())

'''
Now the steps to building the model:
1) Define: What type of model will it be? A decision tree? Some other type of model? Some other parameters of the model type are specified too.
2) Fit: Capture patterns from provided data. This is the heart of modeling.
3) Predict: Just what it sounds like
4) Evaluate: Determine how accurate the model's predictions are.
'''

#Example of define:
from sklearn.tree import DecisionTreeRegressor

# Define model. Specify a number for random_state to ensure same results each run
melbourne_model = DecisionTreeRegressor(random_state=1)

# Fit model
melbourne_model.fit(x, y)

#Random States alows some randomness in the model training. Specifying a number for "random_state" will ensure the same result in each run
#In practice we also like to test our predictive model on actual data that we have to see how the prediciton is working:

print("Making predictions for the following 5 houses:")
print(x.head())
print("The predictions are")
print(melbourne_model.predict(x.head()))