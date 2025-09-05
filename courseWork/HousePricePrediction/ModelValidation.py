# Data Loading Code Hidden Here
import pandas as pd

# Load data
melbourne_file_path = "/Users/george/programming/kaggle/courseWork/HousePricePrediction/melb_data.csv"
melbourne_data = pd.read_csv(melbourne_file_path) 
# Filter rows with missing price values
filtered_melbourne_data = melbourne_data.dropna(axis=0)
# Choose target and features
y = filtered_melbourne_data.Price
melbourne_features = ['Rooms', 'Bathroom', 'Landsize', 'BuildingArea', 
                        'YearBuilt', 'Lattitude', 'Longtitude']
X = filtered_melbourne_data[melbourne_features]

from sklearn.tree import DecisionTreeRegressor
# Define model
melbourne_model = DecisionTreeRegressor()
# Fit model
melbourne_model.fit(X, y)

#Mean Absolute Error(MAE) = error=actual−predicted, and taking the absolute value and finding the average of all the absolute values, we could infer how accurate is our model

from sklearn.metrics import mean_absolute_error

predicted_home_prices = melbourne_model.predict(X)
mean_absolute_error(y, predicted_home_prices)
print(mean_absolute_error(y, predicted_home_prices)) #this answer gives out: 434.71594577146544

#problem wiht this: "In-Sample" Scores. This means that we are comparing the error on the same dataset we used for training. Meaning that it could perform well on this data
#because it found a pattern like "green doors" are more expensive, but in real life it might not be the case. So when it sees new data it might not perform well at all!
#So solution is to split the data to:  training data and testing data. Trainign data the one it will train on, testing - data it never seen and accuracy comes from that

from sklearn.model_selection import train_test_split

# split data into training and validation data, for both features and target
# The split is based on a random number generator. Supplying a numeric value to
# the random_state argument guarantees we get the same split every time we
# run this script.
train_X, val_X, train_y, val_y = train_test_split(X, y, random_state = 0)
# Define model
melbourne_model = DecisionTreeRegressor()
# Fit model
melbourne_model.fit(train_X, train_y)

# get predicted prices on validation data
val_predictions = melbourne_model.predict(val_X)
print(mean_absolute_error(val_y, val_predictions)) #this answer give us: 258797.24402840543 <- big change from 434...

