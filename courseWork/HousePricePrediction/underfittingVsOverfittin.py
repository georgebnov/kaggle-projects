#When model performs very well on the training data set, but then poorly on the testing set, then it's overfit, as it's too specific for that training data.
#Whcih it shouldnt be perfect, witht eh training data, as the traingin data might have some biases. It needs to be genreral.
#But on the other side, the too general makes it underfit, not predicting well at all, because the groups are WAY too general.

#so for Decision trees, if we decided to let the model to create more leafes or "groups" then we move more from the underfitted to overfitted.

# Data Loading Code Runs At This Point
import pandas as pd
    
# Load data
melbourne_file_path = '/Users/george/programming/kaggle/courseWork/HousePricePrediction/melb_data.csv'
melbourne_data = pd.read_csv(melbourne_file_path) 
# Filter rows with missing values
filtered_melbourne_data = melbourne_data.dropna(axis=0)
# Choose target and features
y = filtered_melbourne_data.Price
melbourne_features = ['Rooms', 'Bathroom', 'Landsize', 'BuildingArea', 
                        'YearBuilt', 'Lattitude', 'Longtitude']
X = filtered_melbourne_data[melbourne_features]

from sklearn.model_selection import train_test_split

# split data into training and validation data, for both features and target
train_X, val_X, train_y, val_y = train_test_split(X, y,random_state = 0)

from sklearn.metrics import mean_absolute_error
from sklearn.tree import DecisionTreeRegressor

def get_mae(max_leaf_nodes, train_X, val_X, train_y, val_y):
    model = DecisionTreeRegressor(max_leaf_nodes=max_leaf_nodes, random_state=0)
    model.fit(train_X, train_y)
    preds_val = model.predict(val_X)
    mae = mean_absolute_error(val_y, preds_val)
    return(mae)

# compare MAE with differing values of max_leaf_nodes
for max_leaf_nodes in [5, 50, 500, 5000]:
    my_mae = get_mae(max_leaf_nodes, train_X, val_X, train_y, val_y)
    print("Max leaf nodes: %d  \t\t Mean Absolute Error:  %d" %(max_leaf_nodes, my_mae))

#When you found the leafs or the epochs that is the best fitted. you can use it to train on it using ALL the data. Making the model even better.
#in our case our model performed the best at 500 meaning that, now we can do:

model = DecisionTreeRegressor(max_leaf_nodes=100, random_state=0)
model.fit(X, y)
preds_val = model.predict(X)
mae = mean_absolute_error(y, preds_val)
print(mae)

#this system improve model accuracy from error of 243495 to ~195149 dropped by 50k down. Which is AMAZING!