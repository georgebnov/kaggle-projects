import os
import pandas as pd
import kagglehub
from datetime import datetime

from learntools.core import binder
binder.bind(globals())
from learntools.machine_learning.ex2 import *
print("Setup Complete")

#data_dir = kagglehub.dataset_download("dansbecker/home-data-for-ml-course")
#print("Dataset dir:", data_dir, "\nFiles:", os.listdir(data_dir))


home_data = pd.read_csv("/Users/george/programming/kaggle/courseWork/HousePricePrediction/train.csv")

summary = home_data.describe()
print(summary)

# What is the average lot size (rounded to nearest integer)?
avg_lot_area = round(summary.loc['mean', 'LotArea'])
print('avg lot area =', avg_lot_area)

# As of today, how old is the newest home (current year - the date in which it was built)
current_date_time = datetime.now()
print(current_date_time)
newest_home_age = current_date_time.year - round(summary.loc['max', 'YearBuilt'])
print('newest home age =', newest_home_age)