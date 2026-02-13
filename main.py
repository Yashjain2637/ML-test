import pandas as pd
import numpy as np

df=pd.read_csv("C:\\Users\\Lenovo\\Desktop\\ml-test\\insurance - insurance.csv")
print(df.head(3))

print(df.isna().sum())

x=df.drop(columns=['charges'])
y=df['charges']

from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)
print(df.shape)
print(x_train.shape)
print(x_test.shape)
print(y_train.shape)
print(y_test.shape)
