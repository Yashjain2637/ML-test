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


from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


ohe = OneHotEncoder(drop = 'first' , sparse_output = False )
x_train_s_sm_reg = ohe.fit_transform(x_train[['sex' , 'smoker','region']])
x_test_s_sm_reg = ohe.fit_transform(x_test[['sex','smoker','region']])
print(x_train_s_sm_reg.shape)


x_train_age_bmi_children = x_train.drop(columns =['smoker', 'region','sex']).values
x_test_age_bmi_children = x_test.drop(columns =['smoker', 'region','sex']).values
print(x_train_age_bmi_children.shape)


x_train_transform = np.concatenate((x_train_age_bmi_children ,x_train_s_sm_reg) , axis = 1)
print(x_train_transform.shape)



transformers = ColumnTransformer(transformers=[
    ('pf1',OneHotEncoder(sparse_output=False, drop='first'),['sex','smoker','region'])
],remainder='passthrough')

print(transformers.fit_transform(x_train).shape)
