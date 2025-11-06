import pandas as pd
import matplotlib.pyplot as plt
import math 
import random

# Simple Linear Regression
# y = a + bx


df = pd.DataFrame({
    'Feature1': (17,13,12,15,16,14,16,16,18,19),
    'Feature2': (94,73,59,80,93,85,66,79,77,91)})
print(df)

def linear_regression():
    pass
row_length=len(df)
print("Number of rows in the DataFrame:", row_length)
mean_X = df['Feature1'].mean()
mean_Y = df['Feature2'].mean()
print("Mean of Feature1:", mean_X)
print("Mean of Feature2:", mean_Y)

print()
t=[]
for i in range(row_length):
    x = (df['Feature1'][i]-mean_X)
    y = (df['Feature2'][i]-mean_Y)
    total = (x*y)
    t.append(total)
    
x = sum(t)
print("Covariance between Feature1 and Feature2:", x)

for i in range(row_length):
    x_diff = (df['Feature1'][i]-mean_X)**2
    t[i] = x_diff

std_dev_X = math.sqrt(sum(t)/row_length-1) 
print("Variance of Feature1:", sum(t))
for i in range(row_length):
    x_diff = (df['Feature2'][i]-mean_Y)**2
    t[i] = x_diff
print("Variance of Feature2:", sum(t).round(3))    
std_dev_Y = round(math.sqrt(sum(t)/row_length-1),3)
print()

# Slope of regression line (b)
# b = r * (std_dev_Y / std_dev_X)

# (std_dev_Y / std_dev_X)
print("Standard Deviation of Feature1:", std_dev_X)
print("Standard Deviation of Feature2:", std_dev_Y)

# r 
r = x/math.sqrt(sum(df['Feature1'].apply(lambda i : (i - mean_X)**2))*sum(t))
print("Correlation Coefficient (r):", r.round(3))    

# b 
b = r*(std_dev_Y / std_dev_X)
print("Slope of regression line (b):", b.round(3))
# a = y - bx
a = mean_Y - (b*mean_X)
print("Y-Intercept of regression line (a):", a.round(3))

x = round(random.uniform(min(df["Feature1"]),max(df["Feature1"])),0)
print("Varaible value of Feature1 (x):", x)
y = a + b*x
print()
print("Predicted values of Feature2 based on regression line:")
print(y.round(3))


# data visualization
plt.scatter(df['Feature1'], df['Feature2'], color='blue')
plt.plot(df['Feature1'], a + b*df['Feature1'], color='red')
plt.xlabel('Attitude')
plt.ylabel('Total Score')
plt.title('Simple Linear Regression')
plt.show()


linear_regression()
print()