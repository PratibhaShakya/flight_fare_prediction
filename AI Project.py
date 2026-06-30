import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

data = pd.read_csv('minidataset.csv')
cleandata = data.dropna()
le_class = LabelEncoder()
le_stops = LabelEncoder()
cleandata['Class'] = le_class.fit_transform(cleandata['Class'])
cleandata['Stops'] = le_class.fit_transform(cleandata['Stops'])

dummy = ['Airline', 'Flight_Code', 'Source', 'Destination']
cleandata = pd.get_dummies(cleandata, columns=dummy, drop_first=True)
X = cleandata.drop(['Fare'], axis = 1)
y = cleandata['Fare']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression()
lr.fit(X_train, y_train)
linear = lr.predict(X_test)

dt = DecisionTreeRegressor(random_state=42)
dt.fit(X_train, y_train)
tree = dt.predict(X_test)

rf = RandomForestRegressor(random_state=42, n_estimators=100)
rf.fit(X_train, y_train)
forest = rf.predict(X_test)

def eval(model, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"--- {model} ---")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    print(f"Accuracy Score: {r2 * 100:.4f}")
    print()
print("--- EDA of The Dataset ---")
print("\nFirst 5 rows of the dataset: ")
print(cleandata.head())

print("\nDataset Info:")
print(cleandata.info())

print("\nStatistical Summary:")
print(cleandata.describe())

categorical_cols = data.select_dtypes(include=['object']).columns.tolist()
print("\nCategorical Columns:", list(categorical_cols))

numerical_cols = data.select_dtypes(include=['int64', 'float64']).columns
print("\nNumerical Columns:", list(numerical_cols))
print()

categorical_cols.remove('Flight_Code')
for col in categorical_cols:
    plt.figure(figsize=(10,6))
    sns.violinplot(x=col, y='Fare', data=data, hue=col, palette='muted', legend=False)
    plt.title(f'Fare vs {col}', fontsize=16)
    plt.xticks(rotation=45)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()

eval("Linear Regression", y_test, linear)
eval("Decision Tree Regressor", y_test, tree)
eval("Random Forest Regressor", y_test, forest)