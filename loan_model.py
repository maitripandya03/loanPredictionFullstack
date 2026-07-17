# %% [markdown]
# Step 1: Import Libraries & Loan Dataset(logistic regression algorithm)

# %%
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import joblib

# %%
df= pd.read_csv("loan_approval_dataset.csv")
df.head()

# %%
df.info()

# %% [markdown]
# Step 2: Data Pre-processing 

# %%
for i in df:
    print(i)

# %%
df.columns


# %%
df=df[[ ' no_of_dependents',
       ' income_annum', ' loan_amount', ' loan_term', ' cibil_score',
       ' residential_assets_value', ' commercial_assets_value',
       ' luxury_assets_value', ' bank_asset_value', ' loan_status']]

# %%
df.info()

# %%
df['total_assets_values']= df[' residential_assets_value'] + df[' commercial_assets_value'] + df[' luxury_assets_value'] + df[' bank_asset_value']
df.head()

# %%
df=df[[ ' no_of_dependents',
       ' income_annum', ' loan_amount', ' loan_term', ' cibil_score','total_assets_values',
        ' loan_status']]
df

# %%
df.info()

# %%
df[' loan_status'].value_counts()

# %%
df[' loan_status']= df[' loan_status'].str.lower().str.strip()
df

# %%
df[' loan_status']=df[' loan_status'].replace({"rejected":0,"approved":1}).astype(int)
df.info()

# %% [markdown]
# Step 3 : Train Test And Split

# %%
X=df[[ ' no_of_dependents',
       ' income_annum', ' loan_amount', ' loan_term', ' cibil_score','total_assets_values']]
y=df[' loan_status']

# %%
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=10)

# %%
X_train.info()

# %%
X_train.shape

# %%
X_train.head()

# %%
scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)

# %%
model = LogisticRegression()
model.fit(X_train,y_train)

# %%
y_pred=model.predict(X_test)

# %%
y_pred

# %%
y_test

# %%
accuracy=accuracy_score(y_test,y_pred)
accuracy

# %%
new_application=pd.DataFrame([{
   " no_of_dependents" : 5 ,
   " income_annum" : 2500000,
   " loan_amount" : 8000000,
   " loan_term" : 15,
   " cibil_score": 800,
   "total_assets_values" : 125000000
}])

# %%
new_application= scaler.transform(new_application)

# %%
prediction=model.predict(new_application)
probability=model.predict_proba(new_application)
prediction

# %%
probability

# %%

# Save Model
joblib.dump(model, "backend/model.pkl")

# Save Scaler
joblib.dump(scaler, "backend/scaler.pkl")

print("Model Saved Successfully")



