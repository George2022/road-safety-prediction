import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA

# load da dataset
df = pd.read_csv("C:\\Users\\ruthb\\Data Preprocessing\\traffic_accidents.csv")

# if target var exists(severity), separate it.
target = 'severity'
if target in df.columns:
    # drop rows with missing target vals
    df = df.dropna(subset=[target])
    y = df[target].copy()
    df.drop(columns=[target], inplace=True)
else:
    y = None

# handle missing values in feats
threshold = len(df) * 0.75
# keep columns with missing count <= threshold
df = df.loc[:, df.isnull().sum() <= threshold]

# impute missing vals
for column in df.columns:
    if df[column].dtype == 'object':
        df[column] = df[column].fillna(df[column].mode()[0])  # mode for categorical
    else:
        df[column] = df[column].fillna(df[column].mean())      # mean for numerical

# remove irrelevant feats and duplicates
irrelevant = ['Accident_ID', 'Report_Number']
df.drop(columns=[col for col in irrelevant if col in df.columns], inplace=True)
df.drop_duplicates(inplace=True)

# convert time-based features to cyclic representation
if 'timestamp' in df.columns:
    df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df.drop(columns=['timestamp', 'hour'], inplace=True)

# merge redundant features (couldn't find any redundant so just used placeholder vars (featurA,featurB) but just kept code here just in case im wrong)
if {'featureA', 'featureB'}.issubset(df.columns):
    df['combined_feature'] = df['featureA'] + df['featureB']
    df.drop(columns=['featureA', 'featureB'], inplace=True)

# encode categorical variables
encodersLbl = {}
for column in df.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df[column] = le.fit_transform(df[column])
    encodersLbl[column] = le

# scale numerical features
scaler = MinMaxScaler()  # or maybe StandardScaler()
continuous = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
df[continuous] = scaler.fit_transform(df[continuous])

# apply PCA for dimensionality reduction on features only (exclude target)
pca = PCA(n_components=0.95)  # retain 95% variance
df_pca = pca.fit_transform(df)
df_pca = pd.DataFrame(df_pca, columns=[f'PC{i+1}' for i in range(df_pca.shape[1])])

# if target var exists, add it back to cleaned dataset
if y is not None:
    df_pca[target] = y.reset_index(drop=True)

# save da cleaned data
df_pca.to_csv('cleaned_traffic_accidents.csv', index=False)
print("Preprocessing complete. Cleaned dataset saved as 'cleaned_traffic_accidents.csv'.")


