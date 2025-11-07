import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import accuracy_score, f1_score, r2_score  # <-- added r2_score

# load da dataset
data = pd.read_csv("cleaned_traffic_accidents.csv")

# target var 'crash_severity_score' -> PC9
targReg = 'PC9'
if targReg not in data.columns:
    raise ValueError("Target column not found in dataset.")

# separate feats and the regression target
X = data.drop(columns=[targReg]).values
yReg = data[targReg].values

# create binary classification targ by using median
median = np.median(yReg)
yClf = (yReg > median).astype(int)

# split data into training + testing (80% train, 20% test)
X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
    X, yReg, yClf, test_size=0.2, random_state=42
)

# define neural network arch using Keras Functional API
shapeInp = X_train.shape[1]
inputs = Input(shape=(shapeInp,))

# shared hidden layers
x = Dense(64, activation='relu')(inputs)
x = Dropout(0.2)(x)
x = Dense(32, activation='relu')(x)
x = Dropout(0.2)(x)

# regression output branch (predicting continuous crash severity score)
outReg = Dense(1, activation='linear', name='regression_output')(x)

# classification output branch (predicting high vs. low risk)
outClass = Dense(1, activation='sigmoid', name='classification_output')(x)

# build multi-output model
model = Model(inputs=inputs, outputs=[outReg, outClass])

# compile model with losses and metrics for each task
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss={
        'regression_output': 'mse',
        'classification_output': 'binary_crossentropy'
    },
    metrics={
        'regression_output': ['mse'],
        'classification_output': ['accuracy']
    }
)

model.summary()

# define early stopping to prevent overfitting
callbacks = [EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)]

# train
hist = model.fit(
    X_train,
    {
        'regression_output': y_reg_train,
        'classification_output': y_clf_train
    },
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    callbacks=callbacks
)

# evaluate model on test data
res = model.evaluate(
    X_test,
    {
        'regression_output': y_reg_test,
        'classification_output': y_clf_test
    },
    verbose=0
)
print(f"Test eval (losses and metrics): {res}")

# make predictions on test set
y_reg_pred, y_clf_pred = model.predict(X_test)

# for classification, convert predicted probs to binary labels using thresh 0.5
y_clf_pred_binary = (y_clf_pred > 0.5).astype(int)

# calc + display eval metrics
regMSE = np.mean((y_reg_test - y_reg_pred.squeeze())**2)
regR2 = r2_score(y_reg_test, y_reg_pred) 
accClass = accuracy_score(y_clf_test, y_clf_pred_binary)
class_f1 = f1_score(y_clf_test, y_clf_pred_binary)

print("Neural Network Model Evaluation:")
print(f"Regression - MSE: {regMSE:.4f}")
print(f"Regression - R² Score: {regR2:.4f}")  # <-- display R²
print(f"Classification - Accuracy: {accClass:.4f}")
print(f"Classification - F1 Score: {class_f1:.4f}")
