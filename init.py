import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Carregar dados
train_df = pd.read_csv(r'AA_dados\treino.csv')
test_df = pd.read_csv(r'AA_dados\teste.csv')

print(train_df.head()) # Perceber se existem anomalias no início do conj. de treino

print(train_df.isnull().sum()) # Verificar se existem valores em falta

# Visualizar o diagnóstico de tumores
sns.countplot(x='diagnostico', data=train_df)
plt.show()

#---------

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Define features (X) and target (y)
X = train_df.drop('diagnostico', axis=1) # assuming 'diagnosis' is the target column
y = train_df['diagnostico']

# Split training data to test locally before uploading to Kaggle
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Train
model = LogisticRegression()
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_val)

# Score
print("Baseline Accuracy:", accuracy_score(y_val, predictions))