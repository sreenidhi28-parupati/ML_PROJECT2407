import json
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
import pickle

# Step 1: Load the dataset
print("Loading dataset...")
df = pd.read_csv('dataset/data_post.csv')
print(f"Dataset loaded with {len(df)} rows and {len(df.columns)} columns.")

# Step 2: Data Preprocessing
print("Preprocessing data...")
df = df.dropna()
df['hashtags'] = df['hashtags'].astype(int)
df['post_length'] = df['post_length'].astype(int)

# Categorize the target variable 'reach' into labels
def categorize_reach(reach):
    if reach < 30000:
        return 'Low Reach'
    elif reach < 70000:
        return 'Medium Reach'
    else:
        return 'High Reach'

df['reach_category'] = df['reach'].apply(categorize_reach)
print('Reach category counts:')
print(df['reach_category'].value_counts())

# Features and target
feature_columns = ['followers', 'likes', 'shares', 'views', 'comments', 'hashtags', 'post_length']
X = df[feature_columns]
y = df['reach_category']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 3: Train the Machine Learning model
print("Training model...")
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Evaluate the model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2f}")
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Save training metrics for the Flask app
metrics = {
    'accuracy': round(float(accuracy), 3),
    'report': classification_report(y_test, y_pred)
}
os.makedirs('static', exist_ok=True)
with open('metrics.json', 'w', encoding='utf-8') as metrics_file:
    json.dump(metrics, metrics_file)

# Step 4: Save the trained model
print("Saving model...")
pickle.dump(model, open('model.pkl', 'wb'))

# Step 5: Data Visualization
print("Creating visualizations...")

sns.set_style('whitegrid')

plt.figure(figsize=(8, 6))
sns.countplot(x='reach_category', data=df, order=['Low Reach', 'Medium Reach', 'High Reach'], palette='viridis')
plt.title('Distribution of Social Media Reach Categories')
plt.xlabel('Reach Category')
plt.ylabel('Count')
plt.savefig('static/reach_distribution.png')
plt.close()

plt.figure(figsize=(8, 6))
sns.scatterplot(x='likes', y='reach', data=df, hue='reach_category', palette='viridis')
plt.title('Likes vs Reach')
plt.xlabel('Likes')
plt.ylabel('Reach')
plt.savefig('static/likes_vs_reach.png')
plt.close()

plt.figure(figsize=(8, 6))
sns.scatterplot(x='views', y='reach', data=df, hue='reach_category', palette='viridis')
plt.title('Views vs Reach')
plt.xlabel('Views')
plt.ylabel('Reach')
plt.savefig('static/views_vs_reach.png')
plt.close()

print("Model training and visualization complete!")