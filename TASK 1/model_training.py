import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ✅ Correct dataset URL
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
data = pd.read_csv(url)

print("First 5 rows:\n", data.head())

# Histogram of Age
plt.figure(figsize=(8, 5))
sns.histplot(data['Age'].dropna(), bins=30, kde=True, color='skyblue')
plt.title('Age Distribution')
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.grid(True)
plt.show()

# Bar Chart of Gender
plt.figure(figsize=(6, 4))
sns.countplot(x='Sex', data=data, palette='Set2')
plt.title('Gender Distribution')
plt.xlabel('Gender')
plt.ylabel('Count')
plt.grid(True)
plt.show()
