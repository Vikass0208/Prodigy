import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Read the Titanic dataset using the full path
df = pd.read_csv("C:/Users/Vikas/OneDrive/Desktop/Coding/Prodigy/TASK 2/train.csv")

# Step 2: Basic information
print("Dataset Info:")
print(df.info())

# Step 3: Summary statistics
print("\nSummary Statistics:")
print(df.describe())

# Step 4: Checking for missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 5: Visualization - Survival count
sns.countplot(data=df, x='Survived')
plt.title('Survival Count')
plt.show()

# Step 6: Visualization - Sex vs Survival
sns.countplot(data=df, x='Sex', hue='Survived')
plt.title('Sex vs Survival')
plt.show()

# Step 7: Visualization - Class vs Survival
sns.countplot(data=df, x='Pclass', hue='Survived')
plt.title('Passenger Class vs Survival')
plt.show()

# Step 8: Visualization - Age Distribution
sns.histplot(data=df, x='Age', kde=True)
plt.title('Age Distribution')
plt.show()