import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# ==========================================
# PHASE 1: LOADING THE DATA
# ==========================================
# Using the path from your screenshot. Note the 'r' prefix for Windows paths.
file_path = r'C:\Users\jindu\OneDrive\Desktop\data\train.csv'
df = pd.read_csv(file_path)

print("--- Dataset Overview ---")
print(df.info())
print("\n--- Missing Values ---")
print(df.isnull().sum())

# ==========================================
# PHASE 2: DATA CLEANING
# ==========================================
# 1. Fill missing Age values with the median age
df['Age'] = df['Age'].fillna(df['Age'].median())

# 2. Fill missing Embarked values with the most common port (Mode)
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# 3. Drop the 'Cabin' column as it has too many missing values
df.drop(columns=['Cabin'], inplace=True)

# 4. Verify cleaning
print("\n--- Missing Values After Cleaning ---")
print(df.isnull().sum())

# ==========================================
# PHASE 3: EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================

# Set the visual style
sns.set_theme(style="whitegrid")
plt.figure(figsize=(15, 10))

# 1. Survival Rate (Univariate)
plt.subplot(2, 2, 1)
sns.countplot(data=df, x='Survived', palette='viridis')
plt.title('Distribution of Survival (0 = No, 1 = Yes)')

# 2. Survival by Gender (Bivariate)
plt.subplot(2, 2, 2)
sns.barplot(data=df, x='Sex', y='Survived', palette='magma')
plt.title('Survival Rate by Gender')

# 3. Survival by Passenger Class (Bivariate)
plt.subplot(2, 2, 3)
sns.barplot(data=df, x='Pclass', y='Survived', palette='plasma')
plt.title('Survival Rate by Ticket Class')

# 4. Age Distribution of Survivors vs Non-Survivors
plt.subplot(2, 2, 4)
sns.histplot(data=df, x='Age', hue='Survived', kde=True, element="step")
plt.title('Age Distribution by Survival Status')

plt.tight_layout()
plt.show()

# 5. Correlation Heatmap
plt.figure(figsize=(8, 6))
# We only use numeric columns for the heatmap
numeric_df = df.select_dtypes(include=['float64', 'int64'])
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap of Numeric Variables')
plt.show()

# ==========================================
# PHASE 4: SUMMARY INSIGHTS
# ==========================================
print("\n--- Key Insights ---")
print("1. Gender: Females had a much higher survival probability than males.")
print("2. Class: Pclass 1 (First Class) passengers had the highest survival rate.")
print("3. Age: Younger children appears to have had a higher chance of survival.")