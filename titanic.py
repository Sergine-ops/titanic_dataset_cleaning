import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler , LabelEncoder

df = pd.read_csv('train.csv')

print("="*60)
print("STEP 1: UNDERSTAND THE DATASET")
print("="*60)


# Now let us first understand what we are working with

print("Dataset Context:")
print("- Titanic passenger data from the famous 1912 disaster")
print("- Goal: Predict passenger survival")
print("- Historical context: Class, age, gender were major survival factors")


print("\nColumn Meanings (this is crucial research!):")
column_meanings = {
    'PassengerId': 'Unique identifier for each passenger',
    'Survived': 'Target variable (0 = No, 1 = Yes)',
    'Pclass': 'Ticket class (1 = 1st, 2 = 2nd, 3 = 3rd)',
    'Name': 'Passenger name',
    'Sex': 'Gender',
    'Age': 'Age in years',
    'SibSp': 'Number of siblings/spouses aboard',
    'Parch': 'Number of parents/children aboard',
    'Ticket': 'Ticket number',
    'Fare': 'Passenger fare',
    'Cabin': 'Cabin number',
    'Embarked': 'Port of embarkation (C=Cherbourg, Q=Queenstown, S=Southampton)'
}

for col,meaning in column_meanings.items():
    print(f" {col}:{meaning}")


#for step 2 we are going to inspect our raw data

print("\n" + "="*60)
print("STEP 2: INSPECT THE RAW DATA")
print("="*60)

print("Dataset Shape:", df.shape)
print(f"Total records:{len(df)}")

print("\nFirst five rows:")
print(df.head())

print("\nData types and non null counts:")
print(df.info())

print("\nSummary Statistics:")
print(df.describe())

print("\nMissing values count:")
missing_data = df.isnull().sum()
missing_percent = (missing_data / len(df))*100
missing_df = pd.DataFrame({
    'Missing count':missing_data,
    'Missing Percentage':missing_percent
})
print(missing_df[missing_df['Missing count']>0])


print("\nKey observations from inspection:")
print("- Age: 177 missing values (19.9%) - significant missing data")
print("- Cabin: 687 missing values (77.1%) - mostly missing")
print("- Embarked: 2 missing values (0.2%) - minimal missing data")
print("- Fare: Some very high values, possible outliers")

print("\n" + "="*60)
print("STEP 3: CLEAN OBVIOUS ISSUES")
print("="*60)

# We are going to check for some duplicates we might have

print("Checking for duplicates:")
print(f"Duplicate rows:{df.duplicated().sum()}")

# Let's also check for functional duplicates (same person, different entry)
print(f"Duplicate names: {df['Name'].duplicated().sum()}")

# In this case, no obvious duplicates, but let's check for data entry issues
print("\nChecking for obvious data entry issues:")

print("\nSex values:",df['Sex'].value_counts())
print("Pclass values:",df['Pclass'].value_counts())
print("Embarked values:",df['Embarked'].value_counts())

#  Checking for impossible values

print("\nAge range:",df['Age'].min(),"to",df['Age'].max())
print("Fare range:",df['Fare'].min(),"to",df['Fare'].max())


# Handle missing values in Embarked (only 2 missing)
print(f"Handling Embarked missing values:")
print("Most common Embarkation port:",df['Embarked'].mode()[0])
df['Embarked'].fillna(df['Embarked'].mode()[0],inplace=True)
print("Filled missing Embarked values with mode (S)")


print("\n" + "="*60)
print("STEP 4: ALIGN FORMATS")
print("="*60)

print("Current data types:")
print(df.dtypes)

# Ensure correct data types
print("\nEnsuring correct data types:")
# PassengerId should be string (it's an identifier, not a number for calculations)
df['PassengerId'] = df['PassengerId'].astype(str)
# Pclass should be categorical (even though it's numeric, it represents categories)
df['Pclass'] = df['Pclass'].astype('category')
df['Sex'] = df['Sex'].astype('category')
df['Embarked'] = df['Embarked'].astype('category')

print("Data types after alignment:")
print(df.dtypes)

df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
print("\nCreated FamilySize feature: SibSp + Parch + 1")


print("\n" + "="*60)
print("STEP 5: NORMALIZE DATA")
print("="*60)

# handling missing age values
print("Handling Age missing values:")
print("Strategy: Fill with median age by passenger class and sex")

# This is more sophisticated than just using overall median

age_median_by_class_sex = df.groupby(['Pclass','Sex'])['Age'].median()
print("\nMedian ages by class and sex:")
print(age_median_by_class_sex)

def fill_age(row):
    if pd.isna(row['Age']):
        return age_median_by_class_sex[row['Pclass'],row['Sex']]
    return row['Age']

df['Age'] = df.apply(fill_age,axis=1)
print(f"\nAge missing values after filling: {df['Age'].isnull().sum()}")

# Handle Cabin - too many missing values, let's create a binary feature instead
print("\n Handling Cabin missing values:")
df['Has_Cabin'] = df['Cabin'].notna().astype(int)
print("Created Has_cabin bnary feauture(1 id cabin is known and 0 if not known)")

if df['Fare'].isnull().any():
    print("Handling missing Fare values with median by class")
    df['Fare'].fillna(df.groupby('Pclass')['Fare'].median(), inplace=True)


print("\n" + "="*60)
print("STEP 6: DEBUG VALUES")
print("="*60)

print("Logic checks and validation:")   

# checking for impossible ages 

impossible_Ages = df[(df['Age']<0 | (df['Age'] > 120))]
print(f"Impossible ages (< 0 or > 120): {len(impossible_Ages)}")

negative_fares = df[df['Fare'] < 0]
print(f"Negative fares: {len(negative_fares)}")

invalid_pclass = df[~df['Pclass'].isin([1, 2, 3])]
print(f"Invalid passenger classes: {len(invalid_pclass)}")

# Check family size logic
print(f"Family size range: {df['FamilySize'].min()} to {df['FamilySize'].max()}")


print("\nBusiness logic validation:")
print(f"Passengers with fare = 0: {len(df[df['Fare'] == 0])}")
print("(This might be valid - crew members, special cases)")


print("\n" + "="*60)
print("STEP 7: VISUAL INSPECTION")
print("="*60)

plt.figure(figsize=(15, 10))

# Age distribution
plt.subplot(2, 3, 1)
df['Age'].hist(bins=30)
plt.title('Age Distribution')
plt.xlabel('Age')

plt.subplot(2, 3, 2)
df['Fare'].hist(bins=50)
plt.title('Fare Distribution')
plt.xlabel('Fare')

# Survival by class
plt.subplot(2, 3, 3)
survival_by_class = df.groupby('Pclass')['Survived'].mean()
survival_by_class.plot(kind='bar')
plt.title('Survival Rate by Class')
plt.xlabel('Passenger Class')
plt.ylabel('Survival Rate')

# Box plot for outliers in Age
plt.subplot(2, 3, 4)
df.boxplot(column='Age', ax=plt.gca())
plt.title('Age Box Plot (Check for Outliers)')

# Box plot for outliers in Fare
plt.subplot(2, 3, 5)
df.boxplot(column='Fare', ax=plt.gca())
plt.title('Fare Box Plot (Check for Outliers)')

# Family size distribution
plt.subplot(2, 3, 6)
df['FamilySize'].value_counts().sort_index().plot(kind='bar')
plt.title('Family Size Distribution')

plt.tight_layout()
plt.show()

print("\n" + "="*60)
print("STEP 8: VALIDATE")
print("="*60)

print("Final data quality validation:")

# Check for any remaining missing values
remaining_missing = df.isnull().sum()
print("Remaining missing values:")
print(remaining_missing[remaining_missing > 0])


# Validate data ranges
print(f"\nData ranges after cleaning:")
print(f"Age: {df['Age'].min():.1f} to {df['Age'].max():.1f}")
print(f"Fare: {df['Fare'].min():.1f} to {df['Fare'].max():.1f}")
print(f"FamilySize: {df['FamilySize'].min()} to {df['FamilySize'].max()}")

# Check data consistency
print(f"\nData consistency checks:")
print(f"All passenger classes valid: {df['Pclass'].isin([1, 2, 3]).all()}")
print(f"All sex values valid: {set(df['Sex'].unique()).issubset({'male', 'female'})}")
print(f"All embarked values valid: {set(df['Embarked'].unique()).issubset({'C', 'Q', 'S'})}")


print(f"\nFinal dataset shape: {df.shape}")
print("Dataset is ready for analysis/modeling!")

modeling_features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 
                    'Embarked', 'FamilySize', 'Has_Cabin', 'Survived']

df_clean = df[modeling_features].copy()

# Save the cleaned dataset
df_clean.to_csv('titanic_cleaned.csv', index=False)
print("Cleaned dataset saved as 'titanic_cleaned.csv'")

print(f"\nFinal cleaned dataset shape: {df_clean.shape}")
print("Features ready for modeling:")
print(list(df_clean.columns))

print("\n" + "="*80)
print("CLEANING COMPLETE - KEY LESSONS LEARNED")
print("="*80)

      
