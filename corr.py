import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_classif


# first we will consider correlations using spearman 

df = pd.read_csv('working_datasets/mv_imputation.csv.gz')

corr_matrix = df.corr(method='spearman')
# corr_matrix.to_csv('correaltion_matrix.csv')

plt.figure(figsize=(15, 12))
sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0, vmin=-1, vmax=1)
plt.xticks(rotation=90, fontsize=10)
plt.yticks(rotation=0, fontsize=10)

plt.tight_layout()
# plt.show()

# now I want to look into mutual information 

# Define features and target from training data
X = df.drop(columns=['target'])
y = df['target']

# Identify continuous features
numerical_features = ['bmi_adjusted', 'active_transport_minutes_7d', 'vigorous_activity_minutes_7d']
categorical_features = ['age_group', 'education_level', 'perceived_health', 'life_satisfaction', 'perceived_mental_health', 'bmi_classifcation', 'high_blood_pressure', 'high_cholesterol', 'heart_disease', 'perceived_oral_health', 'last_dental_visit', 'smoking_status', 'smoked_100_cigarettes', 'alcohol_past_12mo', 'alcohol_frequency_12mo', 'heavy_drinking_frequency_12mo', 'recreational_activity_7d', 'recreational_activity_sweat', 'last_flu_shot', 'ever_had_flu_shot', 'regular_healthcare_provider', 'dwelling_ownership', 'country_of_birth', 'household_food_security']
cat_mask = X.columns.isin(categorical_features)

# Calculate mutual information
mi_scores = mutual_info_classif(X, y, discrete_features=cat_mask, random_state=729, n_jobs=-1)

# Create a ranked feature table
mi_df = pd.DataFrame({
    'feature': X.columns,
    'mutual_information': mi_scores
})

mi_df = mi_df.sort_values(
    'mutual_information',
    ascending=False
).reset_index()

print(mi_df)


