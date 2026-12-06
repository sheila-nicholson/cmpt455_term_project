import pandas as pd
import numpy as np

df = pd.read_csv(r'data\CCHS-82M0021X-E-2017-2018-Annual_F1.csv')

print(f'Initial dataset: {len(df):,} observations')

# Define positive and negative classes
positive = df['CCCDVDIA'] == 2
negative = (df['CCC_095'] == 2) & ~positive

# Keep only observations belonging to either class
combined_df = df.loc[positive | negative].copy()

print(f'Excluded based on diabetes classification: {len(df) - len(combined_df):,}')

# Create target variable (True = type 2 diabetes, False = no diabetes)
combined_df['target'] = combined_df['CCCDVDIA'] == 2

# Exclude respondents under 18
before_age_filter = len(combined_df)
combined_df = combined_df.loc[combined_df['DHHGAGE'] >= 3].copy()

print(f'Excluded based on age: {before_age_filter - len(combined_df):,}')
print(f'Total excluded: {len(df) - len(combined_df):,}')
print(f'Final observations: {len(combined_df):,}')

# Check class distribution
print('\nClass distribution:')
print(combined_df['target'].value_counts())

# Examine high cholesterol responses
print(f"\nObservations with high cholesterol == 6: {(combined_df['CCC_075'] == 6).sum():,}")
print(combined_df['CCC_075'].value_counts())
# I am going to only retain the features of intrest and rename to be more informative for my analysis 
feature_names = {
    'target': 'target',
    'DHHGAGE': 'age_group',
    'EHG2DVR3': 'education_level',
    'GEN_005': 'perceived_health',
    'GEN_010': 'life_satisfaction',
    'GEN_015': 'perceived_mental_health',
    'HWTDGCOR': 'bmi_adjusted',
    'HWTDGBCC': 'bmi_classifcation',
    'CCC_065': 'high_blood_pressure',
    'CCC_075': 'high_cholesterol',
    'CCC_085': 'heart_disease',
    'OHT_005': 'perceived_oral_health',
    'DEN_035': 'last_dental_visit',
    'SMK_005': 'smoking_status',
    'SMK_020': 'smoked_100_cigarettes',
    'ALC_010': 'alcohol_past_12mo',
    'ALC_015': 'alcohol_frequency_12mo',
    'ALC_020': 'heavy_drinking_frequency_12mo',
    'PAA_020': 'active_transport_minutes_7d',
    'PAA_030': 'recreational_activity_7d',
    'PAA_035': 'recreational_activity_sweat',
    'PAA_105': 'vigorous_activity_minutes_7d', # this is the participants answer
    'FLU_010': 'last_flu_shot',
    'FLU_005': 'ever_had_flu_shot',
    'PHC_020': 'regular_healthcare_provider',
    'DHH_OWN': 'dwelling_ownership',
    'SDCDGCB': 'country_of_birth',
    'FSCDVHFS': 'household_food_security',
    'DHH_SEX': 'sex',
    'INCDVRCA': 'household_income_decile',
    'DHHGMS': 'marital_status',
    'PAADVMVA': 'vigorous_activity_minutes_7d_derived', # this attribute is derived from other questions
    # 'SBE_005': 'screen_time_workday',     
    'SBE_010': 'screen_time_non_workday'
    
}

combined_df = combined_df[list(feature_names.keys())].rename(columns=feature_names)
print(combined_df.shape)

combined_df.to_csv('working_datasets/filtered_dataset.csv.gz', index=False, compression='gzip')