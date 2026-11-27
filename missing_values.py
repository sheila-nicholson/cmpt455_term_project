import pandas as pd
import numpy as np

df = pd.read_csv('working_datasets/filtered_dataset.csv.gz')

# immediately I will remove the 'perceived_oral_health' feature --> too many missing values to be useful
df = df.drop(columns=['perceived_oral_health'])

# I am going to retain two versions of the dataset, one where I impute values and another where 
# set the missing/invalid entries to NaN
imputed_dataset = df.copy()
missing_dataset = df.copy()
del df

# first we will deal with the categorical values (which is the majority of the datatypes for the features)

# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# education_level
# the mode for poth the positive and negative class is '3' 
mask1 = imputed_dataset['education_level'] == 9
mask2 = missing_dataset['education_level'] == 9
imputed_dataset.loc[mask1, 'education_level'] = 3
missing_dataset.loc[mask2, 'education_level'] = np.nan

# print(imputed_dataset['education_level'].value_counts(dropna=False))
# print(missing_dataset['education_level'].value_counts(dropna=False))

# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# perceived_health
# the mode for the positive class is '3'
# the mode for the negative class is '2'
mask1 = (imputed_dataset['perceived_health'].isin([7,8])) & (imputed_dataset['target'] == True)
mask2 = (imputed_dataset['perceived_health'].isin([7,8])) & (imputed_dataset['target'] == False)
mask3 = missing_dataset['perceived_health'].isin([7,8])
imputed_dataset.loc[mask1, 'perceived_health'] = 3
imputed_dataset.loc[mask2, 'perceived_health'] = 2
missing_dataset.loc[mask3, 'perceived_health'] = np.nan

# print(imputed_dataset['perceived_health'].value_counts(dropna=False))
# print(missing_dataset['perceived_health'].value_counts(dropna=False))

# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# life_satisfaction
# the mode for poth the positive and negative class is '8' 
mask1 = imputed_dataset['life_satisfaction'].isin([97,98,99])
mask2 = missing_dataset['life_satisfaction'].isin([97,98,99])
imputed_dataset.loc[mask1, 'life_satisfaction'] = 8
missing_dataset.loc[mask2, 'life_satisfaction'] = np.nan

# print(imputed_dataset['life_satisfaction'].value_counts(dropna=False))
# print(missing_dataset['life_satisfaction'].value_counts(dropna=False))

# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# perceived_mental_health
# the mode for poth the positive and negative class is '2' 
mask1 = imputed_dataset['perceived_mental_health'].isin([7,8,9])
mask2 = missing_dataset['perceived_mental_health'].isin([7,8,9])
imputed_dataset.loc[mask1, 'perceived_mental_health'] = 2
missing_dataset.loc[mask2, 'perceived_mental_health'] = np.nan

# print(imputed_dataset['perceived_mental_health'].value_counts(dropna=False))
# print(missing_dataset['perceived_mental_health'].value_counts(dropna=False))

# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# high_blood_pressure
# the mode for the positive class is '1'
# the mode for the negative class is '2'
mask1 = (imputed_dataset['high_blood_pressure'].isin([7,8])) & (imputed_dataset['target'] == True)
mask2 = (imputed_dataset['high_blood_pressure'].isin([7,8])) & (imputed_dataset['target'] == False)
mask3 = missing_dataset['high_blood_pressure'].isin([7,8])
imputed_dataset.loc[mask1, 'high_blood_pressure'] = 1
imputed_dataset.loc[mask2, 'high_blood_pressure'] = 2
missing_dataset.loc[mask3, 'high_blood_pressure'] = np.nan

# print(imputed_dataset['high_blood_pressure'].value_counts(dropna=False))
# print(missing_dataset['high_blood_pressure'].value_counts(dropna=False))

# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# high_cholesterol
# the mode for poth the positive and negative class is '2' 
mask1 = imputed_dataset['high_cholesterol'].isin([7,8])
mask2 = missing_dataset['high_cholesterol'].isin([7,8])
imputed_dataset.loc[mask1, 'high_cholesterol'] = 2
missing_dataset.loc[mask2, 'high_cholesterol'] = np.nan

# print(imputed_dataset['high_cholesterol'].value_counts(dropna=False))
# print(missing_dataset['high_cholesterol'].value_counts(dropna=False))

# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# heart_disease
# the mode for poth the positive and negative class is '2' 
mask1 = imputed_dataset['heart_disease'].isin([7,8])
mask2 = missing_dataset['heart_disease'].isin([7,8])
imputed_dataset.loc[mask1, 'heart_disease'] = 2
missing_dataset.loc[mask2, 'heart_disease'] = np.nan

# print(imputed_dataset['heart_disease'].value_counts(dropna=False))
# print(missing_dataset['heart_disease'].value_counts(dropna=False))

# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# last_dental_visit
# the mode for poth the positive and negative class is '6' 
mask1 = imputed_dataset['last_dental_visit'].isin([97,98,99])
mask2 = missing_dataset['last_dental_visit'].isin([97,98,99])
imputed_dataset.loc[mask1, 'last_dental_visit'] = 6
missing_dataset.loc[mask2, 'last_dental_visit'] = np.nan

# print(imputed_dataset['last_dental_visit'].value_counts(dropna=False))
# print(missing_dataset['last_dental_visit'].value_counts(dropna=False))

# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# smoking_status
# the mode for poth the positive and negative class is '3' 
mask1 = imputed_dataset['smoking_status'].isin([7,8])
mask2 = missing_dataset['smoking_status'].isin([7,8])
imputed_dataset.loc[mask1, 'smoking_status'] = 3
missing_dataset.loc[mask2, 'smoking_status'] = np.nan

# print(imputed_dataset['smoking_status'].value_counts(dropna=False))
# print(missing_dataset['smoking_status'].value_counts(dropna=False))

# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# smoked_100_cigarettes
# the mode for the positive class is '1'
# the mode for the negative class is '2'
mask1 = (imputed_dataset['smoked_100_cigarettes'].isin([7,8])) & (imputed_dataset['target'] == True)
mask2 = (imputed_dataset['smoked_100_cigarettes'].isin([7,8])) & (imputed_dataset['target'] == False)
mask3 = missing_dataset['smoked_100_cigarettes'].isin([7,8])
imputed_dataset.loc[mask1, 'smoked_100_cigarettes'] = 1
imputed_dataset.loc[mask2, 'smoked_100_cigarettes'] = 2
missing_dataset.loc[mask3, 'smoked_100_cigarettes'] = np.nan

# print(imputed_dataset['smoked_100_cigarettes'].value_counts(dropna=False))
# print(missing_dataset['smoked_100_cigarettes'].value_counts(dropna=False))

# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# bmi_classifcation
# the mode for the positive class is '4'
# the mode for the negative class is '3'
mask1 = (imputed_dataset['bmi_classifcation'].isin([6,9])) & (imputed_dataset['target'] == True)
mask2 = (imputed_dataset['bmi_classifcation'].isin([6,9])) & (imputed_dataset['target'] == False)
mask3 = missing_dataset['bmi_classifcation'].isin([6,9])
imputed_dataset.loc[mask1, 'bmi_classifcation'] = 4
imputed_dataset.loc[mask2, 'bmi_classifcation'] = 3
missing_dataset.loc[mask3, 'bmi_classifcation'] = np.nan

print(imputed_dataset['bmi_classifcation'].value_counts(dropna=False))
print(missing_dataset['bmi_classifcation'].value_counts(dropna=False))

# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# alcohol_past_12mo
# here category '6' which is valid skip can be moved to category '2' no, as they have not drank alcohol in their lifetimes
# for categories '7,8,9' they will me moved to the mode which is '1' for the pos and neg classes
mask1 = imputed_dataset['alcohol_past_12mo'] == 6
mask2 = imputed_dataset['alcohol_past_12mo'].isin([7,8,9])
mask3 = missing_dataset['alcohol_past_12mo'] == 6
mask4 = missing_dataset['alcohol_past_12mo'].isin([7,8,9])
imputed_dataset.loc[mask1, 'alcohol_past_12mo'] = 2
imputed_dataset.loc[mask2, 'alcohol_past_12mo'] = 1
missing_dataset.loc[mask3, 'alcohol_past_12mo'] = 2
missing_dataset.loc[mask4, 'alcohol_past_12mo'] = np.nan

# print(imputed_dataset['alcohol_past_12mo'].value_counts(dropna=False))
# print(missing_dataset['alcohol_past_12mo'].value_counts(dropna=False))

# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# alcohol_frequency_12mo
# here category '96' which is valid skip can be moved to a newly created category '8' never, as they have not drank alcohol in their lifetimes or in the past 12 months based on other survey questions
# interestingly the newly created category '8' is also the mode for the pos and neg classes so those in 97.98.99 will also be moved there
mask1 = imputed_dataset['alcohol_frequency_12mo'].isin([96,97,98,99])
mask2 = missing_dataset['alcohol_frequency_12mo'] == 96
mask3 = missing_dataset['alcohol_frequency_12mo'].isin([97,98,99])
imputed_dataset.loc[mask1, 'alcohol_frequency_12mo'] = 8
missing_dataset.loc[mask2, 'alcohol_frequency_12mo'] = 8
missing_dataset.loc[mask3, 'alcohol_frequency_12mo'] = np.nan


# print(imputed_dataset['alcohol_frequency_12mo'].value_counts(dropna=False))
# print(missing_dataset['alcohol_frequency_12mo'].value_counts(dropna=False))

# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# heavy_drinking_frequency_12mo
# here category '96' which is valid skip can be moved to category '1' never, as they have not drank alcohol in their lifetimes or in the past 12 months based on other survey questions
# category '1' is also the mode for the pos and neg classes so those in 97.98.99 will also be moved there
mask1 = imputed_dataset['heavy_drinking_frequency_12mo'].isin([96,97,98,99])
mask2 = missing_dataset['heavy_drinking_frequency_12mo'] == 96
mask3 = missing_dataset['heavy_drinking_frequency_12mo'].isin([97,98,99])
imputed_dataset.loc[mask1, 'heavy_drinking_frequency_12mo'] = 1
missing_dataset.loc[mask2, 'heavy_drinking_frequency_12mo'] = 1
missing_dataset.loc[mask3, 'heavy_drinking_frequency_12mo'] = np.nan

# print(imputed_dataset['heavy_drinking_frequency_12mo'].value_counts(dropna=False))
# print(missing_dataset['heavy_drinking_frequency_12mo'].value_counts(dropna=False))

# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# recreational_activity_7d
# the mode for the positive class is '2'
# the mode for the negative class is '1'
mask1 = (imputed_dataset['recreational_activity_7d'].isin([7,8])) & (imputed_dataset['target'] == True)
mask2 = (imputed_dataset['recreational_activity_7d'].isin([7,8])) & (imputed_dataset['target'] == False)
mask3 = missing_dataset['recreational_activity_7d'].isin([7,8])
imputed_dataset.loc[mask1, 'recreational_activity_7d'] = 2
imputed_dataset.loc[mask2, 'recreational_activity_7d'] = 1
missing_dataset.loc[mask3, 'recreational_activity_7d'] = np.nan

# print(imputed_dataset['recreational_activity_7d'].value_counts(dropna=False))
# print(missing_dataset['recreational_activity_7d'].value_counts(dropna=False))

# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# recreational_activity_sweat
# here category '6' which is valid skip can be moved to category '2' no, as they did not indicate doing a recreational activity in the past 7 days
# once '6' is added to '2', '2' becomes the mode for pos and neg classes
mask1 = imputed_dataset['recreational_activity_sweat'].isin([6,7,8,9])
mask2 = missing_dataset['recreational_activity_sweat'] == 6
mask3 = missing_dataset['recreational_activity_sweat'].isin([7,8,9])
imputed_dataset.loc[mask1, 'recreational_activity_sweat'] = 2
missing_dataset.loc[mask2, 'recreational_activity_sweat'] = 2
missing_dataset.loc[mask3, 'recreational_activity_sweat'] = np.nan

# print(imputed_dataset['recreational_activity_sweat'].value_counts(dropna=False))
# print(missing_dataset['recreational_activity_sweat'].value_counts(dropna=False))

# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# last_flu_shot
# here valid skip '6' previously indicated that they have never gotten a flu shot, so they will be moved to new category '4' never
# mode is '1' for pos class
# mode is newly created '4' for neg class
mask1 = imputed_dataset['last_flu_shot'] == 6 
mask2 = (imputed_dataset['last_flu_shot'].isin([7,8,9])) & (imputed_dataset['target'] == True)
mask3 = (imputed_dataset['last_flu_shot'].isin([7,8,9])) & (imputed_dataset['target'] == False)
mask4 = missing_dataset['last_flu_shot'] == 6 
mask5 = missing_dataset['last_flu_shot'].isin([7,8,9])
imputed_dataset.loc[mask1, 'last_flu_shot'] = 4
imputed_dataset.loc[mask2, 'last_flu_shot'] = 1
imputed_dataset.loc[mask3, 'last_flu_shot'] = 4
missing_dataset.loc[mask4, 'last_flu_shot'] = 4
missing_dataset.loc[mask5, 'last_flu_shot'] = np.nan

# print(imputed_dataset['last_flu_shot'].value_counts(dropna=False))
# print(missing_dataset['last_flu_shot'].value_counts(dropna=False))

# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# ever_had_flu_shot
# the mode for poth the positive and negative class is '1' 
mask1 = imputed_dataset['ever_had_flu_shot'].isin([7,8,9])
mask2 = missing_dataset['ever_had_flu_shot'].isin([7,8,9])
imputed_dataset.loc[mask1, 'ever_had_flu_shot'] = 1
missing_dataset.loc[mask2, 'ever_had_flu_shot'] = np.nan

# print(imputed_dataset['ever_had_flu_shot'].value_counts(dropna=False))
# print(missing_dataset['ever_had_flu_shot'].value_counts(dropna=False))

# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# regular_healthcare_provider
# the mode for poth the positive and negative class is '1' 
mask1 = imputed_dataset['regular_healthcare_provider'].isin([7,8,9])
mask2 = missing_dataset['regular_healthcare_provider'].isin([7,8,9])
imputed_dataset.loc[mask1, 'regular_healthcare_provider'] = 1
missing_dataset.loc[mask2, 'regular_healthcare_provider'] = np.nan

# print(imputed_dataset['regular_healthcare_provider'].value_counts(dropna=False))
# print(missing_dataset['regular_healthcare_provider'].value_counts(dropna=False))

# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# dwelling_ownership
# the mode for poth the positive and negative class is '1' 
mask1 = imputed_dataset['dwelling_ownership'].isin([7,8,9])
mask2 = missing_dataset['dwelling_ownership'].isin([7,8,9])
imputed_dataset.loc[mask1, 'dwelling_ownership'] = 1
missing_dataset.loc[mask2, 'dwelling_ownership'] = np.nan

# print(imputed_dataset['dwelling_ownership'].value_counts(dropna=False))
# print(missing_dataset['dwelling_ownership'].value_counts(dropna=False))

# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# country_of_birth
# the mode for poth the positive and negative class is '1' 
mask1 = imputed_dataset['country_of_birth'] == 9
mask2 = missing_dataset['country_of_birth'] == 9
imputed_dataset.loc[mask1, 'country_of_birth'] = 1
missing_dataset.loc[mask2, 'country_of_birth'] = np.nan

# print(imputed_dataset['country_of_birth'].value_counts(dropna=False))
# print(missing_dataset['country_of_birth'].value_counts(dropna=False))

# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# household_food_security
# the mode for poth the positive and negative class is '0' 
mask1 = imputed_dataset['household_food_security'] == 9 
mask2 = missing_dataset['household_food_security'] == 9
imputed_dataset.loc[mask1, 'household_food_security'] = 0
missing_dataset.loc[mask2, 'household_food_security'] = np.nan

# print(imputed_dataset['household_food_security'].value_counts(dropna=False))
# print(missing_dataset['household_food_security'].value_counts(dropna=False))

# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# bmi_adjusted
# impute invalid entries to: 31.32 for the positive class and 27.61 for the negative class (means)
mask1 = imputed_dataset['bmi_adjusted'].isin([999.96,999.99]) & (imputed_dataset['target'] == True)
mask2 = imputed_dataset['bmi_adjusted'].isin([999.96,999.99]) & (imputed_dataset['target'] == False)
mask3 = missing_dataset['bmi_adjusted'].isin([999.96,999.99])
imputed_dataset.loc[mask1, 'bmi_adjusted'] = 31.35
imputed_dataset.loc[mask2, 'bmi_adjusted'] = 27.61
missing_dataset.loc[mask3, 'bmi_adjusted'] = np.nan

# print(imputed_dataset['bmi_adjusted'].value_counts(dropna=False))
# print(missing_dataset['bmi_adjusted'].value_counts(dropna=False))



# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# active_transport_minutes_7d
# impute invalid entries to: 39 for the positive class and 53 for the negative class (means)
mask1 = imputed_dataset['active_transport_minutes_7d'].isin([9996,9997,9999]) & (imputed_dataset['target'] == True)
mask2 = imputed_dataset['active_transport_minutes_7d'].isin([9996,9997,9999]) & (imputed_dataset['target'] == False)
mask3 = missing_dataset['active_transport_minutes_7d'].isin([9996,9997,9999])
imputed_dataset.loc[mask1, 'active_transport_minutes_7d'] = 10
imputed_dataset.loc[mask2, 'active_transport_minutes_7d'] = 12
missing_dataset.loc[mask3, 'active_transport_minutes_7d'] = np.nan

# print(imputed_dataset['active_transport_minutes_7d'].value_counts(dropna=False))
# print(missing_dataset['active_transport_minutes_7d'].value_counts(dropna=False))

# print(imputed_dataset['active_transport_minutes_7d'].isna().sum())
# print(missing_dataset['active_transport_minutes_7d'].isna().sum())


# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# vigorous_activity_minutes_7d
# impute invalid entries to: 3 for the positive class and 7 for the negative class (means)
mask1 = imputed_dataset['vigorous_activity_minutes_7d'].isin([9996,9997,9998,9999]) & (imputed_dataset['target'] == True)
mask2 = imputed_dataset['vigorous_activity_minutes_7d'].isin([9996,9997,9998,9999]) & (imputed_dataset['target'] == False)
mask3 = missing_dataset['vigorous_activity_minutes_7d'].isin([9996,9997,9998,9999])
imputed_dataset.loc[mask1, 'vigorous_activity_minutes_7d'] = 3
imputed_dataset.loc[mask2, 'vigorous_activity_minutes_7d'] = 7
missing_dataset.loc[mask3, 'vigorous_activity_minutes_7d'] = np.nan

# print(imputed_dataset['vigorous_activity_minutes_7d'].value_counts(dropna=False))
# print(missing_dataset['vigorous_activity_minutes_7d'].value_counts(dropna=False))

# print(imputed_dataset['vigorous_activity_minutes_7d'].isna().sum())
# print(missing_dataset['vigorous_activity_minutes_7d'].isna().sum())

# --------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------
# save datasets that have dealt with missing values
imputed_dataset.to_csv('working_datasets/mv_imputation.csv.gz', compression='gzip', index=False)
missing_dataset.to_csv('working_datasets/mv_nan.csv.gz', compression='gzip', index=False)


