# Type 2 Diabetes Status Classification in Canadian Population Survey Data

This project uses data from the 2017–2018 Canadian Community Health Survey (CCHS), conducted by Statistics Canada, to classify survey respondents as either:

- **Negative class:** does not have type 2 diabetes
- **Positive class:** has type 2 diabetes

Three machine learning models are compared:

- Logistic Regression
- Random Forest
- Histogram Gradient Boosting

The models use demographic, socioeconomic, behavioural and health-related characteristics to predict the presence and analyze the common characteristics of type 2 diabetes. The project also includes exploratory data analysis, clustering, outlier detection, feature selection and hyperparameter tuning.

## Setup

Clone the project repository and navigate to the root directory:

```bash
git clone https://github.com/sheila-nicholson/cmpt455_term_project.git
cd cmpt455_term_project
```

All required Python packages and their versions are specified in `requirements.txt`. These packages can be installed using:

```bash
pip install -r requirements.txt
```

If running locally, a virtual environment may be created before installing the required packages.

## Running the Project

The Jupyter notebooks are designed to be run individually from the root directory of the repository. They should be run in the following order:

#### 1. Data preprocessing and exploratory data analysis

```bash
ipython data_preprocessing_eda.ipynb
```

This notebook filters and processes the original CCHS dataset, investigates the distributions and relationships between features and generates the datasets used in the subsequent analyses.

#### 2. Clustering and outlier detection

```bash
ipython clustering_and_outlier_detection.ipynb
```

This notebook applies K-Means clustering and Isolation Forest to investigate patterns and unusual observations within the dataset. UMAP and PCA are used to visualize the results.

Previously computed UMAP embedding and Silhoutte Scores can be used to avoid repeating the computationally expensive processes. If you wish to recompute these, simply set `REGENERATE_UMAP = True` or 
`REGENERATE_SILHOUTTE = True` these variables are found at the start of the notebook.

#### 3. Classification, feature selection and hyperparameter tuning

```bash
ipython classification.ipynb
```

This notebook trains and evaluates the Logistic Regression, Random Forest and Histogram Gradient Boosting models. Backward elimination is used for feature selection and 5-fold stratified cross-validation is used during feature selection and hyperparameter tuning.

Previously selected features and hyperparameters can be re-used to avoid repeating the computationally expensive feature selection and hyperparameter tuning processes. Simply set `RUN_BACKWARD_ELIMINATION = True` or `RUN_HYPERPARAMETER_TUNING = True` these variables are found at the start of the notebook.

## Reproducing the Project from Raw Data (Optional)

The preprocessed datasets are provided in the `working_datasets` directory. If you would like to reproduce the entire workflow starting from the original survey data, follow the steps below.

#### 1. Download the original dataset

The original dataset is available through [Statistics Canada – Canadian Community Health Survey: Public Use Microdata File](https://www150.statcan.gc.ca/n1/pub/82m0013x/82m0013x2024001-eng.htm).

Download the [2017–2018 dataset (ZIP)](https://www150.statcan.gc.ca/n1/pub/82m0013x/2024001/2017-2018.zip) and extract its contents.

Place the CSV dataset in the `data` directory with the following filename:

```
data/CCHS-82M0021X-E-2017-2018-Annual_F1.csv
```

#### 2. Preprocess the original dataset

From the root directory of the repository, run:

```bash
python data_preprocessing.py
```

This script processes the original survey data and generates the datasets used in the subsequent analyses.

Once preprocessing is complete, proceed with the notebooks in the order specified in the Running the Project section.

These steps are not required as the filtered dataset with attributes of interest are already provided in the repository, see:`working_datasets/filtered_dataset.csv.gz` 
