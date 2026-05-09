# Air Quality Prediction and Health-Risk Classification Using Machine Learning

## Abstract

This project develops a machine learning study for air quality analysis using the Beijing Multi-Site Air Quality dataset. The study addresses two related artificial intelligence problems: forecasting future PM2.5 concentration values and classifying observations into health-risk-based air quality categories. Multiple regression and classification models were implemented and compared using chronological train-test splitting to reduce temporal data leakage. The best regression performance was obtained by Random Forest Regressor for short-term PM2.5 forecasting, while the best classification performance was obtained by HistGradientBoostingClassifier with a macro F1-score of 0.7667 and accuracy of 0.7795. Additional validation experiments, including TimeSeriesSplit cross-validation, overfitting checks, Leave-One-Station-Out evaluation, feature importance, permutation importance, and local explanation methods, were used to analyze model reliability and interpretability.

## Introduction

Air pollution is an important environmental and public health problem. PM2.5 is especially important because fine particulate matter can penetrate deep into the respiratory system and is commonly used as an indicator of air quality risk. Predicting PM2.5 concentration and translating pollution levels into interpretable health categories can support environmental monitoring and decision-making.

The main objective of this project is to build an artificial intelligence pipeline for air quality modeling. Unlike a simple tutorial implementation, this study combines regression, classification, chronological validation, station-based generalization analysis, and explainability. The project therefore investigates both numerical PM2.5 forecasting and health-risk category prediction.

## Literature Review

Machine learning has been widely used for air quality prediction. Tree-based ensemble methods such as Random Forest and Gradient Boosting are commonly applied because they can model nonlinear relationships between pollutant measurements, meteorological variables, and temporal patterns. Deep learning methods such as LSTM and CNN-LSTM models have also been used for time-dependent PM2.5 forecasting.

The Beijing Multi-Site Air Quality dataset is frequently used in air pollution prediction studies because it contains hourly observations from multiple monitoring stations. Previous studies show that pollutant variables such as PM10, CO, NO2, SO2, and O3, together with meteorological variables such as temperature, pressure, dew point, wind speed, and time features, are useful predictors for PM2.5-related tasks. This project extends the analysis by combining PM2.5 regression with a derived multi-class air quality health-risk classification problem and explainability analysis.

## Materials and Methods

### Dataset

The project uses the Beijing Multi-Site Air Quality dataset. The dataset contains hourly air quality and meteorological observations from multiple monitoring stations. The original station-level CSV files are included in the project folder, and the processed datasets used in experiments are:

- `air_quality_all_clean_encoded.csv`
- `air_quality_with_classes.csv`
- `air_quality_with_classes_sample.csv`

The classification dataset contains 412,030 rows. For classification, PM2.5 values were converted into six health-risk categories:

- Good
- Moderate
- Unhealthy for Sensitive Groups
- Unhealthy
- Very Unhealthy
- Hazardous

Since `air_quality_label` is directly derived from PM2.5, the columns `PM2.5`, `air_quality_class`, and `air_quality_label` were removed from the feature set during classification training to prevent data leakage.

### Problem Definition

This project defines two AI problems:

1. PM2.5 forecasting as a regression task for future horizons t+1, t+8, and t+24 hours.
2. Air quality health-risk classification as a six-class classification task.

Both tasks use chronological splitting instead of random splitting, because the dataset is time-dependent and future observations should not leak into training data.

### Implemented Models

For regression, the following models were evaluated:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- SVR
- Gradient Boosting Regressor

For classification, the following models were evaluated:

- Logistic Regression
- Random Forest Classifier
- Extra Trees Classifier
- Gradient Boosting Classifier
- HistGradientBoostingClassifier

The classification experiments used an 80/20 chronological train-test split with 329,623 training rows and 82,406 test rows. Tree-based classification models were configured with RAM-safe parameters to allow full-data execution on a standard computer.

### Explainability

The project includes several explainability methods:

- Feature importance for tree-based models
- Permutation importance for global model interpretation
- LIME-style local surrogate explanations
- SHAP-based global and local explanations

SHAP was used to provide both global feature importance and local explanations showing how each feature contributes to individual predictions. The SHAP run used 100 background rows and explained 200 test rows.

## Results

### Regression Results

For PM2.5 forecasting, Random Forest Regressor achieved the best baseline performance across all tested horizons:

| Horizon | Best Model              |   RMSE |    MAE |    R2 |
| ------- | ----------------------- | -----: | -----: | ----: |
| t+1     | Random Forest Regressor | 20.100 | 11.069 | 0.944 |
| t+8     | Random Forest Regressor | 44.668 | 28.401 | 0.724 |
| t+24    | Random Forest Regressor | 47.822 | 32.567 | 0.683 |

Feature selection made the model simpler but slightly worsened RMSE. Therefore, the full baseline feature set produced the strongest predictive performance.

### Classification Results

The best classification model was HistGradientBoostingClassifier:

| Model                          | Accuracy | Macro Precision | Macro Recall | Macro F1 | ROC-AUC |
| ------------------------------ | -------: | --------------: | -----------: | -------: | ------: |
| HistGradientBoostingClassifier |   0.7795 |          0.7643 |       0.7760 |   0.7667 |  0.9661 |
| RandomForestClassifier         |   0.7773 |          0.7773 |       0.7544 |   0.7583 |  0.9649 |
| GradientBoostingClassifier     |   0.7646 |          0.7505 |       0.7586 |   0.7499 |  0.9625 |
| LogisticRegression             |   0.7049 |          0.7014 |       0.6570 |   0.6573 |  0.9410 |
| ExtraTreesClassifier           |   0.6941 |          0.7304 |       0.6270 |   0.6223 |  0.9441 |

The test class distribution was imbalanced. For example, the Hazardous class represented approximately 4.49% of the test set. Therefore, macro precision, macro recall, and macro F1-score were used in addition to accuracy.

### Confusion Matrix Interpretation

For the best model, most errors occurred between neighboring air quality classes. For example, Good observations were often confused with Moderate, and Unhealthy for Sensitive Groups observations were often confused with Moderate or Unhealthy. This is expected because the class labels are created using PM2.5 threshold ranges, and observations near threshold boundaries can resemble neighboring classes.

The Hazardous class achieved high recall: 3,488 out of 3,701 Hazardous test observations were correctly classified. This indicates that the model is effective at detecting the most severe risk category.

### Validation Results

TimeSeriesSplit cross-validation was used for classification. The fold-level macro F1-scores were:

| Fold | Macro F1 |
| ---: | -------: |
|    1 |   0.6308 |
|    2 |   0.6999 |
|    3 |   0.6789 |
|    4 |   0.7142 |
|    5 |   0.7703 |

The classification overfitting check produced train macro F1 = 0.7894 and test macro F1 = 0.7653. The gap is relatively small, suggesting that the model does not show severe overfitting.

Leave-One-Station-Out validation was also performed to test station-level generalization. Classification macro F1 values ranged approximately from 0.7342 to 0.7885 across held-out stations, indicating that the model generalizes reasonably across stations.

## Discussion

The results show that ensemble-based models are effective for PM2.5-related prediction tasks. Random Forest Regressor performed best in the regression task, especially for the short-term t+1 forecasting horizon. As the prediction horizon increased to t+8 and t+24, performance decreased, which is expected because longer-term forecasts are more uncertain.

For classification, HistGradientBoostingClassifier achieved the best macro F1-score. Accuracy alone is not sufficient for this problem because the classes are imbalanced, especially for the Hazardous class. Macro F1 is more appropriate because it gives equal weight to each class.

The explainability results indicate that pollutant variables such as PM10, CO, NO2, SO2, and meteorological variables such as DEWP, TEMP, O3, WSPM, month, and hour are important for predicting air quality categories. SHAP global importance specifically identified PM10, CO, DEWP, SO2, month, year, TEMP, NO2, O3, and hour as the most influential features. This is consistent with the domain expectation that both pollution measurements and weather conditions affect PM2.5-related air quality risk.

The main limitation is that the classification labels are derived from PM2.5 thresholds. Therefore, PM2.5 itself must be removed from classification features to prevent leakage. Another limitation is that SHAP was computed on a representative sample rather than the entire test set in order to keep the explanation stage computationally feasible.

## Conclusion

This project developed a complete AI pipeline for air quality prediction and classification. It includes data preprocessing, regression forecasting, multi-class health-risk classification, comparison of multiple machine learning models, chronological evaluation, cross-validation, station-based generalization analysis, and explainability.

The study satisfies the core requirements of the Artificial Intelligence course project: it defines a meaningful AI problem, uses a real public dataset, implements multiple machine learning methods, evaluates the models with appropriate metrics, compares more than three models, and provides result files and report sections. The project can be extended toward an academic publication by improving SHAP-based explanation analysis, adding external meteorological or geographic features, and testing deep learning time-series models.

## Project Files

Important files to upload with the project:

- Original station CSV files: `data/raw/PRSA_Data_*.csv`
- Processed datasets: `data/processed/air_quality_all_clean_encoded.csv`, `data/processed/air_quality_with_classes.csv`
- Code: `src/modeling_experiments.py`, `src/classification_experiments.py`, `src/validation_experiments.py`, `src/explainability_experiments.py`, `src/pm25_air_quality_classes.py`
- Results: `model_results_full/`, `results/classification/`, `results/validation/`, `results/explainability/`
- Visualizations: `pm25_distribution.png`, `hourly_pm25.png`, `monthly_pm25.png`, `station_pm25.png`, `correlation_matrix.png`
- Report: `final_project_report.md`, `report_sections.md`
