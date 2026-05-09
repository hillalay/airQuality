# Models / Experimental Results / Comparison

This section summarizes the regression experiments conducted on `air_quality_all_clean_encoded.csv`.
The goal is to forecast future PM2.5 concentrations at three horizons: t+1, t+8, and t+24 hours.
To respect the temporal structure of the data and reduce leakage, the experiments use a chronological 80/20 train-test split instead of a random split.

## Models

Five regression models were compared for each forecast horizon:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- SVR
- Gradient Boosting Regressor

Model quality was assessed with MAE, RMSE, and R2.
Lower MAE and RMSE indicate smaller prediction error, while higher R2 indicates better explained variance.

## Experimental Results

The strongest baseline model across all horizons was Random Forest Regressor.
For the shortest horizon, t+1, the model achieved RMSE = 20.100, MAE = 11.069, and R2 = 0.944.
For t+8, performance decreased to RMSE = 44.668, MAE = 28.401, and R2 = 0.724.
For t+24, the model reached RMSE = 47.822, MAE = 32.567, and R2 = 0.683.

These results show the expected pattern for time-series forecasting: short-term PM2.5 predictions are easier than longer-horizon predictions because uncertainty grows as the forecast window expands.

After feature selection, Random Forest Regressor still remained the best model, but the error values were slightly worse.
For t+1, RMSE increased to 20.295.
For t+8, RMSE increased to 47.742.
For t+24, RMSE increased to 50.681.

The feature-selected results were therefore more compact but less accurate than the full baseline feature set.

## Comparison

The comparison between baseline and feature-selected settings shows that feature selection simplified the input space but did not improve predictive performance.

- t+1: RMSE worsened by 0.195
- t+8: RMSE worsened by 3.073
- t+24: RMSE worsened by 2.859

In other words, the selected feature subsets were useful for interpretability, but the full feature set preserved more predictive information for PM2.5 forecasting.

## Selected Features

The selected features differed slightly by horizon, but PM2.5, PM10, CO, NO2, and SO2 appeared consistently among the most useful variables.

- t+1: PM2.5, PM10, CO, NO2, SO2
- t+8: PM2.5, PM10, CO, NO2, SO2
- t+24: PM2.5, PM10, CO, NO2, month

## Best-Model Interpretation

Permutation importance for the strongest selected-model configuration showed that the most influential variables were PM2.5, PM10, DEWP, WSPM, and NO2.
This is consistent with the domain expectation that current pollution levels and meteorological conditions both contribute to short-term PM2.5 dynamics.

Overall, the regression experiments indicate that Random Forest Regressor is the most reliable model among the tested methods, especially for short-term forecasting.
The main trade-off observed in this section is that simpler feature subsets improve interpretability, but the full feature set gives better forecast accuracy.
