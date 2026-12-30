# StayWise: Airbnb Price Prediction with MLflow & AWS S3

Suggests a nightly price for a new Airbnb listing. I trained and compared 6 models on 48,895 New York listings. The final model has an average error of **$41.86** and an R² of **0.50** on 9,607 test listings.

**Tools:** Python, pandas, scikit-learn, MLflow (tracking and model registry), AWS S3

By Brayan Roncancio. Course project for the AI & Machine Learning postgraduate program at Lambton College.

## Problem

StayWise is a vacation rental platform. Prices of similar listings change a lot, and new hosts don't know what price to set. The business team wants a model that suggests a **nightly price** for a new listing based on its location, room type, availability and reviews.

In this project I built a regression model that predicts `price` (USD per night). The raw data is stored in **AWS S3**, every experiment is tracked with **MLflow**, and the best model is registered in the **MLflow Model Registry**.

## Dataset

- File: `AB_NYC_2019` (New York City Airbnb listings, 2019), stored in S3 at
  `s3://staywise-airbnb-brayan-2026/airbnb/raw_data/listings.csv`
- 48,895 rows and 16 columns (borough, neighbourhood, coordinates, room type, minimum nights, reviews, availability...). Column descriptions are in [`docs/data_dictionary.docx`](docs/data_dictionary.docx).
- Target: `price` → median **$106**, but up to **$10,000** (very skewed)
- The data was noisy. Problems I found and fixed:
  - **11 listings with price $0** → removed (not a real price)
  - Prices up to $10,000 → kept only the 1st–99th percentile of the **training set** ($30–$799)
  - `minimum_nights` up to **1,250 nights** (747 listings above 30) → capped at 30, the NYC short-term rental limit
  - `last_review` and `reviews_per_month` missing in the same **10,052 rows** → these listings have **no reviews**, so `reviews_per_month` = 0 and I created a `has_reviews` flag
  - 221 neighbourhoods, many with very few listings → the ones with fewer than 20 listings are grouped into one "infrequent" column
  - `id`, `host_id` and `host_name` only identify the listing or the host (and `host_name` is personal data) → not used as features
- The dataset is **not** uploaded to GitHub (it is in `.gitignore`). The source of truth is S3.

## How to run

1. Clone the repo and go into the folder:
   ```bash
   git clone https://github.com/brayanroncancio12/Staywise_Airbnb_Price_Prediction.git
   cd Staywise_Airbnb_Price_Prediction
   ```
2. Create an environment and install the libraries:
   ```bash
   conda create -n staywise python=3.12 -y
   conda activate staywise
   pip install -r requirements.txt
   ```
3. Set up AWS (for the S3 part):
   - Create an IAM user with the `AmazonS3FullAccess` policy and an access key (IAM → Users → Security credentials → Create access key).
   - Save the keys on your computer (they are **not** stored in the project):
     ```bash
     aws configure
     ```
     Access Key ID = the one that starts with `AKIA`, Secret Access Key = the long one, region = `us-east-1`.
   - Copy `.env.example` to `.env` and write a bucket name (bucket names must be unique in all of AWS):
     ```bash
     cp .env.example .env
     ```
   - Put the dataset in `data/listings.csv`. The notebook uploads it to S3 and then reads it back from S3.
4. Open `StayWise_Airbnb_Price_Prediction_c0966032.ipynb` and run all the cells from top to bottom (about 2 minutes).
5. Open the MLflow UI to see the runs and the registered model:
   ```bash
   mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
   ```
   Then go to http://localhost:5000

## Workflow

```
AWS S3 (raw listings.csv)
   │  boto3: upload + get_object
   ▼
Data understanding → Data cleaning → Feature engineering
   ▼
Train/test split 80/20 → outlier limits learned on TRAIN only
   ▼
Pipeline: impute → scale → one-hot  +  model trained on log(1 + price)
   ▼
6 models → each one is an MLflow run (parameters, metrics, plots, model)
   ▼
Compare runs → best 5-fold CV RMSE → Model Registry (@champion)
```

**New features I created:** `dist_to_center_km` (distance to Times Square), `has_reviews`, `days_since_last_review`, `name_luxury` / `name_budget` (words like "penthouse" or "cozy" in the title), `name_length`, `is_inactive` (0 days available) and `host_is_multi_lister`.

**What MLflow saves for every run:**
- **Parameters:** model type and settings, plus my preprocessing decisions (price limits, `minimum_nights` cap, encoding, seed)
- **Metrics:** test RMSE, MAE, R², MAPE, train RMSE and 5-fold cross-validation RMSE
- **Artifacts:** the trained model with its input/output signature, predicted-vs-actual and residual plots, feature importance
- **Tags:** where the data came from (`data_source` = the S3 path) and the number of train/test rows

## Key findings

- **Room type** is the biggest driver of price: an entire home/apt is much more expensive than a private room, and shared rooms are the cheapest.
- **Location** matters a lot: the median price in Manhattan is **$150** vs **$65** in the Bronx (about 2.3×).
- Listings closer to Times Square are more expensive. `dist_to_center_km`, a feature I created, is the 2nd most important feature of the final model.
- The missing reviews were not random: they are the listings that were never reviewed.

## Models and results (test set, 9,607 listings)

| Model | Test RMSE ($) | Test MAE ($) | Test R² | MAPE (%) | CV RMSE ($) | Train RMSE ($) |
|---|---|---|---|---|---|---|
| Linear Regression (baseline) | 78.99 | 44.49 | 0.426 | 30.6 | 77.42 | 77.25 |
| Ridge (alpha 1) | 78.99 | 44.49 | 0.426 | 30.6 | 77.43 | 77.26 |
| Lasso (alpha 0.001) | 79.93 | 45.08 | 0.412 | 31.2 | 78.47 | 78.43 |
| Random Forest (200 trees) | 73.82 | 41.65 | 0.499 | 28.7 | 72.21 | 51.67 |
| HistGradientBoosting (default) | 74.23 | 42.16 | 0.493 | 29.0 | 72.65 | 69.89 |
| **HistGradientBoosting (tuned, final)** | **73.83** | **41.86** | **0.498** | **28.8** | **72.08** | 67.93 |

- The tree models are about **$5 better** than the linear models. The price depends on combinations (a private room in Manhattan is not priced like a private room in the Bronx), and trees learn that by themselves.
- Ridge and Lasso don't improve the baseline, so the linear models are not overfitting. They are just too simple.
- Most important features (permutation importance): `room_type`, `dist_to_center_km`, `longitude`, `availability_365`, `name_luxury`, `minimum_nights`.

![Model comparison](images/model_comparison.png)

## Chosen model: HistGradientBoosting tuned (and why)

The Random Forest and the tuned HistGradientBoosting are almost tied on the test set ($73.82 vs $73.83). I chose HistGB because:

- The Random Forest has a train RMSE of **$52** and a CV RMSE of **$72**. That big gap means it memorizes the training data (overfitting). HistGB has **$68 vs $72**, a much smaller gap.
- I chose the winner with the **5-fold cross-validation RMSE** on the training set, **not** with the test set. If I used the test set to choose, it would not be a fair final evaluation anymore.
- The HistGB model file is much smaller than a forest of 200 deep trees, which is better for deployment.

It is registered as `staywise-airbnb-price-model` **version 1** with the alias **`@champion`**, so other code can load "the current best model" without knowing the version number:

```python
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.sklearn.load_model("models:/staywise-airbnb-price-model@champion")
model.predict(new_listings)   # returns the price in USD
```

## MLflow UI screenshots

**All runs of the experiment**
![Experiment runs](screenshots/mlflow_experiment_runs.png)

**Metrics of the 6 runs compared in charts**
![Compare charts](screenshots/mlflow_compare_charts.png)

**Parameters and metrics side by side**
![Compare runs](screenshots/mlflow_compare_runs.png)

**Best run: parameters, metrics and tags (`data_source` = S3)**
![Run details](screenshots/mlflow_run_details.png)

**Artifact logged in the run: predicted vs actual and residuals**
![Run artifacts](screenshots/mlflow_run_artifacts.png)

**Model Registry: version 1 with the alias `@champion`**
![Model registry](screenshots/mlflow_model_registry.png)
![Model version](screenshots/mlflow_model_version.png)

## Limitations

- **The model underpredicts expensive listings.** The residual plot shows that above about $300 the predictions are too low. The dataset has no size, bedrooms, amenities or photos, which are the things that justify a high price.
- R² is about 0.50, so half of the price variation is still not explained.
- The data is from New York in 2019. Prices have changed since then, and other cities behave differently.

**Security:** the AWS keys work like a password. They are stored only in `~/.aws/credentials` (created with `aws configure`), never in the notebook or the repo. The bucket name is in `.env`, which is in `.gitignore`. When S3 fails, the notebook prints only the error type and message, never the keys.

## Recommendations

1. Use the model to show new hosts a **suggested price range** (the average error is about 29%), not an exact price.
2. Add more listing information (bedrooms, size, amenities, review scores) to improve the predictions for expensive listings.
3. Tune the models in a more systematic way (for example with Optuna), and log each trial as an MLflow run.
4. Store the MLflow artifacts in S3 too, so the whole team can use the same registry.
5. Retrain the model with recent data and only move the `@champion` alias when a new version beats the current one.

## AI usage

I used **Claude Code (Anthropic)** during this assignment. It helped me with:

* Understanding concepts 
* Taking the MLflow UI screenshots, and writing and correcting the English of the findings and this README


I also used **VS Code** to run and check the notebook.

**Cases where the AI was wrong or had to fix something:**
1. **The first version chose the best model using the test set.** That leaks test information into the model selection. It was changed to choose with the 5-fold cross-validation RMSE, and the winner changed from Random Forest to HistGradientBoosting. Lesson: the test set is only for the final evaluation.
2. **MLflow crashed with the newest SQLAlchemy (2.1).** The error was `cannot import name 'FallbackAsyncAdaptedQueuePool'`. It was fixed by installing SQLAlchemy 2.0 (`SQLAlchemy>=2.0,<2.1` in `requirements.txt`). Lesson: pin the versions of the libraries.
3. **`s3fs` was installed in a very old version (0.4.2)** because of a conflict with boto3, so reading `s3://...` directly with pandas was not reliable. The notebook was changed to read the file with `boto3.get_object`.

## Repository structure

```
├── StayWise_Airbnb_Price_Prediction_c0966032.ipynb   # main notebook
├── images/                                          # EDA, model comparison, feature importance plots
├── screenshots/                                     # MLflow UI screenshots
├── docs/data_dictionary.docx                        # column descriptions
├── data/                                            # local copy of the dataset (not in GitHub)
├── requirements.txt
├── .env.example                                     # template (fake bucket name)
├── .gitignore                                       # includes .env, data, mlruns/, mlflow.db
└── README.md
```
