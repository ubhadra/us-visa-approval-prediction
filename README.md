# US Visa Approval Prediction: End-to-End ML Pipeline

Predicts whether a US work-visa application is likely to be **certified or denied**, from employer and applicant attributes. The project goes beyond a notebook model to a modular training pipeline, a prediction API and container-based deployment to AWS.

Built as a learning project for production ML engineering.

---

## Pipeline

```
MongoDB → Data Ingestion → Data Validation → Data Transformation → Model Trainer → Model Evaluation → Model Pusher (S3)
                                                                                                           │
                                                          FastAPI app ← Prediction Pipeline ← model from S3┘
```

| Component | File | What it does |
|---|---|---|
| Data ingestion | `us_visa/components/data_ingestion.py` | Exports data from MongoDB to a feature store, then splits train/test |
| Data validation | `us_visa/components/data_validation.py` | Checks columns against `config/schema.yaml` and detects data drift (Evidently) |
| Data transformation | `us_visa/components/data_transformation.py` | Encoding, scaling, feature engineering, class balancing (SMOTE-ENN) |
| Model trainer | `us_visa/components/model_trainer.py` | Model selection with `GridSearchCV` over the candidates in `config/model.yaml` (KNN, Random Forest) |
| Model evaluation | `us_visa/components/model_evaluation.py` | Compares the new model with the one in production |
| Model pusher | `us_visa/components/model_pusher.py` | Uploads the accepted model to S3 |
| Prediction | `us_visa/pipeline/prediction_pipeline.py`, `app.py` | Loads the model and serves predictions through a FastAPI web form |

Logging, custom exceptions, configuration entities and AWS/MongoDB access are separated into their own modules under `us_visa/`.

## Notebooks

- `notebook/1_EDA_US_visa.ipynb`: problem statement, data exploration, univariate and categorical analysis
- `notebook/2_Feature_Engineering_and_Model_Training.ipynb`: feature engineering and model comparison
- `notebook/mongoDB_demo.ipynb`: loading the dataset into MongoDB

## Run it

```bash
pip install -r requirements.txt

# required environment variables (use a local .env — never commit it)
export MONGODB_URL="mongodb+srv://<USER>:<PASSWORD>@<CLUSTER>/"
export AWS_ACCESS_KEY_ID="<AWS_ACCESS_KEY_ID>"
export AWS_SECRET_ACCESS_KEY="<AWS_SECRET_ACCESS_KEY>"

python app.py       # starts the app on http://localhost:8080
# GET  /train  → runs the full training pipeline
# GET  /       → prediction form; POST / returns the prediction
```

## Deployment

`.github/workflows/` contains a CI/CD workflow that builds the Docker image, pushes it to Amazon ECR and runs it on an EC2 self-hosted runner. It's set to **manual trigger**. To use it, add `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`, `ECR_REPO` and `MONGODB_URL` as repository secrets.

## Tech

Python · scikit-learn · XGBoost · CatBoost · Evidently · MongoDB · AWS (S3, ECR, EC2) · FastAPI · Docker · GitHub Actions

## Dataset

`notebook/Visadataset.csv`, the public "EasyVisa" dataset of US work-visa applications.
