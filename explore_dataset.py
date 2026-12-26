import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix)
import numpy as np
from sklearn.metrics import (average_precision_score, precision_recall_curve)
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from scipy.stats import randint, uniform
import xgboost as xgb
import shap
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import os
df = pd.read_csv("data/raw/ai4i2020.csv")

print(df.head())

print(df.shape)

print(df.columns)

print(df.info())

print(df.isnull().sum())

print("\n Statistical Summary")
print(df.describe())

print("\n Duplicate Records")
print("total_duplicates:", df.duplicated().sum())
print("\n Machine Failure Distribution")
print(df["Machine failure"].value_counts())

print("\n Percentage")
print(df["Machine failure"].value_counts(normalize = True) * 100)

print("\n Product type distribution")
print(df["Type"].value_counts())


# Air Temperature Histogram

plt.figure(figsize=(8,5))
sns.histplot(
    data = df,
    x= "Air temperature [K]",
    bins = 30
)

plt.title("Air Temperature Distribution")
plt.xlabel("Air Temperature (K)")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()

# Torque Box plot
plt.figure(figsize=(8,5))
sns.boxplot(
    data = df,
    y = "Torque [Nm]"
)

plt.title("Torque Distribution")
plt.ylabel("Torque (Nm)")

plt.tight_layout()
plt.show()

# Correlation

features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure"
]
correlation = df[features].corr()

plt.figure(figsize=(10,7))

sns.heatmap(
    correlation,
    annot = True,
    cmap = "coolwarm",
    fmt =".2f",
    linewidth = 0.5
)

plt.title("Machine Operating Features Correlation")

plt.tight_layout()
plt.show()

print("\nCHECKING DATASET")

print(df.columns.tolist())

print("\nPRODUCT TYPE VALUES")

print(df["Type"].value_counts())

print("\nFailure count by Product")
failure_by_type = pd.crosstab(
    df["Type"],
    df["Machine failure"]
)

print(failure_by_type)

print("\nFailure Rate by Product Type")

failure_rate = (
    df.groupby("Type", as_index=False)
    ["Machine failure"]
    .mean()
)

failure_rate["Machine failure"] = (
    failure_rate["Machine failure"] * 100
)

failure_rate = failure_rate.rename(
    columns={"Machine failure": "Failure Rate (%)"}
)

print(failure_rate)

plt.figure(figsize=(8,5))
sns.barplot(
    data = failure_rate,
    x = "Type",
    y = "Failure Rate (%)"
)

plt.title("Machine Failure rate by Product Type")
plt.xlabel("Product Type")
plt.ylabel("Failure Rate (%)")

plt.tight_layout()
plt.show()

failure_mode = ["TWF", "HDF", "PWF", "OSF", "RNF"]
failure_mode_count = df[failure_mode].sum()
print("\n Failure mode counts")
print(failure_mode_count)

plt.figure(figsize=(8,7))

sns.barplot(
    x = failure_mode_count.index,
    y = failure_mode_count.values
)

plt.title("Distribution of Machine Failure Modes")
plt.xlabel("Failure Mode")
plt.ylabel("No. of Observation")

plt.tight_layout()
plt.show()

comparison = df.groupby("Machine failure")[
    [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]
].mean()

print("\n Noramal Vs Failed Machine Comparison")
print(comparison)

sensor_feature = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

for feature in sensor_feature:
    plt.figure(figsize=(8,5))
    sns.boxplot(
        data = df,
        x = "Machine failure",
        y = feature
    )
    plt.title(f"{feature} - Healthy Vs Failed Machines")
    plt.xlabel("Machine failure (0 = Healthy, 1= failed)")
    plt.ylabel(feature)

    plt.tight_layout()
    plt.show()


features = ["Type", "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]

X = df[features]
y = df["Machine failure"]

print("\nFeature Data")
print(X.head())

print("\nTarget Data")
print(y.head())

print("\nFeature shape :", X.shape)
print("\nTarget shape :", y.shape)

X_encoded = pd.get_dummies(
    X,
    columns = ["Type"],
    dtype = int
)

print("\nEncoded feature:", X_encoded.head())
print("\nEncoded shape :", X_encoded.shape)

numerical_features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size = 0.2, random_state = 42, stratify = y
)

print("Training Feature :", X_train.shape)
print("Testing Feature :", X_test.shape)

print("\nTraining Target Distribution")
print(y_train.value_counts())
print(y_train.value_counts(normalize = True) * 100)

print("\nTesting target distribution")
print(y_test.value_counts())
print(y_test.value_counts(normalize = True) * 100)

model = LogisticRegression(
    C = 1.0,
    max_iter = 1000,
    class_weight = None,
    random_state = 42
)

model.fit(X_train,y_train)
y_pred = model.predict(X_test)
print("\nPrediction:")
print(y_pred[:20])

y_prob = model.predict_proba(X_test)
print("\nProbabilities")
print(y_prob[:5])

feature_importance = pd.DataFrame({
    "Feature" : X_train.columns,
    "Weight" : model.coef_[0]
})

print(feature_importance)
print("\nModel Intercept :", model.intercept_[0])


numerical_features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

scaler = StandardScaler()

X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

X_train_scaled[numerical_features] = scaler.fit_transform(
    X_train[numerical_features]
)

X_test_scaled[numerical_features] = scaler.transform(
    X_test[numerical_features]
)

model_scaled = LogisticRegression(
    C= 1.0,
    max_iter = 1000,
    class_weight = None,
    random_state = 42
)

model_scaled.fit(X_train_scaled, y_train)

y_pred_scaled = model_scaled.predict(X_test_scaled)
print("\nPredictions :")
print(y_pred_scaled[:20])

y_prob_scaled = model_scaled.predict_proba(X_test_scaled)
print("\nPrediction Probability :")
print(y_prob_scaled[:5])

feature_weight = pd.DataFrame({
    "Feature" : X_train_scaled.columns,
    "Weight" : model_scaled.coef_[0]
})

print(feature_weight)
print("\nIntercept :", model_scaled.intercept_[0])

print("\nConfusion Matrics")
print(confusion_matrix(y_test, y_pred_scaled))

print("\nclassification Report")
print(classification_report(y_test, y_pred_scaled))

print("\nAccuracy score")
print(accuracy_score(y_test, y_pred_scaled))


model_weighted = LogisticRegression(
    C=1.0,
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

model_weighted.fit(X_train_scaled, y_train)

y_pred_weighted = model_weighted.predict(X_test_scaled)

y_prob_weighted = model_weighted.predict_proba(X_test_scaled)

print("\nWeighted Model - Threshold 0.5")
print(confusion_matrix(y_test, y_pred_weighted))
print(classification_report(y_test, y_pred_weighted))
print("Accuracy:", accuracy_score(y_test, y_pred_weighted))

failure_probabilities = y_prob_weighted[:, 1]

y_pred_03 = (failure_probabilities >= 0.3).astype(int)

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_03))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_03))

print("\nAccuracy:")
print(accuracy_score(y_test, y_pred_03))

pr_auc = average_precision_score(
    y_test,
    failure_probabilities
)

print("PR-AUC:", pr_auc)

precision, recall, thresholds = precision_recall_curve(
    y_test,
    failure_probabilities
)

plt.figure(figsize=(8, 5))
plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.grid()
plt.tight_layout()
plt.show()

decision_tree = DecisionTreeClassifier(
    criterion = "gini",
    max_depth = 5,
    min_samples_split = 20,
    min_samples_leaf = 10,
    class_weight = "balanced",
    random_state = 42
)

decision_tree.fit(X_train, y_train)

y_train_pred = decision_tree.predict(X_train)

# Testing predictions
y_test_pred = decision_tree.predict(X_test)

# Compare accuracy
print("Training Accuracy:")
print(accuracy_score(y_train, y_train_pred))

print("\nTesting Accuracy:")
print(accuracy_score(y_test, y_test_pred))

print("\nTraining Classification Report")
print(classification_report(y_train, y_train_pred))

print("\nTesting Classification Report")
print(classification_report(y_test, y_test_pred))

y_pred_tree = decision_tree.predict(X_test)
y_prob_tree = decision_tree.predict_proba(X_test)
print("\nPrediction :")
print(y_pred_tree[:20])
print("\nPrediction Probability :")
print(y_prob_tree[:5])

print("\nConfusion Matrix :")
print(confusion_matrix(y_test, y_pred_tree))

print("\nClassification Report :")
print(classification_report(y_test, y_pred_tree))

print("\nAccuracy Score :")
print(accuracy_score(y_test, y_pred_tree))

print("\nPR-AUC :")
print(average_precision_score(y_test, y_prob_tree[:, 1]))

plt.figure(figsize = (24,12))

plot_tree(
    decision_tree,
    feature_names = X_train.columns,
    class_names = ["Healthy", "Failure"],
    filled = True,
    rounded = True,
    fontsize = 8
)

plt.title("Decision Tree - Healthy Vs Failure")
plt.tight_layout()
plt.show()


random_forest = RandomForestClassifier(
    n_estimators = 100,
    max_depth = 5,
    min_samples_split = 20,
    min_samples_leaf = 10,
    max_features = "sqrt",
    class_weight = "balanced",
    random_state = 42,
    n_jobs = -1
)

random_forest.fit(X_train, y_train)
y_pred_rf = random_forest.predict(X_test)
print("\nPredictions :")
print(y_pred_rf[:20])

y_prob_rf = random_forest.predict_proba(X_test)
print("\nPrediction Probabaility :")
print(y_prob_rf[:5])

print("\nAcuracy :")
print(accuracy_score(y_test, y_pred_rf))

print("\nConfusion Matrix :")
print(confusion_matrix(y_test, y_pred_rf))

print("\nClassification Report :")
print(classification_report(y_test, y_pred_rf))

pr_auc_rf = average_precision_score(
    y_test,
    y_prob_rf[:,1]
)

print("Random forest PR-AUC :", pr_auc_rf)

feature_importance = random_forest.feature_importances_
print("\nFeature Importance :", feature_importance)

importance_df = pd.DataFrame({
    "feature" : X_train.columns,
    "importance" : feature_importance
})

importance_df = importance_df.sort_values(
    by = "importance",
    ascending = False
)

print(importance_df)

plt.figure(figsize = (8,5))

plt.barh(
    importance_df["feature"],
    importance_df["importance"]
)

plt.xlabel("Important Score")
plt.ylabel("Features")
plt.title("Random forest Features")

plt.gca().invert_yaxis()

plt.tight_layout()
plt.show()

permutation_result = permutation_importance(
    random_forest,
    X_test,
    y_test,
    scoring = "average_precision",
    n_repeats = 10,
    random_state = 42,
    n_jobs = -1
)

permutation_df = pd.DataFrame({
    "feature" : X_test.columns,
    "importance" : permutation_result.importances_mean,
    "std" : permutation_result.importances_std
})

permutation_df = permutation_df.sort_values(
    by="importance",
    ascending = False
)

print(permutation_df)

xgb_model = XGBClassifier(
    n_estimators = 100,
    max_depth = 3,
    learning_rate = 0.1,
    objective = "binary:logistic",
    eval_metric = "logloss",
    random_state = 42,
    n_jobs = 2,
    scale_pos_weight = 28.52

)
X_train_xgb = X_train.copy()
X_test_xgb = X_test.copy()
X_train_xgb.columns = (X_train_xgb.columns.str.replace("[","", regex = False).str.replace("]","",regex = False).str.replace(" ","_", regex = False))
X_test_xgb.columns = (X_test_xgb.columns.str.replace("[","", regex = False).str.replace("]","",regex = False).str.replace(" ","_",regex = False))
print(X_train_xgb.columns.tolist())
xgb_model.fit(X_train_xgb, y_train)

y_pred_xgb = xgb_model.predict(X_test_xgb)
y_prob_xgb = xgb_model.predict_proba(X_test_xgb)[:,1]

print(y_pred_xgb[:10])
print(y_prob_xgb[:10])

print("\nConfusion Matrix :")
print(confusion_matrix(y_test, y_pred_xgb))

print("\nClassification Report :")
print(classification_report(y_test, y_pred_xgb))

print("\nAccuracy Score :")
print(accuracy_score(y_test, y_pred_xgb))

print("\nAverage Score Prediction :")
print(average_precision_score(y_test, y_pred_xgb))

importance_weight = xgb_model.get_booster().get_score(importance_type ="weight")
importance_gain = xgb_model.get_booster().get_score(importance_type = "gain")
importance_cover = xgb_model.get_booster().get_score(importance_type = "cover")

print("\weight :", importance_weight)
print("\ngain :", importance_gain)
print("\ncover :", importance_cover)

features = X_train_xgb.columns

importance_df = pd.DataFrame({
    "feature" : features,
    "weight" : [
        importance_weight.get(f,0) for f in features
    ],
    "gain" : [
        importance_gain.get(f,0) for f in features
    ],
    "cover" : [
        importance_cover.get(f,0) for f in features
    ]
})

print(importance_df)

importance_types = ["weight", "gain", "cover"]

for importance_type in importance_types:
    sorted_df = importance_df.sort_values(
        by = importance_type,
        ascending = True
    )
    plt.figure(figsize = (8,5))
    plt.barh(
        sorted_df["feature"],
        sorted_df[importance_type]
    )

    plt.xlabel("features")
    plt.ylabel(importance_type)
    plt.title(f"XGBoost Feature Importance - {importance_type}")

    plt.tight_layout()
    plt.show()

skf = StratifiedKFold(
        n_splits = 5,
        shuffle = True,
        random_state = 42
    )

xgb_cv_model = XGBClassifier(
    n_estimators = 100,
    max_depth = 3,
    learning_rate = 0.1,
    objective = "binary:logistic",
    eval_metric = "logloss",
    random_state = 42,
    n_jobs = 2,
    scale_pos_weight = 28.52
)

cv_scores = cross_val_score(
    xgb_cv_model,
    X_train_xgb,
    y_train,
    cv = skf,
    scoring = "average_precision",
    n_jobs = 1
)

print("cross-validation scores :", cv_scores)
print("Mean PR-AUC :", cv_scores.mean())
print("Standard Deviation :", cv_scores.std())

lr_cv_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        class_weight="balanced",
        random_state=42,
        max_iter=1000
    ))
])

dt_cv_model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    min_samples_split=20,
    min_samples_leaf=10,
    class_weight="balanced",
    random_state=42
)

rf_cv_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    min_samples_split=20,
    min_samples_leaf=10,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=2
)

models = {
    "Logistic Regression": lr_cv_model,
    "Decision Tree": dt_cv_model,
    "Random Forest": rf_cv_model,
    "XGBoost": xgb_cv_model
}

cv_results = {}

for name, model in models.items():

    scores = cross_val_score(
        model,
        X_train_xgb,
        y_train,
        cv=skf,
        scoring="average_precision",
        n_jobs=1
    )

    cv_results[name] = scores

    print(f"\n{name}")
    print("Scores:", scores)
    print("Mean PR-AUC:", scores.mean())
    print("Standard Deviation:", scores.std())

print("Training target distribution:")
print(y_train.value_counts(normalize=True))

print("\nTesting target distribution:")
print(y_test.value_counts(normalize=True))

print("\nTraining data shape:", X_train_xgb.shape)
print("Testing data shape:", X_test_xgb.shape)

print("\nTraining feature names:")
print(X_train_xgb.columns.tolist())

print("\nTesting feature names:")
print(X_test_xgb.columns.tolist())

print("\nTest PR-AUC:", average_precision_score(y_test, y_prob_xgb))

print("\nPredicted probability summary:")
print(pd.Series(y_prob_xgb).describe())

param_dist = {
    "n_estimators": randint(100, 401),
    "max_depth": randint(2, 7),
    "learning_rate": uniform(0.01, 0.19),
    "min_child_weight": randint(1, 11),
    "gamma": uniform(0, 5),
    "subsample": uniform(0.6, 0.4),
    "colsample_bytree": uniform(0.6, 0.4),
    "reg_alpha": uniform(0, 1),
    "reg_lambda": uniform(1, 9)
}

xgb_tuning_model = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    scale_pos_weight=28.52,
    random_state=42,
    n_jobs=2
)

random_search = RandomizedSearchCV(
    estimator=xgb_tuning_model,
    param_distributions=param_dist,
    n_iter=20,
    scoring="average_precision",
    cv=skf,
    verbose=1,
    random_state=42,
    n_jobs=1
)

random_search.fit(X_train_xgb, y_train)
print("\nBest Parameters:")
print(random_search.best_params_)

print("\nBest Cross-validation PR-AUC:")
print(random_search.best_score_)

best_xgb_model = random_search.best_estimator_

tuning_results = pd.DataFrame(random_search.cv_results_)


tuning_summary = tuning_results[
    [
        "rank_test_score",
        "mean_test_score",
        "std_test_score",
        "params"
    ]
]


tuning_summary = tuning_summary.sort_values(
    by="mean_test_score",
    ascending=False
)

print(tuning_summary.head(10).to_string(index=False))

refined_param_dist = {
    "n_estimators": randint(150, 451),
    "max_depth": randint(4, 7),
    "learning_rate": uniform(0.05, 0.12),
    "min_child_weight": randint(1, 10),
    "gamma": uniform(0.5, 4.5),
    "subsample": uniform(0.65, 0.35),
    "colsample_bytree": uniform(0.65, 0.35),
    "reg_alpha": uniform(0.05, 0.75),
    "reg_lambda": uniform(1.0, 9.0)
}

refined_search = RandomizedSearchCV(
    estimator=xgb_tuning_model,
    param_distributions=refined_param_dist,
    n_iter=30,
    scoring="average_precision",
    cv=skf,
    verbose=1,
    random_state=21,
    n_jobs=1
)

refined_search.fit(X_train_xgb, y_train)

print("Best refined parameters:")
print(refined_search.best_params_)

print("Best refined CV PR-AUC:")
print(refined_search.best_score_)

best_xgb_model = refined_search.best_estimator_

# Predict probabilities
y_prob_best = best_xgb_model.predict_proba(X_test_xgb)[:, 1]

# Predict classes using default threshold
y_pred_best = best_xgb_model.predict(X_test_xgb)

# Calculate PR-AUC
best_pr_auc = average_precision_score(y_test, y_prob_best)

# Confusion matrix
best_cm = confusion_matrix(y_test, y_pred_best)

# Classification report
best_report = classification_report(y_test, y_pred_best)

print("Test PR-AUC:", best_pr_auc)
print("\nConfusion Matrix:")
print(best_cm)

print("\nClassification Report:")
print(best_report)

from sklearn.metrics import precision_score, recall_score, f1_score

thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]

for threshold in thresholds:

    y_pred_threshold = (
        y_prob_best >= threshold
    ).astype(int)

    precision = precision_score(
        y_test, y_pred_threshold
    )

    recall = recall_score(
        y_test, y_pred_threshold
    )

    f1 = f1_score(
        y_test, y_pred_threshold
    )

    print(f"\nThreshold: {threshold}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")

booster = best_xgb_model.get_booster()
dtest = xgb.DMatrix(X_test_xgb)
shap_contributions = booster.predict(
    dtest,
    pred_contribs = True
)
print(shap_contributions.shape)

shap_values = shap.Explanation(
    values=shap_contributions[:, :-1],
    base_values=shap_contributions[:, -1],
    data=X_test_xgb.values,
    feature_names=X_test_xgb.columns.tolist()
)

print(shap_values.shape)

shap.summary_plot(
    shap_values.values,
    X_test_xgb,
    show=True
)

sample_index = 0
shap.plots.waterfall(
    shap_values[sample_index]
)
features = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

X = df[features]
y = df["Machine failure"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

categorical_features = ["Type"]

numerical_features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numerical_features
        )
    ]
)

X_train_transformed = preprocessor.fit_transform(X_train)

print("Original shape:", X_train.shape)
print("Transformed shape:", X_train_transformed.shape)

final_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", refined_search.best_estimator_)
    ]
)

final_pipeline.fit(X_train, y_train)
y_pred_pipeline = final_pipeline.predict(X_test)

y_prob_pipeline = final_pipeline.predict_proba(X_test)[:, 1]
print(
    "Pipeline PR-AUC:",
    average_precision_score(y_test, y_prob_pipeline)
)

new_machine = pd.DataFrame({
    "Type": ["L"],
    "Air temperature [K]": [300.5],
    "Process temperature [K]": [310.2],
    "Rotational speed [rpm]": [1450],
    "Torque [Nm]": [52],
    "Tool wear [min]": [150]
})

joblib.dump(
    final_pipeline,
    "predictive_maintenance_pipeline.pkl"
)
print(os.path.exists("predictive_maintenance_pipeline.pkl"))

loaded_pipeline = joblib.load(
    "predictive_maintenance_pipeline.pkl"
)

print("Model loaded successfully!")
print(loaded_pipeline)

w_machine = pd.DataFrame({
    "Type": ["L"],
    "Air temperature [K]": [300.5],
    "Process temperature [K]": [310.2],
    "Rotational speed [rpm]": [1450],
    "Torque [Nm]": [52],
    "Tool wear [min]": [150]
})

prediction = loaded_pipeline.predict(new_machine)

probability = loaded_pipeline.predict_proba(new_machine)[0][1]

print("Predicted class:", prediction[0])
print("Failure probability:", probability)