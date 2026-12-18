
"""
03_model_training.py

Machine learning model development pipeline.

Purpose:
    Develop and evaluate eight prediction models using
    repeated nested cross-validation within the development
    cohort, followed by final model fitting using the
    entire development cohort.

Algorithms:
    1. Logistic Regression (LR)
    2. Decision Tree (DT)
    3. Random Forest (RF)
    4. Support Vector Machine (SVM)
    5. Gradient Boosting (GB)
    6. XGBoost
    7. LightGBM
    8. CatBoost

Methodological principles:
    - Development cohort only.
    - All 17 prespecified predictors are retained.
    - No additional data-driven predictor selection.
    - No class resampling or synthetic data generation.
    - Outer loop: 5-fold stratified CV, repeated 5 times.
    - Inner loop: 5-fold CV for hyperparameter tuning only.
    - Preprocessing is fitted independently within each
      training fold.
    - Final hyperparameters are re-estimated using the
      entire development cohort after nested CV.
    - The independent temporal validation cohort is not
      used for model development or optimization.

Outputs:
    - nested_cv_results.csv
    - nested_cv_summary.csv
    - final_models dictionary

"""

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)
from sklearn.base import clone

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.svm import SVC

from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    RepeatedStratifiedKFold
)

from sklearn.metrics import roc_auc_score

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


# ==========================================================
# 1. Define candidate models
# ==========================================================

def define_models(random_state=42):
    """
    Define all eight candidate algorithms.

    Returns
    -------
    models : dict
        Dictionary containing the candidate models.
    """

    models = {

        "LR": Pipeline(
            steps=[
                (
                    "scaler",
                    StandardScaler()
                ),
                (
                    "model",
                    LogisticRegression(
                        max_iter=5000,
                        random_state=random_state
                    )
                )
            ]
        ),

        "DT": DecisionTreeClassifier(
            random_state=random_state
        ),

        "RF": RandomForestClassifier(
            random_state=random_state
        ),

        "SVM": Pipeline(
            steps=[
                (
                    "scaler",
                    StandardScaler()
                ),
                (
                    "model",
                    SVC(
                        probability=True,
                        random_state=random_state
                    )
                )
            ]
        ),

        "GB": GradientBoostingClassifier(
            random_state=random_state
        ),

        "XGBoost": XGBClassifier(
            random_state=random_state,
            eval_metric="logloss"
        ),

        "LightGBM": LGBMClassifier(
            random_state=random_state,
            verbosity=-1
        ),

        "CatBoost": CatBoostClassifier(
            random_state=random_state,
            verbose=False
        )

    }

    return models


# ==========================================================
# 2. Define hyperparameter search spaces
# ==========================================================

def define_parameter_spaces():
    """
    Define the original hyperparameter search spaces.

    The search ranges are retained from the original
    model development pipeline.
    """

    parameter_spaces = {

        # Logistic regression
        "LR": {
            "model__C": [
                0.001,
                0.01,
                0.1,
                1,
                10,
                100
            ]
        },

        # Decision tree
        "DT": {
            "max_depth": [
                None,
                3,
                5,
                7,
                10
            ],

            "min_samples_split": [
                2,
                5,
                10
            ],

            "min_samples_leaf": [
                1,
                3,
                5,
                10
            ],

            "criterion": [
                "gini",
                "entropy"
            ]
        },

        # Random forest
        "RF": {
            "n_estimators": [
                200,
                500,
                800
            ],

            "max_depth": [
                None,
                5,
                10,
                20
            ],

            "min_samples_split": [
                2,
                5,
                10
            ],

            "min_samples_leaf": [
                1,
                2,
                5
            ],

            "max_features": [
                "sqrt",
                "log2"
            ]
        },

        # Support vector machine
        "SVM": {
            "model__C": [
                0.01,
                0.1,
                1,
                10,
                100
            ],

            "model__gamma": [
                "scale",
                "auto"
            ]
        },

        # Gradient boosting
        "GB": {
            "n_estimators": [
                100,
                300,
                500
            ],

            "learning_rate": [
                0.01,
                0.05,
                0.1
            ],

            "max_depth": [
                2,
                3,
                5
            ],

            "subsample": [
                0.7,
                0.9,
                1.0
            ]
        },

        # XGBoost
        "XGBoost": {
            "n_estimators": [
                100,
                300,
                500
            ],

            "learning_rate": [
                0.01,
                0.05,
                0.1
            ],

            "max_depth": [
                2,
                3,
                5
            ],

            "subsample": [
                0.7,
                0.9,
                1.0
            ],

            "colsample_bytree": [
                0.7,
                0.9,
                1.0
            ],

            "reg_lambda": [
                1,
                5,
                10
            ]
        },

        # LightGBM
        "LightGBM": {
            "n_estimators": [
                100,
                300,
                500
            ],

            "learning_rate": [
                0.01,
                0.05,
                0.1
            ],

            "num_leaves": [
                15,
                31,
                63
            ],

            "max_depth": [
                -1,
                5,
                10
            ],

            "feature_fraction": [
                0.7,
                0.9,
                1.0
            ]
        },

        # CatBoost
        "CatBoost": {
            "iterations": [
                200,
                500
            ],

            "depth": [
                4,
                6,
                8
            ],

            "learning_rate": [
                0.01,
                0.05,
                0.1
            ],

            "l2_leaf_reg": [
                1,
                3,
                5
            ]
        }

    }

    return parameter_spaces


# ==========================================================
# 3. Build preprocessing and modeling pipeline
# ==========================================================

def build_model_pipeline(
    model,
    categorical_features,
    continuous_features
):
    """
    Construct a complete preprocessing and modeling pipeline.

    Categorical predictors:
        One-hot encoding.

    Continuous predictors:
        Passed through without transformation.

    Preprocessing is fitted only on the corresponding
    training data within each cross-validation fold.
    """

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                categorical_features
            ),

            (
                "continuous",
                "passthrough",
                continuous_features
            )
        ],
        remainder="drop"
    )

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),

            (
                "estimator",
                clone(model)
            )
        ]
    )

    return pipeline


# ==========================================================
# 4. Repeated nested cross-validation
# ==========================================================

def nested_cross_validation(
    X_development,
    y_development,
    categorical_features,
    continuous_features,
    n_iter=100,
    scoring="roc_auc",
    random_state=42
):
    """
    Perform repeated nested cross-validation.

    Outer loop:
        5-fold stratified cross-validation,
        repeated 5 times.

    Inner loop:
        5-fold stratified cross-validation,
        used exclusively for hyperparameter tuning.

    Model preprocessing:
        Fitted separately within each training fold.

    Final model fitting:
        Optimal hyperparameters are re-estimated using
        the entire development cohort after nested CV.

    Parameters
    ----------
    X_development : pandas.DataFrame
        Raw predictors from the development cohort.
        Must contain the prespecified predictors before
        fold-specific preprocessing.

    y_development : pandas.Series
        Binary outcome of the development cohort.

    categorical_features : list
        Names of categorical predictors.

    continuous_features : list
        Names of continuous predictors.

    n_iter : int
        Number of parameter settings sampled in randomized
        hyperparameter search.

    scoring : str
        Hyperparameter optimization metric.

    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    results_df : pandas.DataFrame
        Outer-fold performance results.

    summary_df : pandas.DataFrame
        Mean and standard deviation of outer-fold AUC.

    final_models : dict
        Final fitted models using the entire development
        cohort.
    """

    # ------------------------------------------------------
    # 4.1 Input validation
    # ------------------------------------------------------

    if not isinstance(X_development, pd.DataFrame):
        raise TypeError(
            "X_development must be a pandas DataFrame "
            "containing the raw predictors."
        )

    if not isinstance(y_development, pd.Series):
        y_development = pd.Series(
            y_development,
            index=X_development.index
        )

    if len(X_development) != len(y_development):
        raise ValueError(
            "X_development and y_development "
            "must contain the same number of observations."
        )

    if not X_development.index.equals(y_development.index):
        raise ValueError(
            "The indices of X_development and y_development "
            "must be aligned."
        )

    if X_development.isnull().any().any():
        raise ValueError(
            "Missing predictor values were detected. "
            "Apply the prespecified missing-data handling "
            "procedure before model training."
        )

    if y_development.isnull().any():
        raise ValueError(
            "Missing outcome values were detected."
        )

    if y_development.nunique() != 2:
        raise ValueError(
            "The outcome must contain exactly two classes."
        )

    if len(categorical_features) == 0 and len(
        continuous_features
    ) == 0:
        raise ValueError(
            "At least one predictor must be specified."
        )

    specified_features = (
        list(categorical_features)
        + list(continuous_features)
    )

    if len(specified_features) != len(set(specified_features)):
        raise ValueError(
            "A predictor cannot be listed in both "
            "categorical_features and continuous_features."
        )

    if set(specified_features) != set(X_development.columns):
        raise ValueError(
            "The categorical and continuous feature lists "
            "must jointly match the columns of X_development."
        )

    class_counts = y_development.value_counts()

    if class_counts.min() < 5:
        raise ValueError(
            "Each outcome class must contain at least "
            "five observations for 5-fold stratified CV."
        )

    # ------------------------------------------------------
    # 4.2 Define candidate models and parameter spaces
    # ------------------------------------------------------

    models = define_models(
        random_state=random_state
    )

    parameter_spaces = define_parameter_spaces()

    nested_results = []

    # ------------------------------------------------------
    # 4.3 Define outer cross-validation
    # ------------------------------------------------------

    outer_cv = RepeatedStratifiedKFold(
        n_splits=5,
        n_repeats=5,
        random_state=random_state
    )

    # ------------------------------------------------------
    # 4.4 Outer cross-validation loop
    # ------------------------------------------------------

    for outer_index, (train_idx, test_idx) in enumerate(
        outer_cv.split(
            X_development,
            y_development
        )
    ):

        X_train = X_development.iloc[train_idx]
        X_test = X_development.iloc[test_idx]

        y_train = y_development.iloc[train_idx]
        y_test = y_development.iloc[test_idx]

        repeat_number = outer_index // 5 + 1
        fold_number = outer_index % 5 + 1

        print(
            f"\nOuter repeat {repeat_number}/5, "
            f"fold {fold_number}/5"
        )

        # --------------------------------------------------
        # 4.5 Define inner cross-validation
        # --------------------------------------------------

        inner_cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=random_state
        )

        # --------------------------------------------------
        # 4.6 Train and evaluate each candidate model
        # --------------------------------------------------

        for name, model in models.items():

            print(
                f"Training model: {name}"
            )

            pipeline = build_model_pipeline(
                model=model,
                categorical_features=categorical_features,
                continuous_features=continuous_features
            )

            # Preserve the original parameter spaces.
            # Prefixes reflect the nested Pipeline structure.

            parameter_space = {
                f"estimator__{key}": value
                for key, value in parameter_spaces[name].items()
            }

            search = RandomizedSearchCV(
                estimator=pipeline,
                param_distributions=parameter_space,
                n_iter=n_iter,
                scoring=scoring,
                cv=inner_cv,
                random_state=random_state,
                n_jobs=-1,
                refit=True,
                error_score="raise"
            )

            # Hyperparameter tuning is performed using
            # the outer training fold only.

            search.fit(
                X_train,
                y_train
            )

            # The selected estimator is evaluated on
            # the untouched outer test fold.

            probability = search.best_estimator_.predict_proba(
                X_test
            )[:, 1]

            outer_auc = roc_auc_score(
                y_test,
                probability
            )

            nested_results.append({

                "Model": name,

                "Repeat": repeat_number,

                "Fold": fold_number,

                "AUC": outer_auc,

                "Best_parameters": str(
                    search.best_params_
                )

            })

            print(
                f"{name} outer-fold AUC: "
                f"{outer_auc:.4f}"
            )

    # ------------------------------------------------------
    # 4.7 Store outer-fold results
    # ------------------------------------------------------

    results_df = pd.DataFrame(
        nested_results
    )

    # ------------------------------------------------------
    # 4.8 Summarize outer-fold AUC
    # ------------------------------------------------------

    summary_df = (
        results_df
        .groupby("Model")["AUC"]
        .agg(
            Mean_AUC="mean",
            SD_AUC="std"
        )
        .reset_index()
    )

    # ------------------------------------------------------
    # 4.9 Re-estimate optimal hyperparameters using
    #     the entire development cohort
    # ------------------------------------------------------

    final_models = {}

    final_inner_cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=random_state
    )

    print(
        "\nRe-estimating final model parameters "
        "using the entire development cohort."
    )

    for name, model in models.items():

        print(
            f"Final model fitting: {name}"
        )

        pipeline = build_model_pipeline(
            model=model,
            categorical_features=categorical_features,
            continuous_features=continuous_features
        )

        parameter_space = {
            f"estimator__{key}": value
            for key, value in parameter_spaces[name].items()
        }

        final_search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=parameter_space,
            n_iter=n_iter,
            scoring=scoring,
            cv=final_inner_cv,
            random_state=random_state,
            n_jobs=-1,
            refit=True,
            error_score="raise"
        )

        final_search.fit(
            X_development,
            y_development
        )

        final_models[name] = {

            "model": final_search.best_estimator_,

            "best_parameters":
                final_search.best_params_,

            "best_cv_score":
                final_search.best_score_

        }

    return (
        results_df,
        summary_df,
        final_models
    )


# ==========================================================
# 5. Save nested cross-validation results
# ==========================================================

def save_nested_cv_results(
    results_df,
    summary_df,
    output_dir="."
):
    """
    Save detailed outer-fold results and summary statistics.
    """

    results_df.to_csv(
        f"{output_dir}/nested_cv_results.csv",
        index=False
    )

    summary_df.to_csv(
        f"{output_dir}/nested_cv_summary.csv",
        index=False
    )

    print(
        "\nNested cross-validation results saved."
    )


# ==========================================================
# 6. Main module information
# ==========================================================

if __name__ == "__main__":

    print(
        """
        Repeated nested cross-validation module.

        Development cohort:
            Development cohort only.

        Outer cross-validation:
            5-fold stratified CV,
            repeated 5 times.

        Inner cross-validation:
            5-fold stratified CV,
            used exclusively for hyperparameter tuning.

        Candidate models:
            LR, DT, RF, SVM, GB,
            XGBoost, LightGBM, CatBoost.

        Preprocessing:
            Fitted independently within each training fold.

        Final model fitting:
            Hyperparameters re-estimated using the
            entire development cohort.

        The independent temporal validation cohort
        is not used in this module.

        Call nested_cross_validation() with the
        development predictors, outcome, and feature lists.
        """
    )
