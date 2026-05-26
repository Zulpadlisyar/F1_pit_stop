import os

import kagglehub
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

TARGET_COLUMN = "PitNextLap"
ID_COLUMN = "id"
COMPETITION = "playground-series-s6e5"

CATEGORICAL_COLUMNS = ["Driver", "Compound", "Race", "Year", "PitStop", "Stint"]
PAIRWISE_TARGET_COLUMNS = [("Driver", "Race"), ("Race", "Compound"), ("Driver", "Compound"), ("Year", "Race")]
PAIRWISE_K_VALUES = {
    ("Driver", "Race"): 50,
    ("Race", "Compound"): 30,
    ("Driver", "Compound"): 80,
    ("Year", "Race"): 50,
}


def load_data(path: str):
    train_path = os.path.join(path, "train.csv")
    test_path = os.path.join(path, "test.csv")
    sample_path = os.path.join(path, "sample_submission.csv")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    sample_submission = pd.read_csv(sample_path)

    train_df.columns = train_df.columns.str.replace(" ", "_", regex=False)
    test_df.columns = test_df.columns.str.replace(" ", "_", regex=False)

    return train_df, test_df, sample_submission


def describe_dataset(train_df: pd.DataFrame, test_df: pd.DataFrame):
    print("Train shape:", train_df.shape)
    print("Test shape:", test_df.shape)
    print("Train missing values:\n", train_df.isnull().sum(), sep="")
    print("Test missing values:\n", test_df.isnull().sum(), sep="")
    print("Target distribution:\n", train_df[TARGET_COLUMN].value_counts(), sep="")
    print("Target distribution (%)\n", train_df[TARGET_COLUMN].value_counts(normalize=True) * 100, sep="")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["remaining_tyre"] = df["TyreLife"] - df["Cumulative_Degradation"]
    df["remaining_ratio"] = df["remaining_tyre"] / (df["TyreLife"] + 1)
    df["lap_time_pct"] = df["LapTime_(s)"] * df["RaceProgress"]
    df["tyre_life_ratio"] = df["TyreLife"] / (df["LapNumber"] + 1)
    df["deg_per_tyre"] = df["Cumulative_Degradation"] / (df["TyreLife"] + 1)
    df["position_progress"] = df["Position"] * df["RaceProgress"]
    df["position_change_abs"] = df["Position_Change"].abs()
    df["race_tyre_interaction"] = df["RaceProgress"] * df["TyreLife"]
    df["lap_delta_progress"] = df["LapTime_Delta"] * df["RaceProgress"]
    df["position_change_ratio"] = df["Position_Change"] / (df["Position"] + 1)
    df["degradation_progress"] = df["Cumulative_Degradation"] * df["RaceProgress"]
    df["lap_time_tyre"] = df["LapTime_(s)"] * df["TyreLife"]
    df["position_change_progress"] = df["Position_Change"] * df["RaceProgress"]
    df["tyre_age"] = df["LapNumber"] - df["Stint"]
    df["lap_progress_ratio"] = df["LapNumber"] / (df["RaceProgress"] + 1e-9)
    df["lap_delta_abs"] = df["LapTime_Delta"].abs()
    df["position_lap_diff"] = df["Position"] - df["LapNumber"]
    df["progress_on_tyres"] = df["RaceProgress"] * df["TyreLife"]
    df["cumulative_ratio"] = df["Cumulative_Degradation"] / (df["RaceProgress"] + 1e-3)
    df["year_pitshift"] = df["Year"] * df["PitStop"]
    df["pitstop_year_ratio"] = df["PitStop"] / (df["Year"] + 1)
    df["lap_tyre_frac"] = df["LapNumber"] / (df["TyreLife"] + 1)
    df["lap_to_progress"] = df["LapNumber"] / (df["RaceProgress"] + 1e-9)
    df["lap_to_tyre"] = df["LapNumber"] / (df["TyreLife"] + 1)
    df["lap_time_ratio"] = df["LapTime_(s)"] / (df["LapTime_Delta"].abs() + 1e-9)
    df["position_change_per_lap"] = df["Position_Change"] / (df["LapNumber"] + 1)
    df["lap_progress_diff"] = df["LapNumber"] - df["RaceProgress"]
    df["tyre_usage"] = df["Cumulative_Degradation"] / (df["TyreLife"] + 1e-9)
    return df


def label_encode(train_df: pd.DataFrame, test_df: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = train_df.copy()
    test_df = test_df.copy()

    for col in columns:
        encoder = LabelEncoder()
        combined = pd.concat([train_df[col].astype(str), test_df[col].astype(str)], axis=0)
        encoder.fit(combined)
        train_df[col] = encoder.transform(train_df[col].astype(str))
        test_df[col] = encoder.transform(test_df[col].astype(str))

    return train_df, test_df


def add_count_features(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    df = df.copy()
    for col in columns:
        df[f"{col}_count"] = df.groupby(col)[col].transform("count")
    return df


def get_features(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in [ID_COLUMN, TARGET_COLUMN]]


def build_model() -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="binary",
        boosting_type="gbdt",
        n_estimators=3500,
        learning_rate=0.012,
        num_leaves=256,
        max_depth=16,
        min_child_samples=15,
        subsample=0.9,
        colsample_bytree=0.82,
        reg_alpha=0.25,
        reg_lambda=0.6,
        random_state=42,
        n_jobs=-1,
    )


def build_target_encoding(train_df: pd.DataFrame, y: pd.Series, columns: list[str], k_values: dict[str, int], prior: float) -> dict[str, pd.Series]:
    mapping = {}

    for col in columns:
        agg = pd.DataFrame({"mean": y.groupby(train_df[col]).mean(), "count": train_df[col].value_counts()})
        k = k_values.get(col, 20)
        agg["smooth"] = (agg["mean"] * agg["count"] + prior * k) / (agg["count"] + k)
        mapping[col] = agg["smooth"]

    return mapping


def apply_target_encoding(df: pd.DataFrame, mapping: dict[str, pd.Series], columns: list[str], prior: float) -> pd.DataFrame:
    encoded = pd.DataFrame(index=df.index)
    for col in columns:
        encoded[f"{col}_rate"] = df[col].map(mapping[col]).fillna(prior)
    return encoded


def build_pairwise_target_encoding(train_df: pd.DataFrame, y: pd.Series, pairs: list[tuple[str, str]], k_values: dict[tuple[str, str], int], prior: float) -> dict[tuple[str, str], pd.Series]:
    mapping: dict[tuple[str, str], pd.Series] = {}
    for col1, col2 in pairs:
        agg = pd.DataFrame(
            {
                "mean": y.groupby([train_df[col1], train_df[col2]]).mean(),
                "count": train_df.groupby([col1, col2]).size(),
            }
        )
        k = k_values.get((col1, col2), 20)
        agg["smooth"] = (agg["mean"] * agg["count"] + prior * k) / (agg["count"] + k)
        mapping[(col1, col2)] = agg["smooth"]
    return mapping


def apply_pairwise_target_encoding(df: pd.DataFrame, mapping: dict[tuple[str, str], pd.Series], pairs: list[tuple[str, str]], prior: float) -> pd.DataFrame:
    encoded = pd.DataFrame(index=df.index)
    for col1, col2 in pairs:
        encoded[f"{col1}_{col2}_rate"] = df.set_index([col1, col2]).index.map(mapping[(col1, col2)]).fillna(prior)
    return encoded


def train_and_evaluate(train_df: pd.DataFrame):
    train_df = add_features(train_df)
    train_df = add_count_features(train_df, CATEGORICAL_COLUMNS)

    features = get_features(train_df)
    X = train_df[features]
    y = train_df[TARGET_COLUMN]

    X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    prior = y_train.mean()

    mapping = build_target_encoding(
        X_train,
        y_train,
        CATEGORICAL_COLUMNS,
        {"Driver": 120, "Race": 40, "Compound": 20, "Year": 60, "PitStop": 20, "Stint": 20},
        prior,
    )
    pairwise_mapping = build_pairwise_target_encoding(X_train, y_train, PAIRWISE_TARGET_COLUMNS, PAIRWISE_K_VALUES, prior)

    train_rate = apply_target_encoding(X_train, mapping, CATEGORICAL_COLUMNS, prior)
    valid_rate = apply_target_encoding(X_valid, mapping, CATEGORICAL_COLUMNS, prior)
    train_pairwise = apply_pairwise_target_encoding(X_train, pairwise_mapping, PAIRWISE_TARGET_COLUMNS, prior)
    valid_pairwise = apply_pairwise_target_encoding(X_valid, pairwise_mapping, PAIRWISE_TARGET_COLUMNS, prior)

    X_train = pd.concat(
        [X_train.reset_index(drop=True), train_rate.reset_index(drop=True), train_pairwise.reset_index(drop=True)],
        axis=1,
    )
    X_valid = pd.concat(
        [X_valid.reset_index(drop=True), valid_rate.reset_index(drop=True), valid_pairwise.reset_index(drop=True)],
        axis=1,
    )

    model = build_model()
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_valid, y_valid)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(150), lgb.log_evaluation(0)],
    )

    valid_pred = model.predict_proba(X_valid)[:, 1]
    score = roc_auc_score(y_valid, valid_pred)
    print("Validation ROC-AUC:", score)
    return model, score


def train_final_model(train_df: pd.DataFrame):
    train_df = add_features(train_df)
    train_df = add_count_features(train_df, CATEGORICAL_COLUMNS)

    features = get_features(train_df)
    X = train_df[features]
    y = train_df[TARGET_COLUMN]
    prior = y.mean()

    mapping = build_target_encoding(
        X,
        y,
        CATEGORICAL_COLUMNS,
        {"Driver": 120, "Race": 40, "Compound": 20, "Year": 60, "PitStop": 20, "Stint": 20},
        prior,
    )
    pairwise_mapping = build_pairwise_target_encoding(X, y, PAIRWISE_TARGET_COLUMNS, PAIRWISE_K_VALUES, prior)

    rate_features = apply_target_encoding(X, mapping, CATEGORICAL_COLUMNS, prior)
    pairwise_rate_features = apply_pairwise_target_encoding(X, pairwise_mapping, PAIRWISE_TARGET_COLUMNS, prior)
    X = pd.concat(
        [X.reset_index(drop=True), rate_features.reset_index(drop=True), pairwise_rate_features.reset_index(drop=True)],
        axis=1,
    )

    model = build_model()
    model.fit(X, y)
    return model, features + rate_features.columns.tolist() + pairwise_rate_features.columns.tolist(), mapping, pairwise_mapping, prior


def create_submission(
    test_df: pd.DataFrame,
    model: lgb.LGBMClassifier,
    feature_names: list[str],
    mapping: dict[str, pd.Series],
    pairwise_mapping: dict[tuple[str, str], pd.Series],
    prior: float,
    filename: str = "submission.csv",
):
    test_df = add_features(test_df)
    test_df = add_count_features(test_df, CATEGORICAL_COLUMNS)

    rate_features = apply_target_encoding(test_df, mapping, CATEGORICAL_COLUMNS, prior)
    pairwise_rate_features = apply_pairwise_target_encoding(test_df, pairwise_mapping, PAIRWISE_TARGET_COLUMNS, prior)

    test_df = pd.concat(
        [test_df.reset_index(drop=True), rate_features.reset_index(drop=True), pairwise_rate_features.reset_index(drop=True)],
        axis=1,
    )
    X_test = test_df[feature_names]

    test_pred = model.predict_proba(X_test)[:, 1]
    submission = pd.DataFrame({ID_COLUMN: test_df[ID_COLUMN], TARGET_COLUMN: test_pred})
    submission.to_csv(filename, index=False)
    print(f"Saved submission to {filename}")
    print(submission.head())


def main():
    path = kagglehub.competition_download(COMPETITION)
    train_df, test_df, _ = load_data(path)

    describe_dataset(train_df, test_df)

    train_df, test_df = label_encode(train_df, test_df, CATEGORICAL_COLUMNS)
    model, validation_score = train_and_evaluate(train_df)
    final_model, feature_names, mapping, pairwise_mapping, prior = train_final_model(train_df)
    create_submission(test_df, final_model, feature_names, mapping, pairwise_mapping, prior)


if __name__ == "__main__":
    main()
