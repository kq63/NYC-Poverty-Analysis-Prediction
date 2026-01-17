import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def load_yearly_data(filename: str, year: int) -> pd.DataFrame:
    """
    Read yearly data from a CSV file and add a Year column
    """
    print(f"Loading {filename} ...")
    df = pd.read_csv(filename, low_memory=False)
    df["Year"] = year
    return df


def main():
    # Understand the directory structure
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(script_dir, "dataset")
    
    # Define all data files with their corresponding years
    # Note: 2010-2014 files have different date suffix (20251211) than 2015-2018 (20251118)
    files_years = [
        ("NYCgov_Poverty_Measure_Data_(2010)_20251211.csv", 2010),
        ("NYCgov_Poverty_Measure_Data_(2011)_20251211.csv", 2011),
        ("NYCgov_Poverty_Measure_Data_(2012)_20251211.csv", 2012),
        ("NYCgov_Poverty_Measure_Data_(2013)_20251211.csv", 2013),
        ("NYCgov_Poverty_Measure_Data_(2014)_20251211.csv", 2014),
        ("NYCgov_Poverty_Measure_Data_(2015)_20251118.csv", 2015),
        ("NYCgov_Poverty_Measure_Data_(2016)_20251118.csv", 2016),
        ("NYCgov_Poverty_Measure_Data_(2017)_20251118.csv", 2017),
        ("NYCgov_Poverty_Measure_Data_(2018)_20251118.csv", 2018),
    ]

    all_dfs = []
    for fname, year in files_years:
        # Build full file path
        file_path = os.path.join(dataset_dir, fname)
        if not os.path.exists(file_path):
            print(f"Warning: {file_path} not found, skipping this year.")
            continue
        all_dfs.append(load_yearly_data(file_path, year))

    if not all_dfs:
        raise RuntimeError("No CSV files were successfully read. Please check the file names and paths.")

    df = pd.concat(all_dfs, ignore_index=True)
    print("Combined data shape:", df.shape)

    # Convert numeric columns to proper types
    numeric_cols = [
        "EST_PovGap",
        "NYCgov_Income",
        "EST_Childcare",
        "EST_Commuting",
        "EST_EITC",
        "EST_FICAtax",
        "EST_HEAP",
        "EST_Housing",
        "EST_IncomeTax",
        "EST_MOOP",
        "TotalWorkHrs_PU",
        "WAGP_adj",
        "PreTaxIncome_PU",
        "AGEP",
    ]
    
    for col in numeric_cols:
        if col in df.columns:
            # Convert to numeric, coerce errors to NaN
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # --------------------------------------------------------------------------
    # Time series analysis
    # --------------------------------------------------------------------------
    if "NYCgov_Pov_Stat" in df.columns:
        # Assume 1 = below poverty line, 2 = not poor
        ts_summary = (
            df.assign(Poor=lambda x: (x["NYCgov_Pov_Stat"] == 1).astype(int))
            .groupby("Year")
            .agg(
                poverty_rate=("Poor", "mean"),
                avg_povgap=("EST_PovGap", "mean"),
            )
        )
        print("\nTime series summary (poverty rate & avg poverty gap):")
        print(ts_summary)

        # Visualize
        try:
            fig, ax1 = plt.subplots()
            ax1.set_xlabel("Year")
            ax1.set_ylabel("Poverty rate", fontweight="bold")
            ax1.plot(ts_summary.index, ts_summary["poverty_rate"], marker="o")
            ax1.grid(True, alpha=0.3)

            ax2 = ax1.twinx()
            ax2.set_ylabel("Average poverty gap", fontweight="bold")
            ax2.plot(ts_summary.index, ts_summary["avg_povgap"], marker="s", linestyle="--")

            # Get year range dynamically
            year_min = ts_summary.index.min()
            year_max = ts_summary.index.max()
            plt.title(f"NYC Poverty Rate and Average Poverty Gap ({year_min}–{year_max})")
            plt.tight_layout()
            plt.show()
        except Exception as e:
            print("Plotting failed (maybe running in a non-GUI environment):", e)
    else:
        print("NYCgov_Pov_Stat not found, skipping time-series summary.")

    # --------------------------------------------------------------------------
    # Construct HighPoverty label, prepare classification model data
    # --------------------------------------------------------------------------

    # Only keep records with non-missing EST_PovGap
# Construct HighPoverty label, prepare classification model data
    #   👉 使用官方贫困状态 NYCgov_Pov_Stat 定义标签
    #      1 = poor, 其他 = not poor
    # --------------------------------------------------------------------------

    if "NYCgov_Pov_Stat" not in df.columns:
        raise ValueError("NYCgov_Pov_Stat column not found in data – cannot define HighPoverty label.")

    # 只保留 NYCgov_Pov_Stat 非缺失的记录
    model_df = df[~df["NYCgov_Pov_Stat"].isna()].copy()

    # HighPoverty = 1 表示 NYC 官方贫困线以下
    model_df["HighPoverty"] = (model_df["NYCgov_Pov_Stat"] == 1).astype(int)

    print("\nHighPoverty class distribution (counts):")
    print(model_df["HighPoverty"].value_counts())
    print("\nHighPoverty class distribution (proportion):")
    print(model_df["HighPoverty"].value_counts(normalize=True))

    # Select features for modeling
    numeric_features = [
        "AGEP",
        "NYCgov_Income",
        "EST_Childcare",
        "EST_Commuting",
        "EST_Housing",
        "EST_MOOP",
        "TotalWorkHrs_PU",
        "WAGP_adj",
        "PreTaxIncome_PU",
    ]

    categorical_features = [
        "SEX",
        "Boro",
        "CitizenStatus",
        "EducAttain",
        "Ethnicity",
        "FamType_PU",
        "FTPTWork",
        "TEN",
        "HHT",
    ]

    # Ensure these columns exist
    numeric_features = [c for c in numeric_features if c in model_df.columns]
    categorical_features = [c for c in categorical_features if c in model_df.columns]

    print("\nNumeric features used:", numeric_features)
    print("Categorical features used:", categorical_features)
    
    # Check missing values before processing
    cols_for_model = numeric_features + categorical_features + ["HighPoverty"]
    print(f"\nData shape before filtering: {model_df.shape}")
    print("Missing values in selected columns:")
    missing_info = model_df[cols_for_model].isna().sum()
    print(missing_info[missing_info > 0])

    # Filter and copy only relevant columns
    model_df = model_df[cols_for_model].copy()
    
    # Handle missing values:
    # For numeric features, fill with median (or 0 if all are missing)
    for col in numeric_features:
        if model_df[col].isna().any():
            fill_value = model_df[col].median() if not model_df[col].isna().all() else 0
            model_df[col] = model_df[col].fillna(fill_value)
            print(f"Filled {col} missing values with {fill_value:.2f}")
    
    # For categorical features, fill with mode (or 'Unknown' if all are missing)
    for col in categorical_features:
        if model_df[col].isna().any():
            mode_value = model_df[col].mode()[0] if not model_df[col].isna().all() else "Unknown"
            model_df[col] = model_df[col].fillna(mode_value)
            print(f"Filled {col} missing values with '{mode_value}'")
    
    # Only drop rows where HighPoverty is missing (should not happen, but safe)
    model_df = model_df.dropna(subset=["HighPoverty"])
    print(f"\nModeling data shape after handling missing values: {model_df.shape}")
    
    # Validate that we have data
    if model_df.shape[0] == 0:
        raise ValueError(
            "No data available for modeling after preprocessing. "
            "Please check the data files and ensure they contain the required columns."
        )

    # Ensure numeric columns are float
    for col in numeric_features:
        model_df[col] = model_df[col].astype(float)

    # One-hot encode categorical variables
    model_df = pd.get_dummies(model_df, columns=categorical_features, drop_first=True)

    # Split features and labels
    X = model_df.drop("HighPoverty", axis=1)
    y = model_df["HighPoverty"]

    # Split training and test sets
    # Use stratified split to preserve class balance in train & test
    if len(y) < 2 or len(y.unique()) < 2:
        print("Warning: Not enough samples or classes for stratified split. Using regular split.")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )

    # Standardize all features (z-score) for better convergence of Logistic & NN
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # --------------------------------------------------------------------------
    # Train four classification models: Logistic, Naive Bayes, Decision Tree, Neural Network
    # --------------------------------------------------------------------------

    models = {}

    # Logistic Regression
    log_reg = LogisticRegression(max_iter=1000, n_jobs=-1)
    log_reg.fit(X_train_scaled, y_train)
    models["Logistic Regression"] = log_reg

    # Naive Bayes
    nb = GaussianNB()
    nb.fit(X_train_scaled, y_train)
    models["Naive Bayes"] = nb

    # Decision Tree
    tree = DecisionTreeClassifier(
        max_depth=6,  # Limit depth to prevent overfitting
        random_state=42,
    )
    tree.fit(X_train, y_train)  # Trees don't necessarily need scaling
    models["Decision Tree"] = tree

    # Neural Network (MLP)
    nn = MLPClassifier(
        hidden_layer_sizes=(8,),  # 1 layer with 8 neurons
        activation="relu",
        solver="adam",
        max_iter=200,
        random_state=42,
    )
    nn.fit(X_train_scaled, y_train)
    models["Neural Network (MLP)"] = nn

    # --------------------------------------------------------------------------
    # Evaluate model performance
    # --------------------------------------------------------------------------

    print("\n================ Model Performance ================\n")

    for name, model in models.items():
        if name == "Decision Tree":
            # Tree models use unscaled features
            y_pred = model.predict(X_test)
        else:
            y_pred = model.predict(X_test_scaled)

        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)

        print(f"--- {name} ---")
        print(f"Accuracy: {acc:.4f}")
        print("Confusion matrix:")
        print(cm)
        print("Classification report:")
        print(classification_report(y_test, y_pred, digits=4))
        print()

    print("Done.")


if __name__ == "__main__":
    main()

