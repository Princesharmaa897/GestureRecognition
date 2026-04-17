import argparse
import glob
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


def find_dataset_file(folder: str) -> str:
    candidates = []
    for pattern in ["*myo*.csv", "*emg*.csv", "*gesture*.csv", "*.csv"]:
        candidates.extend(glob.glob(os.path.join(folder, pattern)))
    
    # Exclude the results file
    candidates = [p for p in candidates if not p.endswith("gesture_recognition_results.csv")]
    candidates = sorted(set(os.path.abspath(p) for p in candidates))
    
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise FileNotFoundError(
            "Multiple candidate CSV files were found in the experiment folder:\n"
            + "\n".join(candidates)
            + "\nSpecify the dataset explicitly with the --data argument."
        )
    raise FileNotFoundError(
        "No CSV file was found in the experiment folder. "
        "Place the MYO sEMG dataset in the same folder as Code.py or use the --data argument."
    )


def load_dataset(csv_path: str, label_column: str = "label") -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset file not found: {csv_path}.\n"
            "Update the `--data` argument, place the dataset in the experiment folder, or run with `--demo`."
        )
    df = pd.read_csv(csv_path)
    return df


def generate_synthetic_dataset(n_samples: int = 1000, n_channels: int = 8, label_column: str = "gesture") -> pd.DataFrame:
    np.random.seed(42)
    gestures = ["Rock", "Scissors", "Paper", "OK"]
    samples_per_class = n_samples // len(gestures)
    records = []

    for gesture in gestures:
        base = np.random.uniform(-1, 1, size=n_channels)
        for _ in range(samples_per_class):
            sample = base + np.random.normal(0, 0.5, size=n_channels)
            records.append(list(sample) + [gesture])

    columns = [f"channel_{i+1}" for i in range(n_channels)] + [label_column]
    return pd.DataFrame(records, columns=columns)


def summarize_dataset(df: pd.DataFrame, label_column: str) -> None:
    print("Dataset shape:", df.shape)
    print("\nColumn names:", df.columns.tolist())
    print("\nSample rows:")
    print(df.head())
    print("\nLabel distribution:")
    print(df[label_column].value_counts().sort_index())
    print("\nSummary statistics:")
    print(df.describe())


def plot_eda(df: pd.DataFrame, label_column: str) -> None:
    plt.figure(figsize=(8, 4))
    sns.countplot(x=label_column, data=df)
    plt.title("Gesture class distribution")
    plt.xlabel("Gesture label")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if label_column in numeric_cols:
        numeric_cols.remove(label_column)

    if len(numeric_cols) > 0:
        plt.figure(figsize=(12, 10))
        sns.heatmap(df[numeric_cols].corr(), annot=False, cmap="coolwarm", center=0)
        plt.title("Correlation matrix of sensor channels")
        plt.tight_layout()
        plt.show()

        df[numeric_cols].hist(bins=25, figsize=(14, 10), layout=(int(np.ceil(len(numeric_cols) / 4)), 4))
        plt.suptitle("Feature distributions")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.show()


def map_label_values(df: pd.DataFrame, label_column: str, label_map: dict = None):
    """
    Encode labels using LabelEncoder.
    """
    raw = df[label_column]
    
    # Normalize to lowercase strings if object type
    if raw.dtype == object:
        raw = raw.astype(str).str.strip().str.lower()
    
    # If label_map provided, validate against it
    if label_map:
        normalized_map = {str(k).strip().lower(): v for k, v in label_map.items()}
        if not raw.isin(normalized_map.keys()).all():
            unique_labels = sorted(raw.unique())
            raise ValueError(
                "Unexpected label values found: {}. "
                "Expected labels: {}".format(unique_labels, list(label_map.keys()))
            )
    
    # Use LabelEncoder for proper encoding
    le = LabelEncoder()
    df[label_column] = le.fit_transform(raw)
    print(f"Encoded labels: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    
    return df, le


def preprocess_data(df: pd.DataFrame, label_column: str):
    X = df.drop(columns=[label_column])
    y = df[label_column]

    if X.isnull().any().any():
        print("Missing values detected. Filling missing values with column means.")
        X = X.fillna(X.mean())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, y, scaler, X.columns.tolist()


def select_features(X_train, y_train, X_test, feature_names, k: int = 10):
    k = min(k, X_train.shape[1])
    selector = SelectKBest(score_func=f_classif, k=k)
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_test_selected = selector.transform(X_test)
    selected_names = [feature_names[idx] for idx in selector.get_support(indices=True)]
    print(f"Selected top {k} features:", selected_names)
    return X_train_selected, X_test_selected, selected_names


def cross_validate_model(model, X, y, cv: int = 5):
    scoring = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    cv_results = cross_validate(
        model,
        X,
        y,
        cv=StratifiedKFold(n_splits=cv, shuffle=True, random_state=42),
        scoring=scoring,
        return_train_score=False,
        n_jobs=-1,
    )
    return {
        "cv_accuracy_mean": np.mean(cv_results["test_accuracy"]),
        "cv_accuracy_std": np.std(cv_results["test_accuracy"]),
        "cv_precision_mean": np.mean(cv_results["test_precision_macro"]),
        "cv_recall_mean": np.mean(cv_results["test_recall_macro"]),
        "cv_f1_mean": np.mean(cv_results["test_f1_macro"]),
    }


def build_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, solver="lbfgs", multi_class="ovr"),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM": SVC(probability=True, kernel="rbf", random_state=42),
    }


def evaluate_model(name: str, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = None
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)
    elif hasattr(model, "decision_function"):
        decision = model.decision_function(X_test)
        y_prob = softmax(decision)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
    }

    if y_prob is not None and len(np.unique(y_test)) > 1:
        try:
            metrics["roc_auc_macro"] = roc_auc_score(
                y_test,
                y_prob,
                multi_class="ovr",
                average="macro",
            )
        except Exception:
            metrics["roc_auc_macro"] = np.nan
    else:
        metrics["roc_auc_macro"] = np.nan

    print(f"\n=== {name} ===")
    print("Accuracy:", metrics["accuracy"])
    print("Precision (macro):", metrics["precision_macro"])
    print("Recall (macro):", metrics["recall_macro"])
    print("F1-score (macro):", metrics["f1_macro"])
    print("ROC-AUC (macro):", metrics["roc_auc_macro"])
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    cm = confusion_matrix(y_test, y_pred)
    return metrics, cm


def plot_combined_confusion_matrices(confusion_matrices: dict, class_labels):
    n = len(confusion_matrices)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4))
    axes = np.array(axes).reshape(-1)

    for ax, (name, cm) in zip(axes, confusion_matrices.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=class_labels,
            yticklabels=class_labels,
        )
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    for ax in axes[len(confusion_matrices):]:
        ax.axis("off")

    plt.tight_layout()
    plt.show()


def softmax(scores: np.ndarray) -> np.ndarray:
    exp_scores = np.exp(scores - np.max(scores, axis=1, keepdims=True))
    return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)


def parse_arguments():
    parser = argparse.ArgumentParser(description="Hand gesture recognition using MYO sEMG data")
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to the MYO sEMG dataset CSV file.",
    )
    parser.add_argument(
        "--label",
        type=str,
        default="gesture",
        help="Name of the label column in the dataset.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Generate a synthetic demo dataset when no real dataset is available.",
    )
    return parser.parse_args()


def main():
    args = parse_arguments()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    LABEL_COLUMN = args.label

    if args.data:
        DATA_PATH = args.data
        df = load_dataset(DATA_PATH, label_column=LABEL_COLUMN)
    else:
        try:
            DATA_PATH = find_dataset_file(script_dir)
            df = load_dataset(DATA_PATH, label_column=LABEL_COLUMN)
            print(f"Loaded dataset from {DATA_PATH}")
        except FileNotFoundError:
            print("No dataset file found in the experiment folder. Generating synthetic demo dataset.")
            df = generate_synthetic_dataset(label_column=LABEL_COLUMN)

    label_map = {
        "rock": 0,
        "scissors": 1,
        "paper": 2,
        "ok": 3,
    }
    df, label_encoder = map_label_values(df, label_column=LABEL_COLUMN, label_map=label_map)
    summarize_dataset(df, label_column=LABEL_COLUMN)
    plot_eda(df, label_column=LABEL_COLUMN)

    models = build_models()
    results = {}

    X_scaled, y, scaler, feature_names = preprocess_data(df, label_column=LABEL_COLUMN)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.25, random_state=42, stratify=y
    )

    X_train, X_test, selected_features = select_features(X_train, y_train, X_test, feature_names, k=10)

    confusion_matrices = {}
    for name, model in models.items():
        cv_result = cross_validate_model(model, X_train, y_train, cv=5)
        model.fit(X_train, y_train)
        test_metrics, cm = evaluate_model(name, model, X_test, y_test)
        confusion_matrices[name] = cm
        results[name] = {
            **cv_result,
            **test_metrics,
        }

    results_df = pd.DataFrame(results).T
    results_df = results_df.sort_values(by=["f1_macro", "accuracy"], ascending=False)

    print("\n=== Summary results ===")
    print(results_df)

    best_model_name = results_df.index[0]
    best_model_metrics = results_df.iloc[0].to_dict()
    print("\n=== Best performing classifier ===")
    print(f"Model: {best_model_name}")
    print(f"Test accuracy: {best_model_metrics['accuracy']:.4f}")
    print(f"Test F1 macro: {best_model_metrics['f1_macro']:.4f}")
    print(f"CV accuracy (mean): {best_model_metrics['cv_accuracy_mean']:.4f} ± {best_model_metrics['cv_accuracy_std']:.4f}")
    print(f"Selected features: {selected_features}")

    print("\n=== Combined confusion matrices ===")
    plot_combined_confusion_matrices(confusion_matrices, class_labels=[0, 1, 2, 3])

    results_df.to_csv("gesture_recognition_results.csv", index=True)
    print("Saved summary results to gesture_recognition_results.csv")


if __name__ == "__main__":
    main()
