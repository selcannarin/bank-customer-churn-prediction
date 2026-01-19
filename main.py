"""
Customer Churn Prediction - Data Preparation Pipeline
======================================================
Production-quality starting script for churn prediction project.
"""

import os
import warnings
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from collections import Counter

# Modeling imports
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    precision_recall_curve,
    roc_curve,
    confusion_matrix,
    brier_score_loss
)
from sklearn.calibration import calibration_curve
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE, RandomOverSampler, BorderlineSMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek, SMOTEENN
from scipy import stats
import matplotlib.pyplot as plt

# Hyperparameter tuning
import optuna
from optuna.samplers import TPESampler

# Feature importance
from sklearn.inspection import permutation_importance
import shap

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# =============================================================================
# Configuration
# =============================================================================
DATA_PATH = os.path.join("data", "churn.csv")
TARGET_COL = "Exited"


# =============================================================================
# 1) Load Data
# =============================================================================
def load_data(path: str) -> pd.DataFrame:
    """Load CSV data from the given path."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"[ERROR] File not found: {path}")
    
    df = pd.read_csv(path)
    
    print(f"[INFO] Data loaded from: {path}")
    print(f"[INFO] Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")
    
    return df


# =============================================================================
# 2) Basic EDA Checks
# =============================================================================
def basic_checks(df: pd.DataFrame) -> None:
    """Perform basic exploratory checks on the DataFrame."""
    print("\n" + "=" * 60)
    print("[INFO] First 5 rows:")
    print("=" * 60)
    print(df.head())
    
    print("\n" + "=" * 60)
    print("[INFO] Column dtypes:")
    print("=" * 60)
    print(df.dtypes)
    
    print("\n" + "=" * 60)
    print("[INFO] Missing values per column:")
    print("=" * 60)
    missing = df.isnull().sum()
    print(missing)
    
    if TARGET_COL in df.columns:
        print("\n" + "=" * 60)
        print(f"[INFO] Target column '{TARGET_COL}' class distribution:")
        print("=" * 60)
        print(df[TARGET_COL].value_counts(normalize=True))
    else:
        print(f"[WARNING] Target column '{TARGET_COL}' not found in DataFrame.")


# =============================================================================
# 3) Simple Preprocessing
# =============================================================================
def simple_preprocess(df: pd.DataFrame):
    """
    Preprocess the DataFrame:
    - Drop ID-like columns
    - Handle missing values
    - Separate features and target
    - One-hot encode categorical columns
    """
    df = df.copy()
    
    # Drop obvious ID-like columns
    id_cols = ["RowNumber", "CustomerId", "Surname", "Customer_ID", "ID"]
    cols_to_drop = [col for col in id_cols if col in df.columns]
    
    if cols_to_drop:
        df.drop(columns=cols_to_drop, inplace=True)
        print(f"[INFO] Dropped ID columns: {cols_to_drop}")
    
    # Handle missing values
    missing_count = df.isnull().sum().sum()
    if missing_count > 0:
        print(f"[INFO] Found {missing_count} missing values. Imputing...")
        # Numeric: fill with median, Categorical: fill with mode
        for col in df.columns:
            if df[col].isnull().any():
                if df[col].dtype in ['object', 'category']:
                    df[col] = df[col].fillna(df[col].mode()[0])
                else:
                    df[col] = df[col].fillna(df[col].median())
        print(f"[INFO] Missing values imputed successfully.")
    
    # Separate target
    y = df[TARGET_COL].values
    X = df.drop(columns=[TARGET_COL])
    
    # Detect column types
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object", "category"]).columns.tolist()
    
    print(f"[INFO] Numerical columns ({len(num_cols)}): {num_cols}")
    print(f"[INFO] Categorical columns ({len(cat_cols)}): {cat_cols}")
    
    # One-hot encode categorical columns
    if cat_cols:
        X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
        print(f"[INFO] Applied one-hot encoding to: {cat_cols}")
    
    print(f"[INFO] Final feature matrix shape: {X.shape}")
    
    return X, y


# =============================================================================
# 4) Train-Test Split
# =============================================================================
def split_and_check(X, y, test_size=0.2, random_state=42):
    """
    Split data into train and test sets with stratification.
    Print shapes and class distributions.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    
    print(f"\n[INFO] Train set shape: X={X_train.shape}, y={y_train.shape}")
    print(f"[INFO] Test set shape:  X={X_test.shape}, y={y_test.shape}")
    
    print(f"[INFO] Train class distribution: {dict(Counter(y_train))}")
    print(f"[INFO] Test class distribution:  {dict(Counter(y_test))}")
    
    return X_train, X_test, y_train, y_test


# =============================================================================
# 5) Model Evaluation Helper
# =============================================================================
def evaluate_model(y_true, y_pred, y_prob):
    """
    Calculate classification metrics.
    Returns a dictionary with Accuracy, Precision, Recall, F1, ROC_AUC.
    """
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "ROC_AUC": roc_auc_score(y_true, y_prob)
    }


# =============================================================================
# 6) Imbalance Handling Experiments
# =============================================================================
def run_imbalance_experiments(X_train, y_train, X_test, y_test):
    """
    Train LightGBM with different imbalance handling methods.
    Returns a DataFrame with metrics for each method.
    """
    methods = {
        "NoResampling": None,
        "ClassWeight": "class_weight",
        "RUS": RandomUnderSampler(random_state=42),
        "ROS": RandomOverSampler(random_state=42),
        "SMOTE": SMOTE(random_state=42),
        "SMOTE+Tomek": SMOTETomek(random_state=42),
        "SMOTEENN": SMOTEENN(random_state=42),
        "Borderline-SMOTE": BorderlineSMOTE(random_state=42)
    }
    
    results = []
    
    for name, method in methods.items():
        print(f"\n{'='*50}")
        print(f"[INFO] Method: {name}")
        print("="*50)
        
        if name == "NoResampling":
            # No resampling, default LightGBM
            X_res, y_res = X_train, y_train
            model = LGBMClassifier(random_state=42, verbosity=-1)
            print(f"[INFO] Training on original data: {dict(Counter(y_res))}")
            
        elif name == "ClassWeight":
            # No resampling, use class_weight="balanced"
            X_res, y_res = X_train, y_train
            model = LGBMClassifier(class_weight="balanced", random_state=42, verbosity=-1)
            print(f"[INFO] Training with class_weight='balanced': {dict(Counter(y_res))}")
            
        else:
            # Apply resampling
            print(f"[INFO] Before resampling: {dict(Counter(y_train))}")
            X_res, y_res = method.fit_resample(X_train, y_train)
            print(f"[INFO] After resampling:  {dict(Counter(y_res))}")
            model = LGBMClassifier(random_state=42, verbosity=-1)
        
        # Train model
        model.fit(X_res, y_res)
        
        # Predict on test set
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        # Evaluate
        metrics = evaluate_model(y_test, y_pred, y_prob)
        metrics["Method"] = name
        results.append(metrics)
        
        print(f"[INFO] Results -> Acc: {metrics['Accuracy']:.4f} | "
              f"Prec: {metrics['Precision']:.4f} | Rec: {metrics['Recall']:.4f} | "
              f"F1: {metrics['F1']:.4f} | AUC: {metrics['ROC_AUC']:.4f}")
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    
    # Reorder columns
    cols = ["Method", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
    results_df = results_df[cols]
    
    # Sort by ROC_AUC descending
    results_df = results_df.sort_values("ROC_AUC", ascending=False).reset_index(drop=True)
    
    return results_df


# =============================================================================
# 7) Plotting Function
# =============================================================================
def plot_metric_bar(results_df, metric="ROC_AUC"):
    """
    Create a bar chart comparing methods by the specified metric.
    """
    plt.figure(figsize=(10, 6))
    
    # Sort by metric for better visualization
    df_sorted = results_df.sort_values(metric, ascending=True)
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(df_sorted)))
    
    bars = plt.barh(df_sorted["Method"], df_sorted[metric], color=colors)
    
    # Add value labels on bars
    for bar, val in zip(bars, df_sorted[metric]):
        plt.text(val + 0.005, bar.get_y() + bar.get_height()/2, 
                 f'{val:.4f}', va='center', fontsize=10)
    
    plt.xlabel(metric, fontsize=12)
    plt.ylabel("Method", fontsize=12)
    plt.title(f"{metric} by Imbalance Handling Method", fontsize=14, fontweight='bold')
    plt.xlim(0, max(df_sorted[metric]) * 1.15)
    plt.tight_layout()
    plt.show()


# =============================================================================
# 8) Optuna Hyperparameter Tuning
# =============================================================================
def create_objective(X_train, y_train, resampler=None, use_class_weight=False):
    """
    Factory function that creates an Optuna objective for LightGBM tuning.
    """
    def objective(trial):
        # LightGBM hyperparameter search space
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 20, 150),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'random_state': 42,
            'verbosity': -1
        }
        
        if use_class_weight:
            params['class_weight'] = 'balanced'
        
        # Apply resampling if provided
        if resampler is not None:
            X_res, y_res = resampler.fit_resample(X_train, y_train)
        else:
            X_res, y_res = X_train, y_train
        
        # Cross-validation
        model = LGBMClassifier(**params)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(model, X_res, y_res, cv=cv, scoring='roc_auc', n_jobs=-1)
        
        return scores.mean()
    
    return objective


def run_optuna_tuning(X_train, y_train, X_test, y_test, 
                      method_name="SMOTE", n_trials=50):
    """
    Run Optuna hyperparameter tuning with the specified resampling method.
    Returns best parameters, best model, and test metrics.
    """
    print(f"\n{'='*60}")
    print(f"[INFO] Starting Optuna Hyperparameter Tuning")
    print(f"[INFO] Resampling method: {method_name}")
    print(f"[INFO] Number of trials: {n_trials}")
    print("="*60)
    
    # Setup resampler based on method name
    resampler = None
    use_class_weight = False
    
    if method_name == "NoResampling":
        resampler = None
    elif method_name == "ClassWeight":
        use_class_weight = True
    elif method_name == "SMOTE":
        resampler = SMOTE(random_state=42)
    elif method_name == "Borderline-SMOTE":
        resampler = BorderlineSMOTE(random_state=42)
    elif method_name == "ROS":
        resampler = RandomOverSampler(random_state=42)
    elif method_name == "RUS":
        resampler = RandomUnderSampler(random_state=42)
    elif method_name == "SMOTE+Tomek":
        resampler = SMOTETomek(random_state=42)
    elif method_name == "SMOTEENN":
        resampler = SMOTEENN(random_state=42)
    
    # Create study and optimize
    study = optuna.create_study(
        direction='maximize',
        sampler=TPESampler(seed=42)
    )
    
    objective = create_objective(X_train, y_train, resampler, use_class_weight)
    
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    
    # Best parameters
    best_params = study.best_params
    best_cv_score = study.best_value
    
    print(f"\n[INFO] Best CV ROC-AUC: {best_cv_score:.4f}")
    print(f"[INFO] Best parameters:")
    for key, value in best_params.items():
        print(f"       {key}: {value}")
    
    # Train final model with best params
    print(f"\n[INFO] Training final model with best parameters...")
    
    final_params = {**best_params, 'random_state': 42, 'verbosity': -1}
    if use_class_weight:
        final_params['class_weight'] = 'balanced'
    
    # Apply resampling for final training
    if resampler is not None:
        X_res, y_res = resampler.fit_resample(X_train, y_train)
        print(f"[INFO] Resampled training data: {dict(Counter(y_res))}")
    else:
        X_res, y_res = X_train, y_train
    
    best_model = LGBMClassifier(**final_params)
    best_model.fit(X_res, y_res)
    
    # Evaluate on test set
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]
    
    test_metrics = evaluate_model(y_test, y_pred, y_prob)
    
    print(f"\n[INFO] Test Set Results (Tuned Model):")
    print(f"       Accuracy:  {test_metrics['Accuracy']:.4f}")
    print(f"       Precision: {test_metrics['Precision']:.4f}")
    print(f"       Recall:    {test_metrics['Recall']:.4f}")
    print(f"       F1:        {test_metrics['F1']:.4f}")
    print(f"       ROC_AUC:   {test_metrics['ROC_AUC']:.4f}")
    
    return best_params, best_model, test_metrics, study


def plot_optimization_history(study, title="Optimization History"):
    """
    Plot Optuna optimization history.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Optimization history
    trials = [t.number for t in study.trials]
    values = [t.value for t in study.trials]
    best_values = [max(values[:i+1]) for i in range(len(values))]
    
    axes[0].plot(trials, values, 'o-', alpha=0.5, label='Trial Value')
    axes[0].plot(trials, best_values, 'r-', linewidth=2, label='Best Value')
    axes[0].set_xlabel('Trial')
    axes[0].set_ylabel('ROC-AUC')
    axes[0].set_title('Optimization History')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Parameter importance (top 6)
    try:
        importance = optuna.importance.get_param_importances(study)
        params = list(importance.keys())[:6]
        values = [importance[p] for p in params]
        
        axes[1].barh(params, values, color='steelblue')
        axes[1].set_xlabel('Importance')
        axes[1].set_title('Hyperparameter Importance (Top 6)')
        axes[1].invert_yaxis()
    except Exception:
        axes[1].text(0.5, 0.5, 'Importance not available\n(need more trials)', 
                     ha='center', va='center', transform=axes[1].transAxes)
        axes[1].set_title('Hyperparameter Importance')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


# =============================================================================
# 9) Cross-Validation with Robust Evaluation
# =============================================================================
def run_cross_validation(X, y, model_params, resampler=None, n_splits=5):
    """
    Perform Stratified K-Fold cross-validation with detailed metrics per fold.
    Returns DataFrame with per-fold metrics and summary statistics.
    """
    print(f"\n{'='*60}")
    print(f"[INFO] Running {n_splits}-Fold Stratified Cross-Validation")
    print("="*60)
    
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    # Store metrics for each fold
    fold_metrics = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        # Split data
        if isinstance(X, pd.DataFrame):
            X_train_fold = X.iloc[train_idx]
            X_val_fold = X.iloc[val_idx]
        else:
            X_train_fold = X[train_idx]
            X_val_fold = X[val_idx]
        
        y_train_fold = y[train_idx]
        y_val_fold = y[val_idx]
        
        # Apply resampling if provided
        if resampler is not None:
            X_res, y_res = resampler.fit_resample(X_train_fold, y_train_fold)
        else:
            X_res, y_res = X_train_fold, y_train_fold
        
        # Train model
        model = LGBMClassifier(**model_params, random_state=42, verbosity=-1)
        model.fit(X_res, y_res)
        
        # Predict
        y_pred = model.predict(X_val_fold)
        y_prob = model.predict_proba(X_val_fold)[:, 1]
        
        # Calculate metrics
        metrics = {
            'Fold': fold,
            'Accuracy': accuracy_score(y_val_fold, y_pred),
            'Precision': precision_score(y_val_fold, y_pred),
            'Recall': recall_score(y_val_fold, y_pred),
            'F1': f1_score(y_val_fold, y_pred),
            'ROC_AUC': roc_auc_score(y_val_fold, y_prob)
        }
        fold_metrics.append(metrics)
        
        print(f"[INFO] Fold {fold}: AUC={metrics['ROC_AUC']:.4f} | "
              f"F1={metrics['F1']:.4f} | Recall={metrics['Recall']:.4f}")
    
    # Create results DataFrame
    results_df = pd.DataFrame(fold_metrics)
    
    # Calculate summary statistics
    summary = {
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC_AUC'],
        'Mean': [],
        'Std': [],
        'Min': [],
        'Max': [],
        'CI_Lower': [],  # 95% confidence interval
        'CI_Upper': []
    }
    
    for metric in ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC_AUC']:
        values = results_df[metric].values
        mean = np.mean(values)
        std = np.std(values, ddof=1)
        
        # 95% CI = mean +/- 1.96 * (std / sqrt(n))
        ci_margin = 1.96 * (std / np.sqrt(len(values)))
        
        summary['Mean'].append(mean)
        summary['Std'].append(std)
        summary['Min'].append(np.min(values))
        summary['Max'].append(np.max(values))
        summary['CI_Lower'].append(mean - ci_margin)
        summary['CI_Upper'].append(mean + ci_margin)
    
    summary_df = pd.DataFrame(summary)
    
    print(f"\n[INFO] Cross-Validation Summary:")
    print("-" * 60)
    print(summary_df.to_string(index=False))
    
    return results_df, summary_df


def plot_cv_results(fold_results_df, summary_df, title="Cross-Validation Results"):
    """
    Visualize cross-validation results with box plots and confidence intervals.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC_AUC']
    
    # Plot 1: Box plot of metrics across folds
    data_for_box = [fold_results_df[m].values for m in metrics]
    bp = axes[0].boxplot(data_for_box, labels=metrics, patch_artist=True)
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(metrics)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    axes[0].set_ylabel('Score')
    axes[0].set_title('Metric Distribution Across Folds')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim(0, 1.05)
    
    # Add mean markers
    means = [fold_results_df[m].mean() for m in metrics]
    axes[0].scatter(range(1, len(metrics)+1), means, color='red', 
                    marker='D', s=50, zorder=3, label='Mean')
    axes[0].legend()
    
    # Plot 2: Bar chart with error bars (95% CI)
    x = np.arange(len(metrics))
    means = summary_df['Mean'].values
    ci_lower = means - summary_df['CI_Lower'].values
    ci_upper = summary_df['CI_Upper'].values - means
    errors = np.array([ci_lower, ci_upper])
    
    bars = axes[1].bar(x, means, yerr=errors, capsize=5, 
                       color=colors, alpha=0.8, edgecolor='black')
    
    # Add value labels
    for bar, mean, std in zip(bars, means, summary_df['Std'].values):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                     f'{mean:.3f}\n(+/-{std:.3f})', ha='center', va='bottom', fontsize=9)
    
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(metrics)
    axes[1].set_ylabel('Score')
    axes[1].set_title('Mean Scores with 95% Confidence Intervals')
    axes[1].set_ylim(0, 1.15)
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


def plot_fold_comparison(fold_results_df, title="Per-Fold Performance"):
    """
    Plot performance comparison across all folds.
    """
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC_AUC']
    folds = fold_results_df['Fold'].values
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(folds))
    width = 0.15
    
    colors = plt.cm.tab10(np.linspace(0, 0.5, len(metrics)))
    
    for i, metric in enumerate(metrics):
        offset = (i - len(metrics)/2 + 0.5) * width
        bars = ax.bar(x + offset, fold_results_df[metric], width, 
                      label=metric, color=colors[i], alpha=0.8)
    
    ax.set_xlabel('Fold')
    ax.set_ylabel('Score')
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels([f'Fold {f}' for f in folds])
    ax.legend(loc='lower right')
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.show()


# =============================================================================
# 10) Feature Importance Analysis
# =============================================================================
def get_feature_importance(model, X, feature_names=None):
    """
    Extract LightGBM built-in feature importances (gain and split).
    Returns DataFrame with importance scores.
    """
    if feature_names is None:
        feature_names = [f'Feature_{i}' for i in range(X.shape[1])]
    
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance_Gain': model.booster_.feature_importance(importance_type='gain'),
        'Importance_Split': model.booster_.feature_importance(importance_type='split')
    })
    
    # Normalize to percentages
    importance_df['Gain_Pct'] = (importance_df['Importance_Gain'] / 
                                  importance_df['Importance_Gain'].sum() * 100)
    importance_df['Split_Pct'] = (importance_df['Importance_Split'] / 
                                   importance_df['Importance_Split'].sum() * 100)
    
    # Sort by gain importance
    importance_df = importance_df.sort_values('Importance_Gain', ascending=False)
    
    return importance_df


def calculate_permutation_importance(model, X, y, n_repeats=10):
    """
    Calculate permutation importance (model-agnostic, more reliable).
    """
    print("[INFO] Calculating permutation importance (this may take a moment)...")
    
    result = permutation_importance(
        model, X, y, 
        n_repeats=n_repeats, 
        random_state=42, 
        scoring='roc_auc',
        n_jobs=-1
    )
    
    if isinstance(X, pd.DataFrame):
        feature_names = X.columns.tolist()
    else:
        feature_names = [f'Feature_{i}' for i in range(X.shape[1])]
    
    perm_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance_Mean': result.importances_mean,
        'Importance_Std': result.importances_std
    }).sort_values('Importance_Mean', ascending=False)
    
    return perm_importance_df


def calculate_shap_values(model, X, sample_size=500):
    """
    Calculate SHAP values for feature importance explanation.
    Uses TreeExplainer for LightGBM (fast and exact).
    """
    print(f"[INFO] Calculating SHAP values (sample_size={sample_size})...")
    
    # Sample data for faster computation
    if len(X) > sample_size:
        if isinstance(X, pd.DataFrame):
            X_sample = X.sample(n=sample_size, random_state=42)
        else:
            np.random.seed(42)
            idx = np.random.choice(len(X), sample_size, replace=False)
            X_sample = X[idx]
    else:
        X_sample = X
    
    # Create SHAP explainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    
    # For binary classification, take values for positive class
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    
    return explainer, shap_values, X_sample


def plot_feature_importance_comparison(lgb_importance_df, perm_importance_df, top_n=10):
    """
    Compare LightGBM native importance vs Permutation importance.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Colors
    colors_gain = plt.cm.Blues(np.linspace(0.4, 0.8, top_n))[::-1]
    colors_split = plt.cm.Greens(np.linspace(0.4, 0.8, top_n))[::-1]
    colors_perm = plt.cm.Oranges(np.linspace(0.4, 0.8, top_n))[::-1]
    
    # Plot 1: Gain-based importance
    top_gain = lgb_importance_df.head(top_n)
    axes[0].barh(range(len(top_gain)), top_gain['Gain_Pct'].values[::-1], color=colors_gain)
    axes[0].set_yticks(range(len(top_gain)))
    axes[0].set_yticklabels(top_gain['Feature'].values[::-1])
    axes[0].set_xlabel('Importance (%)')
    axes[0].set_title('LightGBM Gain Importance', fontweight='bold')
    axes[0].grid(True, alpha=0.3, axis='x')
    
    # Add value labels
    for i, v in enumerate(top_gain['Gain_Pct'].values[::-1]):
        axes[0].text(v + 0.5, i, f'{v:.1f}%', va='center', fontsize=9)
    
    # Plot 2: Split-based importance
    top_split = lgb_importance_df.sort_values('Importance_Split', ascending=False).head(top_n)
    axes[1].barh(range(len(top_split)), top_split['Split_Pct'].values[::-1], color=colors_split)
    axes[1].set_yticks(range(len(top_split)))
    axes[1].set_yticklabels(top_split['Feature'].values[::-1])
    axes[1].set_xlabel('Importance (%)')
    axes[1].set_title('LightGBM Split Importance', fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='x')
    
    for i, v in enumerate(top_split['Split_Pct'].values[::-1]):
        axes[1].text(v + 0.5, i, f'{v:.1f}%', va='center', fontsize=9)
    
    # Plot 3: Permutation importance
    top_perm = perm_importance_df.head(top_n)
    axes[2].barh(range(len(top_perm)), top_perm['Importance_Mean'].values[::-1], 
                 xerr=top_perm['Importance_Std'].values[::-1], color=colors_perm, capsize=3)
    axes[2].set_yticks(range(len(top_perm)))
    axes[2].set_yticklabels(top_perm['Feature'].values[::-1])
    axes[2].set_xlabel('Mean Decrease in ROC-AUC')
    axes[2].set_title('Permutation Importance', fontweight='bold')
    axes[2].grid(True, alpha=0.3, axis='x')
    
    for i, (v, s) in enumerate(zip(top_perm['Importance_Mean'].values[::-1], 
                                    top_perm['Importance_Std'].values[::-1])):
        axes[2].text(v + s + 0.002, i, f'{v:.4f}', va='center', fontsize=9)
    
    plt.suptitle('Feature Importance Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


def plot_shap_summary(shap_values, X_sample, max_display=10):
    """
    Create SHAP summary plots (beeswarm and bar).
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: SHAP bar plot (mean absolute SHAP values)
    plt.sca(axes[0])
    shap.summary_plot(shap_values, X_sample, plot_type="bar", 
                      max_display=max_display, show=False)
    axes[0].set_title('Mean |SHAP Value| (Feature Impact)', fontweight='bold')
    
    # Plot 2: SHAP beeswarm plot (detailed view)
    plt.sca(axes[1])
    shap.summary_plot(shap_values, X_sample, plot_type="dot", 
                      max_display=max_display, show=False)
    axes[1].set_title('SHAP Values (Impact on Prediction)', fontweight='bold')
    
    plt.tight_layout()
    plt.show()


def plot_shap_dependence(shap_values, X_sample, top_features, n_features=4):
    """
    Create SHAP dependence plots for top features.
    Shows how a feature's value affects the prediction.
    """
    n_features = min(n_features, len(top_features))
    n_cols = 2
    n_rows = (n_features + 1) // 2
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 5*n_rows))
    axes = axes.flatten() if n_features > 1 else [axes]
    
    for i, feature in enumerate(top_features[:n_features]):
        plt.sca(axes[i])
        shap.dependence_plot(feature, shap_values, X_sample, 
                             interaction_index='auto', ax=axes[i], show=False)
        axes[i].set_title(f'SHAP Dependence: {feature}', fontweight='bold')
    
    # Hide unused subplots
    for j in range(n_features, len(axes)):
        axes[j].set_visible(False)
    
    plt.tight_layout()
    plt.show()


def create_feature_importance_report(model, X_train, X_test, y_test, feature_names):
    """
    Generate comprehensive feature importance analysis.
    Returns all importance DataFrames and SHAP objects.
    """
    print("\n" + "=" * 60)
    print("[INFO] FEATURE IMPORTANCE ANALYSIS")
    print("=" * 60)
    
    # 1) LightGBM native importance
    print("\n[INFO] 1. LightGBM Native Feature Importance:")
    print("-" * 50)
    lgb_importance = get_feature_importance(model, X_train, feature_names)
    print(lgb_importance[['Feature', 'Gain_Pct', 'Split_Pct']].head(10).to_string(index=False))
    
    # 2) Permutation importance
    print("\n[INFO] 2. Permutation Importance (ROC-AUC based):")
    print("-" * 50)
    perm_importance = calculate_permutation_importance(model, X_test, y_test, n_repeats=10)
    print(perm_importance.head(10).to_string(index=False))
    
    # 3) SHAP values
    print("\n[INFO] 3. SHAP Values Analysis:")
    print("-" * 50)
    explainer, shap_values, X_sample = calculate_shap_values(model, X_test, sample_size=500)
    
    # Calculate mean absolute SHAP values
    if isinstance(X_sample, pd.DataFrame):
        shap_importance = pd.DataFrame({
            'Feature': X_sample.columns,
            'Mean_Abs_SHAP': np.abs(shap_values).mean(axis=0)
        }).sort_values('Mean_Abs_SHAP', ascending=False)
    else:
        shap_importance = pd.DataFrame({
            'Feature': feature_names,
            'Mean_Abs_SHAP': np.abs(shap_values).mean(axis=0)
        }).sort_values('Mean_Abs_SHAP', ascending=False)
    
    print(shap_importance.head(10).to_string(index=False))
    
    # 4) Feature importance consistency check
    print("\n[INFO] 4. Feature Importance Consistency Check:")
    print("-" * 50)
    
    top_gain = set(lgb_importance.head(5)['Feature'].values)
    top_perm = set(perm_importance.head(5)['Feature'].values)
    top_shap = set(shap_importance.head(5)['Feature'].values)
    
    consistent_features = top_gain & top_perm & top_shap
    print(f"Top 5 features consistent across all methods: {consistent_features}")
    print(f"Consistency score: {len(consistent_features)}/5 = {len(consistent_features)*20}%")
    
    return {
        'lgb_importance': lgb_importance,
        'perm_importance': perm_importance,
        'shap_importance': shap_importance,
        'shap_values': shap_values,
        'shap_explainer': explainer,
        'X_sample': X_sample
    }


# =============================================================================
# 11) Threshold Optimization
# =============================================================================
def calculate_threshold_metrics(y_true, y_prob, thresholds=None):
    """
    Calculate precision, recall, F1, and other metrics for different thresholds.
    """
    if thresholds is None:
        thresholds = np.arange(0.1, 0.91, 0.05)
    
    results = []
    
    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        # Business metrics
        churn_caught = tp  # True churners identified
        false_alarms = fp  # Non-churners flagged as churners
        missed_churns = fn  # Churners we missed
        
        results.append({
            'Threshold': thresh,
            'Precision': precision,
            'Recall': recall,
            'F1': f1,
            'Accuracy': accuracy,
            'Specificity': specificity,
            'TP': tp,
            'FP': fp,
            'FN': fn,
            'TN': tn,
            'Churns_Caught': churn_caught,
            'False_Alarms': false_alarms,
            'Missed_Churns': missed_churns
        })
    
    return pd.DataFrame(results)


def find_optimal_thresholds(y_true, y_prob):
    """
    Find optimal thresholds for different objectives.
    Returns dict with optimal thresholds.
    """
    # Precision-Recall curve
    precision_curve, recall_curve, pr_thresholds = precision_recall_curve(y_true, y_prob)
    
    # Calculate F1 for each threshold
    f1_scores = 2 * precision_curve[:-1] * recall_curve[:-1] / (precision_curve[:-1] + recall_curve[:-1] + 1e-8)
    
    # Find optimal thresholds
    optimal = {}
    
    # 1. Max F1
    best_f1_idx = np.argmax(f1_scores)
    optimal['max_f1'] = {
        'threshold': pr_thresholds[best_f1_idx],
        'precision': precision_curve[best_f1_idx],
        'recall': recall_curve[best_f1_idx],
        'f1': f1_scores[best_f1_idx]
    }
    
    # 2. Recall >= 0.7 with max precision
    recall_mask = recall_curve[:-1] >= 0.7
    if recall_mask.any():
        valid_precision = precision_curve[:-1][recall_mask]
        valid_thresholds = pr_thresholds[recall_mask]
        best_idx = np.argmax(valid_precision)
        optimal['recall_70'] = {
            'threshold': valid_thresholds[best_idx],
            'precision': valid_precision[best_idx],
            'recall': recall_curve[:-1][recall_mask][best_idx],
            'f1': f1_scores[recall_mask][best_idx]
        }
    
    # 3. Recall >= 0.8 with max precision
    recall_mask = recall_curve[:-1] >= 0.8
    if recall_mask.any():
        valid_precision = precision_curve[:-1][recall_mask]
        valid_thresholds = pr_thresholds[recall_mask]
        best_idx = np.argmax(valid_precision)
        optimal['recall_80'] = {
            'threshold': valid_thresholds[best_idx],
            'precision': valid_precision[best_idx],
            'recall': recall_curve[:-1][recall_mask][best_idx],
            'f1': f1_scores[recall_mask][best_idx]
        }
    
    # 4. Precision >= 0.7 with max recall
    prec_mask = precision_curve[:-1] >= 0.7
    if prec_mask.any():
        valid_recall = recall_curve[:-1][prec_mask]
        valid_thresholds = pr_thresholds[prec_mask]
        best_idx = np.argmax(valid_recall)
        optimal['precision_70'] = {
            'threshold': valid_thresholds[best_idx],
            'precision': precision_curve[:-1][prec_mask][best_idx],
            'recall': valid_recall[best_idx],
            'f1': f1_scores[prec_mask][best_idx]
        }
    
    # 5. Youden's J statistic (ROC-based)
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    best_j_idx = np.argmax(j_scores)
    
    # Get metrics for this threshold
    thresh_j = roc_thresholds[best_j_idx]
    y_pred_j = (y_prob >= thresh_j).astype(int)
    
    optimal['youden_j'] = {
        'threshold': thresh_j,
        'precision': precision_score(y_true, y_pred_j),
        'recall': recall_score(y_true, y_pred_j),
        'f1': f1_score(y_true, y_pred_j),
        'tpr': tpr[best_j_idx],
        'fpr': fpr[best_j_idx]
    }
    
    return optimal


def cost_sensitive_threshold(y_true, y_prob, cost_fn=5, cost_fp=1):
    """
    Find optimal threshold based on business costs.
    
    cost_fn: Cost of missing a churner (False Negative)
    cost_fp: Cost of false alarm (False Positive)
    
    Default: Missing a churner costs 5x more than a false alarm.
    """
    thresholds = np.arange(0.05, 0.96, 0.01)
    min_cost = float('inf')
    best_threshold = 0.5
    
    costs = []
    
    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        total_cost = (fn * cost_fn) + (fp * cost_fp)
        costs.append(total_cost)
        
        if total_cost < min_cost:
            min_cost = total_cost
            best_threshold = thresh
    
    return best_threshold, min_cost, thresholds, costs


def plot_threshold_analysis(y_true, y_prob, threshold_metrics_df, optimal_thresholds):
    """
    Comprehensive threshold analysis visualization.
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Plot 1: Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    axes[0, 0].plot(recall, precision, 'b-', linewidth=2)
    axes[0, 0].fill_between(recall, precision, alpha=0.2)
    
    # Mark optimal points
    if 'max_f1' in optimal_thresholds:
        opt = optimal_thresholds['max_f1']
        axes[0, 0].scatter(opt['recall'], opt['precision'], 
                          c='red', s=150, zorder=5, marker='*', label=f"Max F1 (t={opt['threshold']:.2f})")
    
    axes[0, 0].set_xlabel('Recall', fontsize=11)
    axes[0, 0].set_ylabel('Precision', fontsize=11)
    axes[0, 0].set_title('Precision-Recall Curve', fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_xlim([0, 1])
    axes[0, 0].set_ylim([0, 1])
    
    # Plot 2: ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    axes[0, 1].plot(fpr, tpr, 'b-', linewidth=2, label=f'AUC = {auc:.4f}')
    axes[0, 1].plot([0, 1], [0, 1], 'k--', alpha=0.5)
    axes[0, 1].fill_between(fpr, tpr, alpha=0.2)
    
    if 'youden_j' in optimal_thresholds:
        opt = optimal_thresholds['youden_j']
        axes[0, 1].scatter(opt['fpr'], opt['tpr'], 
                          c='red', s=150, zorder=5, marker='*', 
                          label=f"Youden's J (t={opt['threshold']:.2f})")
    
    axes[0, 1].set_xlabel('False Positive Rate', fontsize=11)
    axes[0, 1].set_ylabel('True Positive Rate', fontsize=11)
    axes[0, 1].set_title('ROC Curve', fontweight='bold')
    axes[0, 1].legend(loc='lower right')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Threshold vs Metrics
    df = threshold_metrics_df
    axes[0, 2].plot(df['Threshold'], df['Precision'], 'b-o', label='Precision', linewidth=2, markersize=4)
    axes[0, 2].plot(df['Threshold'], df['Recall'], 'g-s', label='Recall', linewidth=2, markersize=4)
    axes[0, 2].plot(df['Threshold'], df['F1'], 'r-^', label='F1', linewidth=2, markersize=4)
    
    # Mark default threshold
    axes[0, 2].axvline(x=0.5, color='gray', linestyle='--', alpha=0.7, label='Default (0.5)')
    
    # Mark optimal F1 threshold
    if 'max_f1' in optimal_thresholds:
        axes[0, 2].axvline(x=optimal_thresholds['max_f1']['threshold'], 
                          color='red', linestyle='--', alpha=0.7, label=f"Optimal F1")
    
    axes[0, 2].set_xlabel('Threshold', fontsize=11)
    axes[0, 2].set_ylabel('Score', fontsize=11)
    axes[0, 2].set_title('Metrics vs Threshold', fontweight='bold')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    axes[0, 2].set_xlim([0.1, 0.9])
    
    # Plot 4: Confusion Matrix Breakdown
    axes[1, 0].stackplot(df['Threshold'], 
                         df['TP'], df['FP'], df['FN'], df['TN'],
                         labels=['TP (Caught)', 'FP (False Alarm)', 'FN (Missed)', 'TN (Correct)'],
                         colors=['#2ecc71', '#e74c3c', '#f39c12', '#3498db'],
                         alpha=0.8)
    axes[1, 0].set_xlabel('Threshold', fontsize=11)
    axes[1, 0].set_ylabel('Count', fontsize=11)
    axes[1, 0].set_title('Confusion Matrix Breakdown', fontweight='bold')
    axes[1, 0].legend(loc='center right')
    axes[1, 0].set_xlim([0.1, 0.9])
    
    # Plot 5: Business Impact
    axes[1, 1].plot(df['Threshold'], df['Churns_Caught'], 'g-o', label='Churns Caught (TP)', linewidth=2)
    axes[1, 1].plot(df['Threshold'], df['False_Alarms'], 'r-s', label='False Alarms (FP)', linewidth=2)
    axes[1, 1].plot(df['Threshold'], df['Missed_Churns'], 'orange', marker='^', label='Missed Churns (FN)', linewidth=2)
    
    axes[1, 1].set_xlabel('Threshold', fontsize=11)
    axes[1, 1].set_ylabel('Count', fontsize=11)
    axes[1, 1].set_title('Business Impact by Threshold', fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_xlim([0.1, 0.9])
    
    # Plot 6: Cost Analysis
    best_thresh, min_cost, thresholds, costs = cost_sensitive_threshold(y_true, y_prob, cost_fn=5, cost_fp=1)
    
    axes[1, 2].plot(thresholds, costs, 'purple', linewidth=2)
    axes[1, 2].axvline(x=best_thresh, color='red', linestyle='--', 
                       label=f'Optimal (t={best_thresh:.2f})\nCost={min_cost:.0f}')
    axes[1, 2].scatter([best_thresh], [min_cost], c='red', s=100, zorder=5)
    
    axes[1, 2].set_xlabel('Threshold', fontsize=11)
    axes[1, 2].set_ylabel('Total Cost', fontsize=11)
    axes[1, 2].set_title('Cost-Sensitive Analysis\n(FN cost=5x, FP cost=1x)', fontweight='bold')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.suptitle('Threshold Optimization Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()
    
    return best_thresh, min_cost


def create_threshold_report(y_true, y_prob):
    """
    Generate comprehensive threshold optimization report.
    """
    print("\n" + "=" * 60)
    print("[INFO] THRESHOLD OPTIMIZATION ANALYSIS")
    print("=" * 60)
    
    # Calculate metrics for different thresholds
    threshold_metrics = calculate_threshold_metrics(y_true, y_prob)
    
    # Find optimal thresholds
    optimal = find_optimal_thresholds(y_true, y_prob)
    
    # Default threshold (0.5) performance
    default_thresh = 0.5
    y_pred_default = (y_prob >= default_thresh).astype(int)
    
    print(f"\n[INFO] Default Threshold (0.5) Performance:")
    print("-" * 50)
    print(f"Precision: {precision_score(y_true, y_pred_default):.4f}")
    print(f"Recall:    {recall_score(y_true, y_pred_default):.4f}")
    print(f"F1:        {f1_score(y_true, y_pred_default):.4f}")
    
    # Optimal thresholds
    print(f"\n[INFO] Optimal Thresholds for Different Objectives:")
    print("-" * 50)
    
    for name, values in optimal.items():
        print(f"\n{name.upper()}:")
        print(f"  Threshold: {values['threshold']:.4f}")
        print(f"  Precision: {values['precision']:.4f}")
        print(f"  Recall:    {values['recall']:.4f}")
        print(f"  F1:        {values['f1']:.4f}")
    
    # Cost-sensitive analysis
    print(f"\n[INFO] Cost-Sensitive Threshold (FN=5x, FP=1x):")
    print("-" * 50)
    best_cost_thresh, min_cost, _, _ = cost_sensitive_threshold(y_true, y_prob)
    y_pred_cost = (y_prob >= best_cost_thresh).astype(int)
    print(f"Optimal Threshold: {best_cost_thresh:.4f}")
    print(f"Minimum Cost: {min_cost:.0f}")
    print(f"Precision: {precision_score(y_true, y_pred_cost):.4f}")
    print(f"Recall:    {recall_score(y_true, y_pred_cost):.4f}")
    print(f"F1:        {f1_score(y_true, y_pred_cost):.4f}")
    
    # Recommendation
    print(f"\n[INFO] RECOMMENDATION:")
    print("-" * 50)
    
    if 'max_f1' in optimal:
        rec_thresh = optimal['max_f1']['threshold']
        print(f"For balanced performance: Use threshold = {rec_thresh:.2f}")
        print(f"  -> F1 improves from {f1_score(y_true, y_pred_default):.4f} to {optimal['max_f1']['f1']:.4f}")
    
    print(f"\nFor business-critical (minimize missed churns):")
    print(f"  -> Use threshold = {best_cost_thresh:.2f} (cost-optimized)")
    print(f"  -> Catches more churners at cost of more false alarms")
    
    return threshold_metrics, optimal, best_cost_thresh


# =============================================================================
# 12) Calibration Analysis
# =============================================================================
def analyze_calibration(y_true, y_prob, n_bins=10):
    """
    Analyze model probability calibration.
    Returns calibration metrics and bin statistics.
    """
    # Calculate calibration curve
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy='uniform')
    
    # Brier score (lower is better, 0 = perfect)
    brier = brier_score_loss(y_true, y_prob)
    
    # Calculate Expected Calibration Error (ECE)
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0
    bin_stats = []
    
    for i in range(n_bins):
        bin_mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i + 1])
        if i == n_bins - 1:  # Include right edge for last bin
            bin_mask = (y_prob >= bin_edges[i]) & (y_prob <= bin_edges[i + 1])
        
        bin_count = bin_mask.sum()
        
        if bin_count > 0:
            bin_accuracy = y_true[bin_mask].mean()
            bin_confidence = y_prob[bin_mask].mean()
            bin_error = abs(bin_accuracy - bin_confidence)
            ece += (bin_count / len(y_true)) * bin_error
            
            bin_stats.append({
                'Bin': f'{bin_edges[i]:.1f}-{bin_edges[i+1]:.1f}',
                'Count': bin_count,
                'Avg_Prob': bin_confidence,
                'Actual_Rate': bin_accuracy,
                'Gap': bin_accuracy - bin_confidence
            })
    
    bin_stats_df = pd.DataFrame(bin_stats)
    
    # Maximum Calibration Error (MCE)
    if len(prob_true) > 0:
        mce = np.max(np.abs(prob_true - prob_pred))
    else:
        mce = 0
    
    # Calibration quality assessment
    if brier < 0.1:
        quality = "Excellent"
    elif brier < 0.15:
        quality = "Good"
    elif brier < 0.2:
        quality = "Fair"
    else:
        quality = "Poor"
    
    return {
        'prob_true': prob_true,
        'prob_pred': prob_pred,
        'brier_score': brier,
        'ece': ece,
        'mce': mce,
        'quality': quality,
        'bin_stats': bin_stats_df
    }


def plot_calibration_curve(y_true, y_prob, calibration_results, model_name="LightGBM"):
    """
    Create comprehensive calibration visualization.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    prob_true = calibration_results['prob_true']
    prob_pred = calibration_results['prob_pred']
    brier = calibration_results['brier_score']
    ece = calibration_results['ece']
    
    # Plot 1: Calibration Curve (Reliability Diagram)
    ax1 = axes[0, 0]
    ax1.plot([0, 1], [0, 1], 'k--', label='Perfectly Calibrated', linewidth=2)
    ax1.plot(prob_pred, prob_true, 'o-', color='#e74c3c', linewidth=2, markersize=8,
             label=f'{model_name} (Brier={brier:.4f})')
    
    # Fill between to show over/under confidence
    ax1.fill_between(prob_pred, prob_pred, prob_true, alpha=0.3, color='red',
                     where=(prob_true < prob_pred), label='Overconfident')
    ax1.fill_between(prob_pred, prob_pred, prob_true, alpha=0.3, color='blue',
                     where=(prob_true > prob_pred), label='Underconfident')
    
    ax1.set_xlabel('Mean Predicted Probability', fontsize=11)
    ax1.set_ylabel('Fraction of Positives (Actual)', fontsize=11)
    ax1.set_title('Calibration Curve (Reliability Diagram)', fontweight='bold')
    ax1.legend(loc='lower right')
    ax1.set_xlim([0, 1])
    ax1.set_ylim([0, 1])
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Probability Distribution
    ax2 = axes[0, 1]
    
    # Separate by class
    prob_class_0 = y_prob[y_true == 0]
    prob_class_1 = y_prob[y_true == 1]
    
    ax2.hist(prob_class_0, bins=30, alpha=0.6, label='Non-Churners (y=0)', 
             color='#3498db', density=True, edgecolor='black')
    ax2.hist(prob_class_1, bins=30, alpha=0.6, label='Churners (y=1)', 
             color='#e74c3c', density=True, edgecolor='black')
    
    ax2.axvline(x=0.5, color='gray', linestyle='--', linewidth=2, label='Default Threshold')
    ax2.set_xlabel('Predicted Probability of Churn', fontsize=11)
    ax2.set_ylabel('Density', fontsize=11)
    ax2.set_title('Probability Distribution by Class', fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Calibration Gap by Bin
    ax3 = axes[1, 0]
    bin_stats = calibration_results['bin_stats']
    
    if len(bin_stats) > 0:
        x = range(len(bin_stats))
        gaps = bin_stats['Gap'].values
        colors = ['#2ecc71' if g >= 0 else '#e74c3c' for g in gaps]
        
        bars = ax3.bar(x, gaps, color=colors, alpha=0.8, edgecolor='black')
        ax3.axhline(y=0, color='black', linestyle='-', linewidth=1)
        
        ax3.set_xticks(x)
        ax3.set_xticklabels(bin_stats['Bin'], rotation=45, ha='right')
        ax3.set_xlabel('Probability Bin', fontsize=11)
        ax3.set_ylabel('Gap (Actual - Predicted)', fontsize=11)
        ax3.set_title('Calibration Gap by Bin\n(+ve = Underconfident, -ve = Overconfident)', fontweight='bold')
        ax3.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bar, gap in zip(bars, gaps):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{gap:.3f}', ha='center', va='bottom' if gap >= 0 else 'top', fontsize=8)
    
    # Plot 4: Metrics Summary
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    # Create summary text
    summary_text = f"""
    CALIBRATION METRICS SUMMARY
    {'='*40}
    
    Brier Score:  {brier:.4f}
    (Lower is better, 0 = perfect, 0.25 = random)
    
    Expected Calibration Error (ECE): {ece:.4f}
    (Average gap between predicted & actual probability)
    
    Maximum Calibration Error (MCE): {calibration_results['mce']:.4f}
    (Worst-case calibration gap)
    
    Overall Quality: {calibration_results['quality']}
    
    {'='*40}
    
    INTERPRETATION:
    
    {'Overconfident' if np.mean(prob_true - prob_pred) < 0 else 'Underconfident'}:
    Model {'over' if np.mean(prob_true - prob_pred) < 0 else 'under'}estimates
    churn probabilities on average.
    
    {'='*40}
    
    RECOMMENDATION:
    {'Probabilities are well-calibrated!' if brier < 0.15 else 'Consider probability calibration (Platt scaling or isotonic regression).'}
    """
    
    ax4.text(0.1, 0.9, summary_text, transform=ax4.transAxes, fontsize=11,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle(f'Model Calibration Analysis - {model_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


def create_calibration_report(y_true, y_prob, model_name="LightGBM"):
    """
    Generate comprehensive calibration analysis report.
    """
    print("\n" + "=" * 60)
    print("[INFO] PROBABILITY CALIBRATION ANALYSIS")
    print("=" * 60)
    
    # Analyze calibration
    calibration_results = analyze_calibration(y_true, y_prob, n_bins=10)
    
    print(f"\n[INFO] Calibration Metrics:")
    print("-" * 50)
    print(f"Brier Score:    {calibration_results['brier_score']:.4f}")
    print(f"  (0 = perfect, 0.25 = random guessing)")
    print(f"ECE:            {calibration_results['ece']:.4f}")
    print(f"MCE:            {calibration_results['mce']:.4f}")
    print(f"Quality:        {calibration_results['quality']}")
    
    print(f"\n[INFO] Bin-wise Calibration Statistics:")
    print("-" * 50)
    print(calibration_results['bin_stats'].to_string(index=False))
    
    # Interpretation
    prob_true = calibration_results['prob_true']
    prob_pred = calibration_results['prob_pred']
    
    if len(prob_true) > 0:
        avg_gap = np.mean(prob_true - prob_pred)
        if avg_gap > 0.02:
            print(f"\n[INFO] Model is UNDERCONFIDENT:")
            print(f"  Actual churn rate is higher than predicted probabilities.")
            print(f"  Average gap: +{avg_gap:.3f}")
        elif avg_gap < -0.02:
            print(f"\n[INFO] Model is OVERCONFIDENT:")
            print(f"  Actual churn rate is lower than predicted probabilities.")
            print(f"  Average gap: {avg_gap:.3f}")
        else:
            print(f"\n[INFO] Model is WELL-CALIBRATED:")
            print(f"  Predicted probabilities closely match actual churn rates.")
    
    return calibration_results


# =============================================================================
# 13) Multi-Model Comparison
# =============================================================================
def get_models(random_state=42):
    """
    Define multiple models for comparison.
    Returns dict of model name -> model instance.
    """
    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, 
            random_state=random_state,
            class_weight='balanced'
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            random_state=random_state,
            n_jobs=-1
        ),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            random_state=random_state
        ),
        'XGBoost': XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=random_state,
            eval_metric='logloss',
            verbosity=0
        ),
        'LightGBM': LGBMClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=random_state,
            verbosity=-1
        ),
        'CatBoost': CatBoostClassifier(
            iterations=200,
            depth=6,
            learning_rate=0.1,
            random_state=random_state,
            verbose=False
        )
    }
    return models


def delong_roc_test(y_true, y_pred1, y_pred2):
    """
    DeLong test for comparing two ROC-AUC scores.
    Returns z-statistic and p-value.
    
    Based on: DeLong et al. (1988) Comparing the Areas Under Two or More 
    Correlated Receiver Operating Characteristic Curves.
    """
    n1 = np.sum(y_true == 1)
    n0 = np.sum(y_true == 0)
    
    # Get predictions for positive and negative classes
    pred1_pos = y_pred1[y_true == 1]
    pred1_neg = y_pred1[y_true == 0]
    pred2_pos = y_pred2[y_true == 1]
    pred2_neg = y_pred2[y_true == 0]
    
    # Calculate AUCs
    auc1 = roc_auc_score(y_true, y_pred1)
    auc2 = roc_auc_score(y_true, y_pred2)
    
    # Placement values
    def compute_placements(pred_pos, pred_neg):
        placements = np.zeros(len(pred_pos))
        for i, p in enumerate(pred_pos):
            placements[i] = np.mean(p > pred_neg) + 0.5 * np.mean(p == pred_neg)
        return placements
    
    V10_1 = compute_placements(pred1_pos, pred1_neg)
    V10_2 = compute_placements(pred2_pos, pred2_neg)
    V01_1 = compute_placements(pred1_neg, pred1_pos)
    V01_2 = compute_placements(pred2_neg, pred2_pos)
    
    # Variance components
    S10_1 = np.var(V10_1, ddof=1) if len(V10_1) > 1 else 0
    S10_2 = np.var(V10_2, ddof=1) if len(V10_2) > 1 else 0
    S01_1 = np.var(V01_1, ddof=1) if len(V01_1) > 1 else 0
    S01_2 = np.var(V01_2, ddof=1) if len(V01_2) > 1 else 0
    
    # Covariance
    S10_12 = np.cov(V10_1, V10_2, ddof=1)[0, 1] if len(V10_1) > 1 else 0
    S01_12 = np.cov(V01_1, V01_2, ddof=1)[0, 1] if len(V01_1) > 1 else 0
    
    # Variance of difference
    var_auc1 = (S10_1 / n1) + (S01_1 / n0)
    var_auc2 = (S10_2 / n1) + (S01_2 / n0)
    cov_auc = (S10_12 / n1) + (S01_12 / n0)
    
    var_diff = var_auc1 + var_auc2 - 2 * cov_auc
    
    if var_diff <= 0:
        return 0, 1.0  # No difference
    
    # Z-statistic
    z = (auc1 - auc2) / np.sqrt(var_diff)
    
    # Two-sided p-value
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    
    return z, p_value


def run_model_comparison(X_train, y_train, X_test, y_test, n_cv_folds=5):
    """
    Compare multiple models with cross-validation and statistical tests.
    Returns comparison DataFrame and trained models.
    """
    print("\n" + "=" * 60)
    print("[INFO] MULTI-MODEL COMPARISON")
    print("=" * 60)
    
    models = get_models()
    results = []
    trained_models = {}
    predictions = {}
    
    # Scale data for Logistic Regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    cv = StratifiedKFold(n_splits=n_cv_folds, shuffle=True, random_state=42)
    
    for name, model in models.items():
        print(f"\n[INFO] Training: {name}")
        print("-" * 40)
        
        # Use scaled data for Logistic Regression
        if name == 'Logistic Regression':
            X_tr, X_te = X_train_scaled, X_test_scaled
        else:
            X_tr, X_te = X_train, X_test
        
        # Cross-validation
        cv_scores = []
        for fold, (train_idx, val_idx) in enumerate(cv.split(X_tr, y_train), 1):
            if isinstance(X_tr, pd.DataFrame):
                X_fold_train = X_tr.iloc[train_idx]
                X_fold_val = X_tr.iloc[val_idx]
            else:
                X_fold_train = X_tr[train_idx]
                X_fold_val = X_tr[val_idx]
            
            y_fold_train = y_train[train_idx]
            y_fold_val = y_train[val_idx]
            
            model_clone = model.__class__(**model.get_params())
            model_clone.fit(X_fold_train, y_fold_train)
            
            y_prob_val = model_clone.predict_proba(X_fold_val)[:, 1]
            cv_scores.append(roc_auc_score(y_fold_val, y_prob_val))
        
        cv_mean = np.mean(cv_scores)
        cv_std = np.std(cv_scores, ddof=1)
        
        # Train on full training set
        model.fit(X_tr, y_train)
        trained_models[name] = model
        
        # Test set predictions
        y_pred = model.predict(X_te)
        y_prob = model.predict_proba(X_te)[:, 1]
        predictions[name] = y_prob
        
        # Calculate metrics
        metrics = {
            'Model': name,
            'CV_AUC_Mean': cv_mean,
            'CV_AUC_Std': cv_std,
            'Test_Accuracy': accuracy_score(y_test, y_pred),
            'Test_Precision': precision_score(y_test, y_pred),
            'Test_Recall': recall_score(y_test, y_pred),
            'Test_F1': f1_score(y_test, y_pred),
            'Test_AUC': roc_auc_score(y_test, y_prob),
            'Brier_Score': brier_score_loss(y_test, y_prob)
        }
        results.append(metrics)
        
        print(f"  CV AUC:   {cv_mean:.4f} (+/- {cv_std:.4f})")
        print(f"  Test AUC: {metrics['Test_AUC']:.4f}")
        print(f"  Test F1:  {metrics['Test_F1']:.4f}")
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('Test_AUC', ascending=False).reset_index(drop=True)
    
    print("\n" + "=" * 60)
    print("[INFO] MODEL COMPARISON RESULTS (Sorted by Test AUC):")
    print("=" * 60)
    print(results_df[['Model', 'CV_AUC_Mean', 'CV_AUC_Std', 'Test_AUC', 'Test_F1', 'Brier_Score']].to_string(index=False))
    
    return results_df, trained_models, predictions


def run_statistical_tests(y_test, predictions, results_df):
    """
    Run DeLong tests to compare the best model against others.
    """
    print("\n" + "=" * 60)
    print("[INFO] STATISTICAL SIGNIFICANCE TESTS (DeLong)")
    print("=" * 60)
    
    best_model = results_df.iloc[0]['Model']
    best_pred = predictions[best_model]
    
    print(f"\nComparing '{best_model}' (best) against other models:")
    print("-" * 50)
    
    test_results = []
    
    for model_name, pred in predictions.items():
        if model_name == best_model:
            continue
        
        z_stat, p_value = delong_roc_test(y_test, best_pred, pred)
        auc_diff = roc_auc_score(y_test, best_pred) - roc_auc_score(y_test, pred)
        
        significance = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else ""
        
        test_results.append({
            'Comparison': f"{best_model} vs {model_name}",
            'AUC_Diff': auc_diff,
            'Z_Statistic': z_stat,
            'P_Value': p_value,
            'Significant': 'Yes' if p_value < 0.05 else 'No'
        })
        
        print(f"{model_name}:")
        print(f"  AUC Difference: {auc_diff:+.4f}")
        print(f"  Z-statistic:    {z_stat:.4f}")
        print(f"  P-value:        {p_value:.4f} {significance}")
        print(f"  Significant:    {'Yes (p < 0.05)' if p_value < 0.05 else 'No'}")
        print()
    
    test_df = pd.DataFrame(test_results)
    
    # Summary
    sig_count = (test_df['P_Value'] < 0.05).sum()
    total = len(test_df)
    
    print("-" * 50)
    print(f"[INFO] {best_model} is significantly better than {sig_count}/{total} models (p < 0.05)")
    
    return test_df


def plot_model_comparison(results_df, y_test, predictions):
    """
    Visualize model comparison with multiple plots.
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    models = results_df['Model'].values
    colors = plt.cm.Set2(np.linspace(0, 1, len(models)))
    
    # Plot 1: Test AUC Comparison (Bar)
    ax1 = axes[0, 0]
    x = np.arange(len(models))
    bars = ax1.bar(x, results_df['Test_AUC'], color=colors, edgecolor='black', alpha=0.8)
    ax1.errorbar(x, results_df['CV_AUC_Mean'], yerr=results_df['CV_AUC_Std'], 
                 fmt='none', color='black', capsize=5, capthick=2, label='CV Std')
    
    # Add value labels
    for bar, val in zip(bars, results_df['Test_AUC']):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=45, ha='right')
    ax1.set_ylabel('ROC-AUC')
    ax1.set_title('Model Comparison: Test AUC (with CV Error Bars)', fontweight='bold')
    ax1.set_ylim(min(results_df['Test_AUC']) - 0.05, max(results_df['Test_AUC']) + 0.03)
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Plot 2: ROC Curves
    ax2 = axes[0, 1]
    for i, (model_name, y_prob) in enumerate(predictions.items()):
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax2.plot(fpr, tpr, color=colors[i], linewidth=2, label=f'{model_name} (AUC={auc:.4f})')
    
    ax2.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax2.set_xlabel('False Positive Rate')
    ax2.set_ylabel('True Positive Rate')
    ax2.set_title('ROC Curves Comparison', fontweight='bold')
    ax2.legend(loc='lower right', fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Multiple Metrics Comparison
    ax3 = axes[1, 0]
    metrics = ['Test_Accuracy', 'Test_Precision', 'Test_Recall', 'Test_F1']
    metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1']
    
    x = np.arange(len(models))
    width = 0.2
    
    for i, (metric, label) in enumerate(zip(metrics, metric_labels)):
        offset = (i - 1.5) * width
        ax3.bar(x + offset, results_df[metric], width, label=label, alpha=0.8)
    
    ax3.set_xticks(x)
    ax3.set_xticklabels(models, rotation=45, ha='right')
    ax3.set_ylabel('Score')
    ax3.set_title('Multi-Metric Comparison', fontweight='bold')
    ax3.legend(loc='lower right')
    ax3.set_ylim(0, 1.05)
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Plot 4: CV AUC with Confidence Intervals
    ax4 = axes[1, 1]
    
    y_pos = np.arange(len(models))
    cv_means = results_df['CV_AUC_Mean'].values
    cv_stds = results_df['CV_AUC_Std'].values
    
    # 95% CI
    ci_95 = 1.96 * cv_stds / np.sqrt(5)  # 5-fold CV
    
    ax4.barh(y_pos, cv_means, xerr=ci_95, color=colors, alpha=0.8, 
             capsize=5, edgecolor='black')
    
    for i, (mean, ci) in enumerate(zip(cv_means, ci_95)):
        ax4.text(mean + ci + 0.005, i, f'{mean:.4f}', va='center', fontsize=10)
    
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(models)
    ax4.set_xlabel('CV ROC-AUC (95% CI)')
    ax4.set_title('Cross-Validation Performance with 95% CI', fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='x')
    
    plt.suptitle('Multi-Model Comparison Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


def create_ensemble(trained_models, X_train, y_train, X_test, y_test):
    """
    Create ensemble models (Voting and Stacking).
    """
    print("\n" + "=" * 60)
    print("[INFO] ENSEMBLE MODELS")
    print("=" * 60)
    
    # Scale data for LogReg in ensemble
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Select top models for ensemble (exclude LogReg due to scaling issues)
    ensemble_models = [
        ('rf', trained_models['Random Forest']),
        ('xgb', trained_models['XGBoost']),
        ('lgb', trained_models['LightGBM']),
        ('cb', trained_models['CatBoost'])
    ]
    
    results = []
    
    # 1. Soft Voting Ensemble
    print("\n[INFO] Training Soft Voting Ensemble...")
    voting_clf = VotingClassifier(
        estimators=ensemble_models,
        voting='soft',
        n_jobs=-1
    )
    voting_clf.fit(X_train, y_train)
    
    y_pred_vote = voting_clf.predict(X_test)
    y_prob_vote = voting_clf.predict_proba(X_test)[:, 1]
    
    vote_metrics = {
        'Model': 'Voting Ensemble',
        'Test_AUC': roc_auc_score(y_test, y_prob_vote),
        'Test_F1': f1_score(y_test, y_pred_vote),
        'Test_Precision': precision_score(y_test, y_pred_vote),
        'Test_Recall': recall_score(y_test, y_pred_vote)
    }
    results.append(vote_metrics)
    print(f"  Test AUC: {vote_metrics['Test_AUC']:.4f}")
    print(f"  Test F1:  {vote_metrics['Test_F1']:.4f}")
    
    # 2. Stacking Ensemble
    print("\n[INFO] Training Stacking Ensemble...")
    stacking_clf = StackingClassifier(
        estimators=ensemble_models,
        final_estimator=LogisticRegression(max_iter=1000),
        cv=5,
        passthrough=False,
        n_jobs=-1
    )
    stacking_clf.fit(X_train, y_train)
    
    y_pred_stack = stacking_clf.predict(X_test)
    y_prob_stack = stacking_clf.predict_proba(X_test)[:, 1]
    
    stack_metrics = {
        'Model': 'Stacking Ensemble',
        'Test_AUC': roc_auc_score(y_test, y_prob_stack),
        'Test_F1': f1_score(y_test, y_pred_stack),
        'Test_Precision': precision_score(y_test, y_pred_stack),
        'Test_Recall': recall_score(y_test, y_pred_stack)
    }
    results.append(stack_metrics)
    print(f"  Test AUC: {stack_metrics['Test_AUC']:.4f}")
    print(f"  Test F1:  {stack_metrics['Test_F1']:.4f}")
    
    ensemble_df = pd.DataFrame(results)
    
    print("\n[INFO] Ensemble Results:")
    print("-" * 50)
    print(ensemble_df.to_string(index=False))
    
    return {
        'voting': voting_clf,
        'stacking': stacking_clf,
        'results': ensemble_df,
        'predictions': {
            'voting': y_prob_vote,
            'stacking': y_prob_stack
        }
    }


# =============================================================================
# 14) Main Pipeline
# =============================================================================
def main():
    """Run the complete data preparation pipeline."""
    print("=" * 60)
    print(" CUSTOMER CHURN - DATA PREPARATION PIPELINE")
    print("=" * 60)
    
    # 1) Load data
    df = load_data(DATA_PATH)
    
    # 2) Basic EDA
    basic_checks(df)
    
    # 3) Preprocess
    print("\n" + "=" * 60)
    print("[INFO] Preprocessing data...")
    print("=" * 60)
    X, y = simple_preprocess(df)
    
    # 4) Train-test split
    print("\n" + "=" * 60)
    print("[INFO] Splitting data into train/test sets...")
    print("=" * 60)
    X_train, X_test, y_train, y_test = split_and_check(X, y)
    
    # 5) Run imbalance handling experiments
    print("\n" + "=" * 60)
    print("[INFO] Running imbalance handling experiments with LightGBM...")
    print("=" * 60)
    results_df = run_imbalance_experiments(X_train, y_train, X_test, y_test)
    
    # 6) Display final results
    print("\n" + "=" * 60)
    print("[INFO] FINAL RESULTS - Sorted by ROC_AUC:")
    print("=" * 60)
    print(results_df.to_string(index=False))
    
    # 7) Plot comparisons
    print("\n[INFO] Generating comparison plots...")
    plot_metric_bar(results_df, metric="ROC_AUC")
    plot_metric_bar(results_df, metric="F1")
    
    # 8) Hyperparameter tuning with Optuna
    # Using best method from experiments (you can change this)
    best_method = results_df.iloc[0]["Method"]  # Best by ROC_AUC
    print(f"\n[INFO] Selected '{best_method}' for hyperparameter tuning (best ROC_AUC)")
    
    best_params, best_model, tuned_metrics, study = run_optuna_tuning(
        X_train, y_train, X_test, y_test,
        method_name=best_method,
        n_trials=50  # Increase for better results (100-200 recommended)
    )
    
    # 9) Plot optimization history
    plot_optimization_history(study, title=f"LightGBM Tuning with {best_method}")
    
    # 10) Compare baseline vs tuned
    print("\n" + "=" * 60)
    print("[INFO] BASELINE vs TUNED MODEL COMPARISON:")
    print("=" * 60)
    
    baseline_metrics = results_df[results_df["Method"] == best_method].iloc[0]
    
    comparison_df = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"],
        "Baseline": [
            baseline_metrics["Accuracy"],
            baseline_metrics["Precision"],
            baseline_metrics["Recall"],
            baseline_metrics["F1"],
            baseline_metrics["ROC_AUC"]
        ],
        "Tuned": [
            tuned_metrics["Accuracy"],
            tuned_metrics["Precision"],
            tuned_metrics["Recall"],
            tuned_metrics["F1"],
            tuned_metrics["ROC_AUC"]
        ]
    })
    comparison_df["Improvement"] = comparison_df["Tuned"] - comparison_df["Baseline"]
    comparison_df["Improvement%"] = (comparison_df["Improvement"] / comparison_df["Baseline"]) * 100
    
    print(comparison_df.to_string(index=False))
    
    # 11) Cross-validation for robust evaluation
    print("\n" + "=" * 60)
    print("[INFO] Running Cross-Validation for Robust Evaluation...")
    print("=" * 60)
    
    # Setup resampler for CV based on best method
    cv_resampler = None
    if best_method == "SMOTE":
        cv_resampler = SMOTE(random_state=42)
    elif best_method == "Borderline-SMOTE":
        cv_resampler = BorderlineSMOTE(random_state=42)
    elif best_method == "ROS":
        cv_resampler = RandomOverSampler(random_state=42)
    elif best_method == "RUS":
        cv_resampler = RandomUnderSampler(random_state=42)
    elif best_method == "SMOTE+Tomek":
        cv_resampler = SMOTETomek(random_state=42)
    elif best_method == "SMOTEENN":
        cv_resampler = SMOTEENN(random_state=42)
    
    # Run cross-validation with tuned parameters
    fold_results, cv_summary = run_cross_validation(
        X, y, 
        model_params=best_params,
        resampler=cv_resampler,
        n_splits=5
    )
    
    # 12) Visualize CV results
    print("\n[INFO] Generating cross-validation plots...")
    plot_cv_results(fold_results, cv_summary, 
                    title=f"Cross-Validation Results ({best_method} + Tuned LightGBM)")
    plot_fold_comparison(fold_results, 
                         title=f"Per-Fold Performance ({best_method})")
    
    # 13) Feature Importance Analysis
    print("\n" + "=" * 60)
    print("[INFO] Running Feature Importance Analysis...")
    print("=" * 60)
    
    # Get feature names
    if isinstance(X_train, pd.DataFrame):
        feature_names = X_train.columns.tolist()
    else:
        feature_names = [f'Feature_{i}' for i in range(X_train.shape[1])]
    
    # Generate comprehensive feature importance report
    importance_results = create_feature_importance_report(
        best_model, X_train, X_test, y_test, feature_names
    )
    
    # 14) Visualize feature importance
    print("\n[INFO] Generating feature importance plots...")
    
    # Comparison plot
    plot_feature_importance_comparison(
        importance_results['lgb_importance'],
        importance_results['perm_importance'],
        top_n=10
    )
    
    # SHAP plots
    plot_shap_summary(
        importance_results['shap_values'],
        importance_results['X_sample'],
        max_display=10
    )
    
    # SHAP dependence plots for top 4 features
    top_features = importance_results['shap_importance']['Feature'].head(4).tolist()
    plot_shap_dependence(
        importance_results['shap_values'],
        importance_results['X_sample'],
        top_features,
        n_features=4
    )
    
    # 15) Threshold Optimization
    print("\n" + "=" * 60)
    print("[INFO] Running Threshold Optimization...")
    print("=" * 60)
    
    # Get predictions on test set
    y_prob_test = best_model.predict_proba(X_test)[:, 1]
    
    # Generate threshold report
    threshold_metrics, optimal_thresholds, best_cost_threshold = create_threshold_report(
        y_test, y_prob_test
    )
    
    # 16) Visualize threshold analysis
    print("\n[INFO] Generating threshold optimization plots...")
    plot_threshold_analysis(y_test, y_prob_test, threshold_metrics, optimal_thresholds)
    
    # 17) Calibration Analysis
    print("\n" + "=" * 60)
    print("[INFO] Running Calibration Analysis...")
    print("=" * 60)
    
    calibration_results = create_calibration_report(y_test, y_prob_test, model_name="LightGBM")
    
    # 18) Visualize calibration
    print("\n[INFO] Generating calibration plots...")
    plot_calibration_curve(y_test, y_prob_test, calibration_results, model_name="Tuned LightGBM")
    
    # 19) Multi-Model Comparison
    print("\n" + "=" * 60)
    print("[INFO] Running Multi-Model Comparison...")
    print("=" * 60)
    
    model_comparison_df, trained_models, model_predictions = run_model_comparison(
        X_train, y_train, X_test, y_test, n_cv_folds=5
    )
    
    # 20) Statistical Significance Tests
    stat_tests_df = run_statistical_tests(y_test, model_predictions, model_comparison_df)
    
    # 21) Visualize model comparison
    print("\n[INFO] Generating model comparison plots...")
    plot_model_comparison(model_comparison_df, y_test, model_predictions)
    
    # 22) Ensemble Models
    ensemble_results = create_ensemble(trained_models, X_train, y_train, X_test, y_test)
    
    # 23) Final summary
    print("\n" + "=" * 60)
    print("[INFO] FINAL MODEL PERFORMANCE SUMMARY")
    print("=" * 60)
    
    # Best single model from comparison
    best_single_model = model_comparison_df.iloc[0]['Model']
    best_single_auc = model_comparison_df.iloc[0]['Test_AUC']
    
    # Best ensemble
    best_ensemble = ensemble_results['results'].sort_values('Test_AUC', ascending=False).iloc[0]
    
    print(f"\n--- Model Comparison Results ---")
    print(f"Best Single Model: {best_single_model} (AUC={best_single_auc:.4f})")
    print(f"Best Ensemble:     {best_ensemble['Model']} (AUC={best_ensemble['Test_AUC']:.4f})")
    
    print(f"\n--- Tuned LightGBM (Optuna) ---")
    print(f"ROC_AUC: {tuned_metrics['ROC_AUC']:.4f}")
    print(f"F1:      {tuned_metrics['F1']:.4f}")
    
    cv_auc = cv_summary[cv_summary['Metric'] == 'ROC_AUC'].iloc[0]
    cv_f1 = cv_summary[cv_summary['Metric'] == 'F1'].iloc[0]
    
    print(f"\n--- 5-Fold Cross-Validation ---")
    print(f"ROC_AUC: {cv_auc['Mean']:.4f} +/- {cv_auc['Std']:.4f}")
    print(f"F1:      {cv_f1['Mean']:.4f} +/- {cv_f1['Std']:.4f}")
    
    print(f"\n--- Top 3 Features (SHAP) ---")
    for i, row in importance_results['shap_importance'].head(3).iterrows():
        print(f"  {row['Feature']}: SHAP={row['Mean_Abs_SHAP']:.4f}")
    
    print(f"\n--- Optimal Thresholds ---")
    if 'max_f1' in optimal_thresholds:
        print(f"  Max F1:      t={optimal_thresholds['max_f1']['threshold']:.2f} (F1={optimal_thresholds['max_f1']['f1']:.4f})")
    print(f"  Cost-Optimal: t={best_cost_threshold:.2f}")
    
    print(f"\n--- Calibration ---")
    print(f"  Brier: {calibration_results['brier_score']:.4f} | ECE: {calibration_results['ece']:.4f} | Quality: {calibration_results['quality']}")
    
    # Done
    print("\n" + "=" * 60)
    print("[INFO] PIPELINE COMPLETE!")
    print("[INFO] PhD-level analysis finished successfully.")
    print("=" * 60)
    print("\nDeliverables:")
    print("  - Multi-model comparison (6 models)")
    print("  - Statistical significance tests (DeLong)")
    print("  - Ensemble models (Voting, Stacking)")
    print("  - Tuned LightGBM (Optuna)")
    print("  - Cross-validation results")
    print("  - Feature importance (SHAP)")
    print("  - Threshold optimization")
    print("  - Calibration analysis")
    print("=" * 60)
    
    return {
        'tuned_model': best_model,
        'tuned_params': best_params,
        'cv_summary': cv_summary,
        'importance': importance_results,
        'thresholds': optimal_thresholds,
        'calibration': calibration_results,
        'model_comparison': model_comparison_df,
        'trained_models': trained_models,
        'ensemble': ensemble_results,
        'stat_tests': stat_tests_df
    }


# =============================================================================
# Entry Point
# =============================================================================
if __name__ == "__main__":
    results = main()

