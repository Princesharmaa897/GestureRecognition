# Hand Gesture Recognition (E10)

A machine learning project that recognizes hand gestures using MYO sEMG (surface electromyography) sensor data with multiple classification algorithms and advanced feature engineering.

## 📊 Dataset

- **Source**: MYO sEMG (surface electromyography) sensor data
- **Sensors**: 8 EMG channels capturing muscle electrical activity
- **Gestures**: 4 hand gestures (Rock, Scissors, Paper, OK)
- **Format**: CSV file with 8 sensor channels + gesture label
- **Demo**: Synthetic dataset available if real data not provided

## 🎯 Objective

Recognize hand gestures in real-time using electromyography sensors and compare multiple machine learning algorithms for optimal accuracy.

## 🏗️ Project Structure

```
E10GestureRecognition/
├── Code.py                          # Main script with full pipeline
├── gesture_recognition_results.csv  # Generated: Model comparison results
└── README.md                        # This file
```

## 🔧 Technologies Used

- **Libraries**: scikit-learn, pandas, numpy, matplotlib, seaborn
- **Python**: 3.7+
- **Data Format**: CSV with sensor channels and gesture labels

## 📈 Models Implemented

1. **Logistic Regression** - Linear classifier with multi-class OvR strategy
2. **K-Nearest Neighbors (KNN)** - k=5 neighbors classifier
3. **Decision Tree** - Single tree classifier
4. **Random Forest** - Ensemble with 100 estimators
5. **Support Vector Machine (SVM)** - RBF kernel with probability estimates

## 🔄 Workflow

### 1. Data Loading
- **Command-line interface** for flexible data input:
  - `--data`: Specify custom dataset path
  - `--label`: Specify label column name (default: "gesture")
  - `--demo`: Generate synthetic demo dataset
- **Auto-detection**: Searches for CSV files matching patterns (*myo*.csv, *emg*.csv, *gesture*.csv)
- **Multiple sources**: Supports real sensor data or synthetic demo data

### 2. Data Exploration & Summarization
- Display dataset shape and column names
- Show sample rows
- Print label distribution across 4 gestures
- Calculate and display summary statistics
- Identify numeric and categorical columns

### 3. Exploratory Data Analysis (EDA)
- **Class Distribution**: Count plot showing gesture distribution
- **Correlation Heatmap**: Correlation matrix of sensor channels
- **Feature Distributions**: Histograms of all sensor channels (25 bins)
- Helps identify patterns and anomalies in sensor data

### 4. Label Encoding
- Normalize labels to lowercase strings
- Use LabelEncoder for proper numeric encoding
- Map custom labels if label_map provided
- Print encoding mapping for reference
- Support for custom gesture mappings

### 5. Data Preprocessing
- **Missing Values**: Fill with column means if detected
- **Standardization**: StandardScaler normalization applied to all features
- Scales sensor data to zero mean and unit variance
- Essential for distance-based models (KNN, SVM)

### 6. Feature Selection
- **SelectKBest**: Select top 10 most important features using f_classif
- Reduces model complexity and training time
- Improves generalization by removing noise
- Prints selected feature names for interpretability

### 7. Train-Test Split
- 75% training / 25% testing split
- Stratified split maintains gesture distribution
- Random state = 42 for reproducibility

### 8. Cross-Validation
- **5-Fold Stratified Cross-Validation**: Ensures balanced folds
- Metrics: Accuracy, Precision (macro), Recall (macro), F1-score (macro)
- Reports mean and standard deviation of CV scores
- Helps estimate model generalization

### 9. Model Training & Evaluation
For each classifier:
- Train on training data
- Evaluate on test data with multiple metrics:
  - **Accuracy**: Overall correctness
  - **Precision (macro)**: Average precision across gestures
  - **Recall (macro)**: Average recall across gestures
  - **F1-score (macro)**: Harmonic mean of precision and recall
  - **ROC-AUC (macro)**: Area under ROC curve (one-vs-rest)
  - **Confusion Matrix**: Detailed prediction breakdown
  - **Classification Report**: Per-class metrics

### 10. Results Comparison
- Summary table with all metrics for each model
- Ranked by F1-score and accuracy
- Identifies best performing classifier
- Saves results to CSV file

### 11. Visualization
- Combined confusion matrices for all models
- Easy comparison of prediction patterns
- Shows which gestures are confused with each other

## 📊 Expected Output

### Console Output
- Dataset loading confirmation and path
- Dataset shape and statistics
- Label encoding mapping
- Label distribution across gestures
- Cross-validation results for each model
- Test set performance metrics for each model
- Classification reports (precision, recall, F1-score per gesture)
- Summary results table ranked by F1-score
- Best performing classifier identification
- Selected features list

### Generated Files
1. **gesture_recognition_results.csv** - Model comparison table with all metrics

### Visualizations
1. **Class Distribution Plot** - Countplot of gestures
2. **Correlation Heatmap** - EMG channel correlations
3. **Feature Distributions** - Histograms of all sensor channels
4. **Combined Confusion Matrices** - Grid showing all model predictions

## 🚀 Running the Project

### Basic Usage (Auto-detect dataset)
```bash
cd "E10GestureRecognition"
python Code.py
```

### With Real Dataset
```bash
python Code.py --data "path/to/dataset.csv" --label "gesture_column_name"
```

### Demo Mode (Synthetic Data)
```bash
python Code.py --demo
```

### Custom Label Column
```bash
python Code.py --label "custom_label_column"
```

## 🔑 Key Features

- **Flexible Data Input**: Supports custom paths, auto-detection, or synthetic demo data
- **Comprehensive Preprocessing**: Handles missing values, standardization, feature selection
- **Cross-Validation**: 5-fold stratified CV for robust evaluation
- **Multi-Model Comparison**: 5 different algorithms with consistent evaluation
- **Advanced Metrics**: Uses macro-averaged metrics for balanced multi-class assessment
- **Feature Selection**: Intelligently selects top 10 most important features
- **Detailed Reporting**: Classification reports for per-gesture analysis
- **Visualization**: EDA plots and combined confusion matrices
- **Reproducibility**: Fixed random states and stratified splits
- **Results Export**: Saves summary to CSV for further analysis

## 💡 Gesture Recognition Insights

### Why EMG for Gesture Recognition?
- EMG captures muscle activation patterns
- Different gestures produce distinct electrical signals
- Non-invasive but sensitive approach
- Real-time recognition potential

### 4 Gestures
- **Rock**: Closed fist
- **Scissors**: Two fingers extended
- **Paper**: Open hand
- **OK**: Thumb and forefinger circle

### Why Feature Selection Matters
- 8 EMG channels can be redundant
- Top 10 features reduce noise and improve training speed
- Helps identify most discriminative muscle activations
- Improves model generalization

### Why Macro-Averaging?
- Prevents bias toward dominant classes
- Fair evaluation for balanced multi-class problems
- Treats each gesture equally regardless of training samples
- Better reflects real-world performance

## 🔍 Analysis Tips

1. **Check class distribution** - Ensure balanced gesture samples
2. **Review confusion matrices** - See which gestures are confused
3. **Compare CV vs. test metrics** - Large gap indicates overfitting
4. **Analyze selected features** - Understand which EMG channels matter most
5. **Review per-class metrics** - Some gestures may be harder to recognize
6. **Check correlation heatmap** - Identify redundant sensor channels

## 📋 Expected Results

- **Accuracy**: Typically >80-90% with clean sensor data
- **Per-gesture metrics**: Should be similar across all 4 gestures
- **Best model**: Often Random Forest or SVM for this task
- **Low confusion**: Most confusion should be near-zero in confusion matrices
- **Feature selection**: Should identify 10 most relevant EMG channels

## ⚙️ Customization

### Change Number of Selected Features
Edit the function call:
```python
X_train, X_test, selected_features = select_features(X_train, y_train, X_test, feature_names, k=10)
```
Change `k=10` to desired number

### Change Cross-Validation Folds
Edit the function call:
```python
cv_result = cross_validate_model(model, X_train, y_train, cv=5)
```
Change `cv=5` to desired number of folds

### Add Custom Gestures
Update the label_map in main():
```python
label_map = {
    "gesture1": 0,
    "gesture2": 1,
    # Add more gestures
}
```

## ✅ Success Criteria

- Dataset loads successfully or generates demo data
- Data exploration shows all 4 gestures represented
- Preprocessing completes without errors
- Cross-validation runs for all 5 models
- All models train and predict successfully
- Metrics are computed and displayed
- Confusion matrices visualize predictions clearly
- Results CSV file is generated
- Best model is identified and reported
