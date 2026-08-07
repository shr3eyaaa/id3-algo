import numpy as np
import pandas as pd

#  ID3 DECISION TREE IMPLEMENTATION
class Node:
    def __init__(self, feature=None, value=None, left=None, right=None, *, leaf_value=None):
        self.feature = feature        # Feature name or index to split on
        self.value = value            # Split value threshold (for continuous) or category
        self.left = left              # Left subtree (True/Less than or equal)
        self.right = right            # Right subtree (False/Greater than)
        self.leaf_value = leaf_value  # Target class prediction if leaf node

    def is_leaf_node(self):
        return self.leaf_value is not None

class ID3DecisionTree:
    def __init__(self, max_depth=5, min_samples_split=10):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None
        self.feature_importances_ = {}

    def _entropy(self, y):
        hist = np.bincount(y)
        ps = hist / len(y)
        return -np.sum([p * np.log2(p) for p in ps if p > 0])

    def _information_gain(self, y, X_column, threshold):
        parent_entropy = self._entropy(y)
        left_idxs, right_idxs = self._split(X_column, threshold)

        if len(left_idxs) == 0 or len(right_idxs) == 0:
            return 0

        n = len(y)
        n_l, n_r = len(left_idxs), len(right_idxs)
        e_l, e_r = self._entropy(y[left_idxs]), self._entropy(y[right_idxs])
        child_entropy = (n_l / n) * e_l + (n_r / n) * e_r

        ig = parent_entropy - child_entropy
        return ig

    def _split(self, X_column, split_thresh):
        left_idxs = np.argwhere(X_column <= split_thresh).flatten()
        right_idxs = np.argwhere(X_column > split_thresh).flatten()
        return left_idxs, right_idxs

    def _best_split(self, X, y, feat_idxs):
        best_gain = -1
        split_idx, split_threshold = None, None

        for feat_idx in feat_idxs:
            X_column = X[:, feat_idx]
            thresholds = np.unique(X_column)
            for thresh in thresholds:
                gain = self._information_gain(y, X_column, thresh)
                if gain > best_gain:
                    best_gain = gain
                    split_idx = feat_idx
                    split_threshold = thresh

        return split_idx, split_threshold, best_gain

    def _build_tree(self, X, y, depth=0):
        n_samples, n_feats = X.shape
        n_labels = len(np.unique(y))

        # Check stopping criteria
        if depth >= self.max_depth or n_labels == 1 or n_samples < self.min_samples_split:
            leaf_value = self._most_common_label(y)
            return Node(leaf_value=leaf_value)

        feat_idxs = list(range(n_feats))
        best_feat, best_thresh, best_gain = self._best_split(X, y, feat_idxs)

        if best_gain <= 0:
            return Node(leaf_value=self._most_common_label(y))

        # Track feature importance score based on cumulative information gain
        self.feature_importances_[best_feat] = self.feature_importances_.get(best_feat, 0) + (best_gain * n_samples)

        left_idxs, right_idxs = self._split(X[:, best_feat], best_thresh)
        left = self._build_tree(X[left_idxs, :], y[left_idxs], depth + 1)
        right = self._build_tree(X[right_idxs, :], y[right_idxs], depth + 1)

        return Node(feature=best_feat, value=best_thresh, left=left, right=right)

    def _most_common_label(self, y):
        if len(y) == 0:
            return 0
        return np.bincount(y).argmax()

    def fit(self, X, y):
        self.root = self._build_tree(X, y)

    def _traverse_tree(self, x, node):
        if node.is_leaf_node():
            return node.leaf_value

        if x[node.feature] <= node.value:
            return self._traverse_tree(x, node.left)
        return self._traverse_tree(x, node.right)

    def predict(self, X):
        return np.array([self._traverse_tree(x, self.root) for x in X])

# 2. DATASET PROCESSING & SLICING
# Replace 'recruitment_data.csv' with dataset path
# Example synthetic loader matching Utrecht Fairness Dataset structure:
def load_and_preprocess_data(filepath=None):
    if filepath:
        df = pd.read_csv(2025-fairness-recruitment-dataset.csv)
    else:
        # Mock dataset generator matching Utrecht recruitment schema
        np.random.seed(42)
        n = 1000
        df = pd.DataFrame({
            'Age': np.random.randint(20, 60, size=n),
            'Gender': np.random.choice(['Male', 'Female', 'Other'], size=n, p=[0.48, 0.48, 0.04]),
            'EducationLevel': np.random.choice([1, 2, 3, 4], size=n), # High School to PhD
            'ExperienceYears': np.random.randint(0, 25, size=n),
            'Hired': np.random.choice([0, 1], size=n, p=[0.6, 0.4])
        })
    
    # Binning age for demographic evaluation
    df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 25, 35, 100], labels=['<25', '25–35', '35+'])
    return df

df = load_and_preprocess_data()

# Features vs Target
feature_cols = ['Age', 'EducationLevel', 'ExperienceYears']
# Encode categorical gender if used directly inside features
df_encoded = df.copy()
df_encoded['Gender_Code'] = df_encoded['Gender'].astype('category').cat.codes
feature_cols_all = feature_cols + ['Gender_Code']

X = df_encoded[feature_cols_all].values
y = df_encoded['Hired'].values

# Train/Test Split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
    X, y, df_encoded, test_size=0.3, random_state=42
)

# Train ID3 Model
tree = ID3DecisionTree(max_depth=4, min_samples_split=10)
tree.fit(X_train, y_train)
preds = tree.predict(X_test)
df_test['Predictions'] = preds

# 3. EVALUATION METRICS
def calculate_metrics(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tn = np.sum((y_true == 0) & (y_pred == 0))

    accuracy = (tp + tn) / (tp + fp + fn + tn + 1e-9)
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-9)

    return {'Accuracy': accuracy, 'Precision': precision, 'Recall': recall, 'F1-Score': f1}

overall_metrics = calculate_metrics(y_test, preds)
print("=== Overall Model Performance ===")
for k, v in overall_metrics.items():
    print(f"{k}: {v:.4f}")

# 4. FAIRNESS ANALYSIS
print("\n=== Fairness Analysis by Demographic Groups ===")

def evaluate_fairness(df_sub, group_col):
    results = {}
    groups = df_sub[group_col].unique()
    
    for g in groups:
        sub = df_sub[df_sub[group_col] == g]
        y_true = sub['Hired'].values
        y_pred = sub['Predictions'].values
        
        # Demographic Parity: P(Y_hat = 1 | Group)
        selection_rate = np.mean(y_pred == 1)
        
        # Equal Opportunity: P(Y_hat = 1 | Y = 1, Group) [True Positive Rate / Recall]
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        tpr = tp / (tp + fn + 1e-9)
        
        results[g] = {
            'Count': len(sub),
            'Demographic Parity (Selection Rate)': selection_rate,
            'Equal Opportunity (TPR/Recall)': tpr
        }
    return pd.DataFrame(results).T

print("\n--- Gender Analysis ---")
print(evaluate_fairness(df_test, 'Gender'))

print("\n--- Age Group Analysis ---")
print(evaluate_fairness(df_test, 'AgeGroup'))