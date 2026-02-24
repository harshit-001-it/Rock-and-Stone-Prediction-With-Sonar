import os
import sys
import subprocess

def check_and_install_requirements():
    """Checks for required libraries and installs them if missing."""
    requirements = ['pandas', 'numpy', 'scikit-learn', 'matplotlib', 'joblib']
    missing = []
    
    for lib in requirements:
        try:
            if lib == 'scikit-learn':
                __import__('sklearn')
            else:
                __import__(lib)
        except ImportError:
            missing.append(lib)
            
    if missing:
        print(f"Missing libraries detected: {missing}")
        print("Attempting to install them automatically...")
        try:
            # Upgrade pip first
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
            # Install missing packages
            subprocess.check_call([sys.executable, "-m", "pip", "install"] + missing)
            print("Successfully installed missing libraries.\n")
        except Exception as e:
            print(f"Error during installation: {e}")
            print("Please install them manually using: pip install pandas numpy scikit-learn matplotlib joblib")
            sys.exit(1)

# Run requirements check before other imports
check_and_install_requirements()

# Now it's safe to import the rest
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# ==========================================
# CONFIGURATION & PATHS
# ==========================================
# Ensuring files are saved in the script's directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_SAVE_PATH = os.path.join(BASE_DIR, 'best_model.pkl')
SCALER_SAVE_PATH = os.path.join(BASE_DIR, 'scaler.pkl')
VIZ_SAVE_PATH = os.path.join(BASE_DIR, 'model_comparison.png')

# The paths for datasets (discovered in your environment)
DATASET_PATHS = [
    r'c:\Users\harsh_2pgm3oe\OneDrive\Documents\Coding\All Docs\sonar dataset\sonar data.csv',
    r'c:\Users\harsh_2pgm3oe\OneDrive\Documents\Coding\All Docs\sanar dataset 2\sonar data.csv'
]

class SonarMLPipeline:
    def __init__(self, dataset_paths):
        self.dataset_paths = dataset_paths
        self.data = None
        self.X_train, self.X_test, self.y_train, self.y_test = [None] * 4
        self.results = {}
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()

    def load_and_merge(self):
        """Loads multiple datasets and concatenates them."""
        dfs = []
        for path in self.dataset_paths:
            try:
                if not os.path.exists(path):
                    print(f"Warning: Path not found: {path}")
                    continue
                # Sonar dataset typically doesn't have a header
                df = pd.read_csv(path, header=None)
                print(f"Loaded dataset from {path} (Rows: {len(df)})")
                dfs.append(df)
            except Exception as e:
                print(f"Error loading {path}: {e}")
        
        if not dfs:
            raise ValueError("No datasets were successfully loaded. Please check the paths in the script.")
        
        self.data = pd.concat(dfs, axis=0, ignore_index=True)
        print(f"Merged dataset total rows: {len(self.data)}")

    def preprocess(self):
        """Handles missing values, encoding, scaling, and splitting."""
        if self.data is None:
            raise ValueError("Data not loaded. Call load_and_merge() first.")

        # 1. Handle missing values (if any)
        self.data.dropna(inplace=True)

        # 2. Separate Features and Target
        X = self.data.iloc[:, :-1].values
        y = self.data.iloc[:, -1].values

        # 3. Encode labels (Rock/Mine -> 0/1)
        y = self.label_encoder.fit_transform(y)

        # 4. Split data (80/20)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        # 5. Scale features
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)
        print("Preprocessing completed (Scaled and Split).")

    def train_and_compare(self):
        """Trains 5 models and compares their accuracy score."""
        models = {
            "Logistic Regression": LogisticRegression(),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "SVM": SVC(probability=True),
            "KNN": KNeighborsClassifier(n_neighbors=5),
            "Gradient Boosting": GradientBoostingClassifier(random_state=42)
        }

        print("\n--- Model Training & Evaluation ---")
        for name, model in models.items():
            model.fit(self.X_train, self.y_train)
            y_pred = model.predict(self.X_test)
            acc = accuracy_score(self.y_test, y_pred)
            self.results[name] = acc
            print(f"{name:20}: Accuracy = {acc:.4f}")

        return models

    def plot_results(self):
        """Generates a bar chart of the results."""
        if not self.results:
            print("No results to plot.")
            return

        names = list(self.results.keys())
        accuracies = [self.results[n] for n in names]

        plt.figure(figsize=(10, 6))
        bars = plt.bar(names, accuracies, color='skyblue', edgecolor='navy')
        plt.ylim(0, 1.1)
        plt.ylabel('Accuracy Score')
        plt.title('Sonar ML Model Performance Comparison')
        
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, f"{yval:.2f}", ha='center', va='bottom')

        plt.tight_layout()
        plt.savefig(VIZ_SAVE_PATH)
        print(f"Visualization saved to {VIZ_SAVE_PATH}")

    def save_winner(self, models):
        """Identifies the best model and exports it, along with the scaler."""
        best_model_name = max(self.results, key=self.results.get)
        best_acc = self.results[best_model_name]
        print(f"\n🏆 Best Model: {best_model_name} with Accuracy = {best_acc:.4f}")
        
        best_model = models[best_model_name]
        joblib.dump(best_model, MODEL_SAVE_PATH)
        joblib.dump(self.scaler, SCALER_SAVE_PATH)
        print(f"Best model saved to {MODEL_SAVE_PATH}")
        print(f"Scaler saved to {SCALER_SAVE_PATH}")

def main():
    pipeline = SonarMLPipeline(DATASET_PATHS)
    
    try:
        pipeline.load_and_merge()
        pipeline.preprocess()
        models = pipeline.train_and_compare()
        pipeline.plot_results()
        pipeline.save_winner(models)
    except Exception as e:
        print(f"Critical error in pipeline: {e}")

if __name__ == "__main__":
    main()
