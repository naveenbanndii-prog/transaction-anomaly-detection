"""
Transaction Anomaly Detection (basic version)
Install: pip install numpy pandas matplotlib scikit-learn
Run:     python transaction_anomaly_detection.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix

FEATURES = ["amount", "hour", "txn_last_24h", "distance_km"]


# 1. Create sample data (replace with pd.read_csv("your_file.csv") for real data)
def generate_data(n_normal=1900, n_fraud=100, seed=42):
    rng = np.random.default_rng(seed)

    normal = pd.DataFrame({
        "amount": rng.gamma(2.0, 800, n_normal),
        "hour": rng.normal(14, 3.5, n_normal).clip(0, 23).astype(int),
        "txn_last_24h": rng.poisson(3, n_normal),
        "distance_km": rng.exponential(8, n_normal),
        "is_anomaly": 0,
    })
    fraud = pd.DataFrame({
        "amount": rng.uniform(8000, 50000, n_fraud),
        "hour": rng.integers(0, 6, n_fraud),
        "txn_last_24h": rng.integers(8, 25, n_fraud),
        "distance_km": rng.uniform(100, 2000, n_fraud),
        "is_anomaly": 1,
    })

    df = pd.concat([normal, fraud]).sample(frac=1, random_state=seed)
    return df.reset_index(drop=True)


# 2. Train the model and predict
def detect_anomalies(df, contamination=0.05):
    model = IsolationForest(n_estimators=200, contamination=contamination,
                            random_state=42)
    df["predicted"] = (model.fit_predict(df[FEATURES]) == -1).astype(int)
    df["score"] = -model.score_samples(df[FEATURES])  # higher = more unusual
    return df, model


# 3. Evaluate (possible only because the sample data has true labels)
def evaluate(df):
    print("Confusion matrix:")
    print(confusion_matrix(df["is_anomaly"], df["predicted"]))
    print("\nClassification report:")
    print(classification_report(df["is_anomaly"], df["predicted"],
                                target_names=["Normal", "Anomaly"]))


# 4. Visualize
def plot_results(df):
    normal = df[df["predicted"] == 0]
    anomaly = df[df["predicted"] == 1]

    plt.figure(figsize=(9, 5))
    plt.scatter(normal["distance_km"], normal["amount"], s=10, label="Normal")
    plt.scatter(anomaly["distance_km"], anomaly["amount"], s=20, c="red",
                label="Anomaly")
    plt.xlabel("Distance from home (km)")
    plt.ylabel("Transaction amount")
    plt.title("Transaction Anomaly Detection")
    plt.legend()
    plt.tight_layout()
    plt.savefig("anomaly_plot.png")
    plt.show()


def main():
    df = generate_data()
    df, model = detect_anomalies(df)
    evaluate(df)

    print("Top 10 most suspicious transactions:")
    print(df.sort_values("score", ascending=False).head(10).round(2))

    df.to_csv("results.csv", index=False)

    # Check a new transaction
    new_txn = pd.DataFrame([[45000, 2, 15, 900]], columns=FEATURES)
    result = "ANOMALY" if model.predict(new_txn)[0] == -1 else "Normal"
    print(f"\nNew transaction result: {result}")

    plot_results(df)


if __name__ == "__main__":
    main()
