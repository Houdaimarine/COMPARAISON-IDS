
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression

from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report


# LOAD DATASET


df = pd.read_csv(
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"
)


# DISPLAY DATA


print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)



df = df.sample(n=10000, random_state=42)




# CLEAN DATA


df.columns = df.columns.str.strip()

df.replace([np.inf, -np.inf], np.nan, inplace=True)

df.dropna(inplace=True)



# DATASET INFORMATION


print("\nDataset information:")
print(df.info())


# MISSING VALUES GRAPH


plt.figure(figsize=(12,6))

sns.heatmap(df.isnull(), cbar=False)

plt.title("Missing Values Heatmap")
plt.savefig("missing-values.png", dpi=300)
plt.show()


# TARGET DISTRIBUTION


plt.figure(figsize=(7,5))

sns.countplot(x='Label', data=df)

plt.title("Distribution of Classes")

plt.xticks(rotation=45)
plt.savefig("nDistribution-of-Classes.png", dpi=300)
plt.show()


# ENCODE CATEGORICAL COLUMNS


encoder = LabelEncoder()

for column in df.select_dtypes(include='object').columns:

    df[column] = encoder.fit_transform(df[column])

print("\nEncoding completed!")


# CORRELATION MATRIX


plt.figure(figsize=(15,10))

correlation_matrix = df.corr()

sns.heatmap(
    correlation_matrix,
    cmap='coolwarm'
)

plt.title("Correlation Matrix")
plt.savefig("Correlation-Matrix.png", dpi=300)
plt.show()


# BOXPLOT

selected_columns = df.columns[:5]

plt.figure(figsize=(12,6))

df[selected_columns].boxplot()

plt.title("Boxplot of Features")

plt.xticks(rotation=45)
plt.savefig("boxplot-of-features.png", dpi=300)
plt.show()


# HISTOGRAMS


df[selected_columns].hist(
    figsize=(12,8)
)

plt.suptitle("Histograms of Features")
plt.savefig("histograme-of-features.png", dpi=300)
plt.show()


# FEATURES AND TARGET


target_column = "Label"

X = df.drop(target_column, axis=1)

y = df[target_column]

# NORMALIZATION

scaler = StandardScaler()

X = scaler.fit_transform(X)

# TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.2,

    random_state=42

)

# MACHINE LEARNING MODELS

models = {

    "Logistic Regression":
        LogisticRegression(max_iter=1000),

    "Decision Tree":
        DecisionTreeClassifier(),

    "Random Forest":
        RandomForestClassifier(n_estimators=50)

}

# TRAINING AND EVALUATION


results = []

for name, model in models.items():

    print("MODEL :", name)

    # TRAIN MODEL

    model.fit(X_train, y_train)

    # PREDICTION

    y_pred = model.predict(X_test)


    # METRICS
    

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average='weighted'
    )

    recall = recall_score(
        y_test,
        y_pred,
        average='weighted'
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average='weighted'
    )

    # SAVE RESULTS

    results.append([
        name,
        accuracy,
        precision,
        recall,
        f1
    ])

    
    # PRINT RESULTS
    

    print("Accuracy :", accuracy)

    print("Precision :", precision)

    print("Recall :", recall)

    print("F1-score :", f1)

    print("\nClassification Report:")

    print(classification_report(y_test, y_pred))

    
    # CONFUSION MATRIX


    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6,4))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues'
    )

    plt.title(f"Confusion Matrix - {name}")

    plt.xlabel("Predicted")

    plt.ylabel("Actual")
    plt.savefig(f"Confusion_Matrix_{name}.png", dpi=300, bbox_inches='tight')
    plt.show()


results_df = pd.DataFrame(

    results,

    columns=[
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score"
    ]
)

print("FINAL RESULTS")

print(results_df)

# BAR CHART


results_df.set_index("Model")[[
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score"
]].plot(
    kind='bar',
    figsize=(10,6)
)

plt.title("Comparison of Machine Learning Models")

plt.ylabel("Score")

plt.xticks(rotation=10)
plt.savefig("Comparaison-of-ml-models.png", dpi=300)
plt.show()


# LINE CHART


plt.figure(figsize=(10,6))

for metric in ["Accuracy", "Precision", "Recall", "F1-score"]:

    plt.plot(
        results_df["Model"],
        results_df[metric],
        marker='o',
        label=metric
    )

plt.title("Performance Metrics Comparison")

plt.xlabel("Models")

plt.ylabel("Score")

plt.legend()

plt.grid(True)
plt.savefig("performance-matrice-comparaison.png", dpi=300)
plt.show()


# PIE CHART OF BEST MODEL


best_accuracy = results_df["Accuracy"].max()

others = 1 - best_accuracy

plt.figure(figsize=(6,6))

plt.pie(
    [best_accuracy, others],
    labels=["Best Accuracy", "Remaining Error"],
    autopct='%1.1f%%'
)

plt.title("Best Model Accuracy")
plt.savefig("best-model-accuracy.png", dpi=300)
plt.show()

# SAVE RESULTS

results_df.to_csv(
    "results.csv",
    index=False
)

# BEST MODEL

best_model = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

print("BEST MODEL")

print(best_model.head(1))
