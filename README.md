# Network Intrusion Detection using Machine Learning

## Project Overview

This project presents a comparative study of Machine Learning algorithms for Network Intrusion Detection Systems (IDS) using the CICIDS2017 dataset.

The objective is to evaluate and compare the performance of different classification models in detecting malicious network traffic and distinguishing it from normal traffic.

The study includes:
- Data preprocessing and cleaning
- Exploratory Data Analysis (EDA)
- Statistical analysis and visualization
- Model training and evaluation
- Performance comparison between classifiers
- Scientific report written in LaTeX

---

## Dataset

Dataset used: CICIDS2017

Source:
https://www.unb.ca/cic/datasets/ids-2017.html

File used in this project:

- Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv

The dataset contains realistic network traffic including several types of cyber attacks such as:
- DDoS
- Port Scan
- Brute Force
- Botnet
- Web Attacks

---

## Machine Learning Models

The following algorithms were implemented and compared:

1. Logistic Regression
2. Decision Tree
3. Random Forest

---

## Evaluation Metrics

Model performance was evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

---

## Results

| Model | Accuracy | Precision | Recall | F1-Score |
|---------|----------|----------|----------|----------|
| Logistic Regression | 98.69% | 98.74% | 98.54% | 98.64% |
| Decision Tree | 99.87% | 99.89% | 99.84% | 99.86% |
| Random Forest | 99.87% | 99.89% | 99.84% | 99.86% |

### Best Performing Models

Decision Tree and Random Forest achieved the highest performance across all evaluation metrics.

---

## Technologies Used

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- LaTeX

---

## Project Structure

```text
├── data/
│   └── CICIDS2017.csv
│
├── notebooks/
│   └── intrusion_detection.ipynb
│
├── figures/
│   ├── Correlation_Matrix.png
│   ├── Boxplot.png
│   ├── Confusion_Matrix_Logistic_Regression.png
│   ├── Confusion_Matrix_Decision_Tree.png
│   └── Confusion_Matrix_Random_Forest.png
│
├── report/
│   └── Research_Paper.pdf
│
└── README.md
```

---

## Key Features

- Real-world cybersecurity dataset
- Multiple Machine Learning models
- Data preprocessing pipeline
- Statistical analysis and visualization
- Performance comparison
- Scientific research report

---

## Future Improvements

- Deep Learning models (CNN, LSTM)
- Real-time intrusion detection
- Feature selection techniques
- Hyperparameter optimization
- Testing on larger CICIDS2017 subsets


## Author

Houda Imarine

Master's Student in Artificial Intelligence
