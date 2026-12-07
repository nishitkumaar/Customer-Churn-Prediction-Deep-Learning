
# Deep Learning-Based Customer Churn Prediction and Retention Optimisation

## Project Overview

This project develops an end-to-end deep learning pipeline for predicting customer churn in the telecommunications industry. The model identifies customers at risk of leaving and supports proactive customer retention strategies.

The project uses Python, TensorFlow and Keras to develop, train, optimise and evaluate an Artificial Neural Network (ANN).

## Project Objectives

- Identify the key factors associated with customer churn.
- Perform exploratory data analysis and data preprocessing.
- Develop a deep neural network for binary classification.
- Evaluate 22 different experimental configurations.
- Optimise model architecture and classification threshold.
- Evaluate the final model on an unseen test dataset.
- Explain model predictions using SHAP and permutation importance.
- Develop data-driven customer retention recommendations.

## Dataset

Dataset: Iranian Churn Dataset

Source: UCI Machine Learning Repository

URL: https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset

Dataset characteristics:

- Original observations: 3,150
- Original predictive features: 13
- Target variable: Churn
- Missing values: 0
- Duplicate records removed: 300
- Cleaned observations: 2,850
- Training observations: 1,706
- Validation observations: 571
- Testing observations: 573

The dataset is automatically downloaded within the notebook.

## Technologies Used

- Python
- TensorFlow
- Keras
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- SHAP
- Joblib
- Jupyter Notebook
- Google Colab

## Machine Learning Pipeline

1. Dataset collection and loading
2. Data quality assessment
3. Data cleaning
4. Stratified group-based dataset splitting
5. Exploratory data analysis
6. Feature engineering and selection
7. Data preprocessing and scaling
8. Baseline neural network development
9. Experimental analysis
10. Hyperparameter optimisation
11. Decision threshold optimisation
12. Independent test assessment
13. Model explainability
14. Customer risk segmentation
15. Business recommendations

## Final Model Architecture

The selected model is Experiment E17, combining Tanh activation with a deep Artificial Neural Network.

| Parameter | Configuration |
|---|---|
| Input features | 16 |
| Hidden layers | 3 |
| Hidden layer neurons | 64, 32, 16 |
| Activation function | Tanh |
| Output activation | Sigmoid |
| Optimiser | Adam |
| Learning rate | 0.001 |
| Batch size | 32 |
| Loss function | Binary Cross-Entropy |
| Trainable parameters | 3,713 |
| Best epoch | 48 |
| Classification threshold | 0.4347 |

## Final Model Performance

The following results were obtained using the independent test dataset of 573 observations.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 94.94% |
| Balanced Accuracy | 90.13% |
| Precision | 85.71% |
| Recall | 82.98% |
| F1-Score | 84.32% |
| ROC-AUC | 0.9800 |
| Average Precision | 0.9325 |

### Confusion Matrix Results

- True Negatives: 466
- True Positives: 78
- False Positives: 13
- False Negatives: 16
- Correct Predictions: 544
- Incorrect Predictions: 29

## Experimental Analysis

A total of 22 neural network configurations were evaluated using different preprocessing methods, feature configurations, activation functions, network architectures, regularisation techniques, learning rates and class weights.

Experiment E17 achieved the highest validation Average Precision of 0.9471 among the main configurations and was selected as the final model.

## Model Explainability

Two complementary explainability techniques were implemented:

- Permutation Feature Importance
- SHAP (SHapley Additive exPlanations)

Frequency of use was identified as the most influential predictor by both techniques.

Other informative predictors included customer complaints, subscription length, call failures and seconds of use.

The Spearman rank correlation between the two explainability methods was 0.6364.

## Business Application

The trained model supports customer risk segmentation into three categories:

- High Risk: Priority retention intervention.
- Moderate Risk: Personalised engagement and service follow-up.
- Low Risk: Routine monitoring.

These categories demonstrate how predictive analytics can support targeted customer retention management.

## Repository Structure

    Customer-Churn-Prediction-Deep-Learning/
    |
    |-- Customer_Churn_Deep_Learning.ipynb
    |-- Customer_Churn_Final_Submission.ipynb
    |-- Customer_Churn_Final_Submission.html
    |-- Customer_Churn_Final_Pipeline.zip
    |-- requirements.txt
    |-- README.md

## Installation and Execution

### Step 1: Clone the repository

Copy the HTTPS repository URL from GitHub and execute:

    git clone YOUR_REPOSITORY_URL

### Step 2: Navigate to the project directory

    cd Customer-Churn-Prediction-Deep-Learning

### Step 3: Install required libraries

    pip install -r requirements.txt

### Step 4: Launch Jupyter Notebook

    jupyter notebook

### Step 5: Execute the notebook

Open Customer_Churn_Final_Submission.ipynb and execute all cells sequentially.

Alternatively, upload the notebook to Google Colab and select Runtime > Run all.

An internet connection is required for downloading the dataset.

## HTML Report

The exported academic notebook is available as:

    Customer_Churn_Final_Submission.html

It contains the Python implementation, academic discussion, experimental results, visualisations and final evaluation.

## Model Artefacts

The pipeline backup contains:

- Trained Keras neural network
- Fitted preprocessing pipeline
- Model configuration and classification threshold
- Experimental results
- Test predictions
- Model performance metrics
- SHAP and permutation importance results
- Customer risk segmentation
- Retention recommendations

## Limitations

- The dataset represents a single telecommunications context.
- External model validation remains necessary.
- Class imbalance may influence predictive performance.
- Prediction probability calibration has not been independently assessed.
- Feature importance does not establish causality.
- Retention intervention effectiveness requires commercial validation.

## Conclusion

The developed deep learning pipeline achieved 94.94% accuracy and 0.9325 Average Precision on an independent test dataset. The results demonstrate the potential of neural networks and explainable artificial intelligence to support proactive customer retention management.

## Academic Information

Assessment: Individual Project

Institution: Gisma University of Applied Sciences

Project Type: Deep Learning and Applied Machine Learning
