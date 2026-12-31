# Diabetes Awareness and Risk Analysis Among College Students Using Data Science

## Project Overview

This mini-project explores diabetes awareness, lifestyle habits, and
selected diabetes-related risk factors among college students. A survey
was conducted using Google Forms, and the collected responses were
analyzed using Python-based data science techniques. The project
includes data cleaning, exploratory data analysis (EDA), statistical
analysis, awareness-score construction, and machine-learning
classification.

**Project:** Essentials of Data Science Practical -- Mini Project\
**Subject Code:** 23CS/MC/P452\
**Dataset:** Student survey responses collected through Google Forms\
**Dataset size:** 101 records and 26 attributes

> **Important:** This is an academic data-analysis project. Its
> predictions are not medical diagnoses and must not be used to make
> healthcare decisions.

## Problem Statement

Diabetes awareness and lifestyle-related risk factors are important
topics for young adults. This project examines students' knowledge of
diabetes, awareness of risk factors, and reported lifestyle habits. It
also demonstrates how data science and introductory machine-learning
methods can be used to explore patterns in survey data.

## Objectives

-   Study diabetes awareness among college students.
-   Explore lifestyle factors such as diet, physical activity, sleep,
    and stress.
-   Examine reported family history and diabetes-related responses.
-   Clean and prepare survey data for analysis.
-   Visualize patterns and summarize the dataset statistically.
-   Construct an awareness score from selected survey responses.
-   Compare machine-learning models for awareness-level and
    diabetes-response classification.
-   Demonstrate predictions for a sample student record.

## Dataset Description

The dataset was collected through a Google Forms questionnaire. It
contains **101 student responses** and **26 attributes**.

The attributes cover:

  -----------------------------------------------------------------------
  Category                            Examples of attributes
  ----------------------------------- -----------------------------------
  Demographics                        Age, Gender, Year_of_Study,
                                      Field_of_Study

  Dietary habits                      Sugary_Drinks, Sweets, Fast_Food,
                                      Fruits_Vegetables, Skip_Breakfast,
                                      Processed_Food

  Physical activity and lifestyle     Physical_Activity_Days,
                                      Activity_Type, Inactive_Hours,
                                      Sleep_Hours, Stress_Level

  Health-related information          Family_History, Blood_Sugar_Test,
                                      Diabetes_Diagnosis, Health_Checkup

  Diabetes awareness                  Diabetes_Knowledge, Risk_Factors,
                                      Activity_Awareness, Diet_Awareness,
                                      Young_Adult_Awareness,
                                      Future_Concern
  -----------------------------------------------------------------------

The timestamp field is removed during preprocessing.

**Privacy note:** Before making the repository public, check that
respondents gave permission for public sharing. Remove timestamps,
names, contact details, and individual-level health responses where
consent does not cover public release. If permission is uncertain,
publish only anonymized or aggregated results and do not upload the raw
response file.

## Technologies Used

-   Python
-   Jupyter Notebook
-   Pandas
-   NumPy
-   Matplotlib
-   Seaborn
-   Scikit-learn

## Project Workflow

1.  Collect survey responses using Google Forms.
2.  Load the CSV dataset into a Jupyter Notebook.
3.  Inspect the dataset structure, columns, data types, and missing
    values.
4.  Clean and preprocess the data.
5.  Perform exploratory data analysis using charts.
6.  Calculate descriptive statistics and correlations.
7.  Create an awareness score and awareness-level target.
8.  Train and evaluate classification models.
9.  Compare model performance.
10. Demonstrate predictions for a sample student record.

## Data Cleaning and Preprocessing

The notebook performs the following preparation steps:

-   Removes the timestamp column.
-   Removes leading and trailing spaces from text values.
-   Uses case-insensitive matching when processing categorical
    responses.
-   Converts selected categorical responses into numerical values.
-   Fills missing categorical values using the mode.
-   Fills missing values in numerically mapped fields using the median.
-   Checks for duplicate records; no duplicate rows were found in the
    inspected dataset.

Data preprocessing choices can affect model results. In particular, the
diabetes target-label handling described in the limitations section
should be reviewed before interpreting the diabetes classifier.

## Exploratory Data Analysis

The notebook explores survey responses using visualizations, including:

-   Diabetes diagnosis responses.
-   Sugary-drink consumption.
-   Family history of diabetes.
-   Fruit and vegetable consumption.
-   Physical activity.
-   Sleep duration.
-   Stress levels.
-   Diabetes diagnosis status compared with family history.

These charts help describe the responses and identify patterns within
this survey sample. They do not establish medical or causal
relationships.

## Statistical Analysis

Descriptive and relationship-based analysis includes:

-   Mean, median, and mode.
-   Minimum and maximum values.
-   Quartiles.
-   Variance and standard deviation.
-   Correlation analysis.

## Awareness Score and Classification

An awareness score is engineered from selected questionnaire responses:

-   Diabetes knowledge is scored from 0 to 4.
-   Risk-factor awareness is based on the number of recognized risk
    factors.
-   Physical-activity awareness, healthy-diet awareness, and awareness
    of diabetes among young adults use: Yes = 1, Not sure = 0.5, No = 0.
-   Future concern is converted to an ordered score from 0 to 4.

The median awareness score is used as the threshold to divide records
into **Lower Awareness** and **High Awareness** groups.

## Machine-Learning Models

The notebook compares three classification algorithms:

1.  **Logistic Regression**
2.  **Decision Tree**
3.  **K-Nearest Neighbors (KNN)**

The data is divided into training and testing sets using an 80:20
stratified split. StandardScaler is applied for Logistic Regression and
KNN.

### Evaluation Metrics

The models are evaluated using:

-   Accuracy
-   Precision
-   Recall
-   F1-score
-   Confusion matrix
-   Classification report

## Results

### Awareness-Level Classification

  Model                   Accuracy   Precision   Recall   F1-score
  --------------------- ---------- ----------- -------- ----------
  Logistic Regression        0.714       0.818    0.692      0.750
  Decision Tree              0.524       0.667    0.462      0.545
  KNN                        0.571       0.625    0.769      0.690

Logistic Regression achieved the highest accuracy and F1-score among the
three models for awareness-level classification in this experiment.

### Diabetes/Prediabetes-Response Classification

  Model                   Accuracy   Precision   Recall   F1-score
  --------------------- ---------- ----------- -------- ----------
  Logistic Regression        0.667       0.200    0.250      0.222
  Decision Tree              0.810       0.500    0.250      0.333
  KNN                        0.810       0.000    0.000      0.000

Decision Tree achieved the highest F1-score for this classification
task. Although Decision Tree and KNN both achieved 0.810 accuracy, KNN
had zero precision and recall, indicating that it did not correctly
identify positive cases in the test set. Accuracy alone is therefore not
sufficient to judge these models.

### Important Target-Label Limitation

The executed notebook maps recognized "Yes" responses to 1 and "No"
responses to 0, then fills remaining unmapped target values with 0. As a
result, responses such as "Not sure" and "Prefer not to say" are also
treated as negative in the final target. The resulting target contains
17 positive and 84 negative records.

This is a methodological limitation: an unknown or undisclosed response
should not automatically be interpreted as a confirmed negative. The
target-label preparation should be revised---ideally by treating these
responses as missing/unknown and excluding them from this classification
task, or by defining a justified alternative approach---before drawing
conclusions from the diabetes classifier.

The dataset is small, and the test set contains only 21 records,
including four positive cases. The reported metrics may therefore change
substantially with a different sample or split.

## Sample Student Prediction

The notebook includes a demonstration that supplies a sample student
profile to the trained models.

For the sample record shown in the notebook: - Awareness predictions
differ across the three models. - All three diabetes-response models
predict the negative class.

This is only a demonstration of model execution. It is not an assessment
of an individual's actual diabetes risk or health status.

## Key Findings

-   The survey provides a snapshot of diabetes awareness and reported
    lifestyle habits among the participating students.
-   The notebook explores diet, physical activity, sleep, stress, family
    history, and awareness responses.
-   Logistic Regression performed best for the awareness classification
    based on the reported accuracy and F1-score.
-   Decision Tree had the highest F1-score for the diabetes-response
    classification, but its recall was low.
-   The diabetes target-label treatment and small number of positive
    responses limit the reliability of the diabetes classification
    results.

## Limitations

-   The dataset contains only 101 responses and may not represent all
    college students.
-   Survey responses are self-reported and may contain reporting or
    response bias.
-   The small number of positive diabetes-related responses limits model
    learning and evaluation.
-   The notebook's executed target-label code treats unknown or
    undisclosed diagnosis responses as negative; this should be
    corrected before interpreting or reusing that model.
-   Model performance on one train-test split does not guarantee
    performance on new data.
-   The project is educational and is not intended for diagnosis,
    screening, or clinical decision-making.

## Future Scope

-   Collect a larger and more diverse dataset.
-   Review the questionnaire and improve response options where
    necessary.
-   Handle unknown and undisclosed diagnosis responses separately from
    confirmed negative responses.
-   Use cross-validation and additional evaluation methods.
-   Address class imbalance where appropriate.
-   Compare additional models and tune their parameters.
-   Present aggregate findings in a dashboard.
-   Obtain appropriate consent and apply strong privacy protections
    before sharing data.

## How to Run the Project

1.  Install Python and Jupyter Notebook.

2.  Install the required libraries:

    ``` bash
    pip install pandas numpy matplotlib seaborn scikit-learn jupyter
    ```

3.  Download or clone this repository.

4.  Place the dataset CSV file in the location expected by the notebook,
    or update the notebook's file path.

5.  Open the notebook:

    ``` bash
    jupyter notebook
    ```

6.  Open the diabetes project `.ipynb` file.

7.  Run the notebook cells in order.

**Note:** The dataset is not included in this README. If you choose to
publish it, ensure that public sharing is permitted and that the file is
properly anonymized.

## Conclusion

This mini-project demonstrates a complete introductory data science
workflow using a student survey: data preparation, visualization,
statistical analysis, feature engineering, and machine-learning
classification. The results offer an educational exploration of diabetes
awareness and reported lifestyle patterns. The small dataset and
target-label limitation mean that the model results should be
interpreted cautiously.

## Disclaimer

This project is for academic and educational purposes only. It does not
provide medical advice, diagnose diabetes, or replace consultation with
a qualified healthcare professional.
