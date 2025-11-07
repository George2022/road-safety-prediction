# road-safety-prediction
Final Report (Same as Midterm Report with the addition of Linear Regression and Neural Networks)

Introduction/Background: Road safety is a critical issue worldwide, leading to loss of life, injuries, and economic costs. Predicting and preventing crashes can save lives and enhance safety. A study by K Santos, JP Dias, C Amado at the university of Lisbon,suggests that machine learning can improve crash severity prediction by leveraging road safety patterns and data. The goal of this project is to apply ML models to predict accident severity and identify accident-prone areas, which enhances road safety efforts.

Problem Definition: A predictive model capable of estimating crash risk at specific locations can provide valuable insights for drivers. By identifying high-risk areas in advance, appropriate measures such as traffic rerouting, infrastructure improvements, or real-time warnings can be implemented to reduce accident likelihood.

Data Preprocessing: Our Traffic Accidents Dataset [8], which contains detailed information on traffic accidents across various locations and time periods, was recently updated and used as the
source for our analysis. As planned, to avoid sparsity, we dropped all columns with more than 75% missing values. For the remaining features, we handled missing values using mode imputation for
categorical variables and mean imputation for numerical variables [1].

To avoid bias and redundancy, we removed irrelevant features such as unique identifiers (e.g., Accident_ID, Report_Number) and dropped duplicate records from the dataset. We also processed the time-based timestamp feature by converting it into cyclic representations using sine and cosine transformations. This allowed us to capture the periodicity of the hour of the accident, and followed our plan to convert time-based features to a cyclic format. While our proposal mentioned merging redundant features into a single metric, we implemented placeholder logic for this process by checking for the presence of potential redundant variables (featureA, featureB) and combining them when available. The reason we did this was because redundant features were not found in our dataset. Thus, we decided to implement this step as a preparatory measure.

Categorical variables were encoded using Label Encoding rather than one-hot encoding. This choice allowed us to maintain feature interpretability and avoid high-dimensionality, consistent with our plan to categorize features using a numerical scale [2]. We applied Min-Max Scaling to normalize the numerical features, ensuring consistent value ranges across features. As mentioned in our proposal, we used Min-Max Scaling in our implementation to simplify the transformation pipeline and preserve the interpretability of the scaled values.

For dimensionality reduction, we applied Principal Component Analysis (PCA) to the processed dataset. We retained enough components to explain at least 95% of the total variance, reducing feature redundancy while still preserving the most informative aspects of the data [3]. Finally, the target variable severity, if present, was separated before preprocessing and re-attached after PCA transformation. The fully cleaned and transformed dataset was then saved as a CSV file for use in subsequent modeling tasks.

Implemented Solution and Data Processing: We implemented a data preprocessing pipeline and applied a Random Forest Regressor model to predict crash severity in traffic accidents. The Random Forest Regressor model was made because it is well-suited for handling the complex, non-linear relationships in traffic accident data. Random Forests are robust to overfitting and can manage both numerical and categorical data efficiently. The target variable (Y) for our model was the datasetʼs column tracking injury vs. non-injury crashes, as we believed this to be a crucial indicator of accident severity. Predicting whether an accident results in injury can provide valuable insights for improving road safety measures. This aligns with the projectʼs goal of not only predicting crash severity but also identifying which features are most influential in determining accident risk. Moreover, Random Forest handles missing data well, which is important given the nature of the dataset, where some features had missing values that were imputed.

Results and Discussion:

Random Forest Model Analysis:
![image](https://github.gatech.edu/cwyatt34/road-safety-prediction/assets/77628/f2f9ac23-7568-4d87-b8d4-9079dcb5c43e)
Running the Random Forest algorithm yielded a Mean Squared Error of 0.0007 and an R2 score of 0.9876. Our goal for MSE was less than or equal to 0.05, which would indicate that our model has high predictive accuracy, and a goal of greater than or equal to 0.75 and ideally close to 1 for the R2 metric, which would indicate a good fit of the model to the data. Based on our goals, Random Forest performed the best among all of our models. Our MSE score of 0.0007 and R2 value of 0.9876 is likely attributed to our data preprocessing techniques. We handled missing data values with mean and mode imputation and by dropping rows with missing target values to avoid skewing the model's training and predictions Additionally, our selection of Random Forest, a regression algorithm, is most appropriate for data with non-linear relationships and is best for identifying influential factors contributing to crashes, leading to more accurate predictions, a lower MSE, and a higher R2 value.

To further decrease our MSE score moving forward, we aim to directly address outliers by identifying them and imputing them with the mean. Although our R2 value is within our goal, we have to be cautious of potential overfitting, typically associated with a very high R2 score. Our model could have learned the training data too well and thus will likely perform poorly on new unseen data, leading to inaccurate subsequent predictions. We aim to address this through data augmentation, where we will artificially create new samples from the existing data to provide the model with more diverse data to train on.

Linear Regression Model Analysis:


<img width="618" alt="Screenshot 2025-04-11 at 5 46 45 PM" src="https://github.gatech.edu/cwyatt34/road-safety-prediction/assets/76426/e6353079-d869-4eab-9765-42f9a56e9f09">

Running the Linear Regression algorithm resulted in a mean squared error (MSE) of 0.0604 and an R² score of -0.0003. The MSE exceeds our target threshold of 0.05 and is higher than that of the Random Forest model, indicating lower predictive accuracy. Additionally, the negative R² score suggests that the model performs worse than a simple mean-based prediction and fails to explain the variance in the data. Given our goals, this model did not perform well. Linear Regression is best used when it is assumed that there is a linear relationship between a continuous dependent variable and one or more independent variables, which may not hold true for our dataset. As a result, underfitting occurs where the model is likely too simplistic to capture the underlying patterns, leading to poor performance across both evaluation metrics and being unable to generalize well. We aim to address this by using a more appropriate model for our dataset. Another change we would make for the future is how we represent/pass in the data for the linear regression model. It would be better to have some square root features for the linear regression model, so it does not over predict on low data points, and under predict on high data points. 

Neural Network Model Analysis:

<img width="622" alt="Screenshot 2025-04-11 at 5 42 41 PM" src="https://github.gatech.edu/cwyatt34/road-safety-prediction/assets/76426/be18b0ff-b58e-47d0-8541-da1beaa69d3f">


Running the Neural Networks algorithm yielded a mean squared error (MSE) of 0.0018 and an R² score of 0.9704. These values are within our target thresholds, an MSE less than or equal to 0.05 and an R² score greater than or equal to 0.75, indicating that the model achieved high predictive accuracy and a strong fit to the data. Based on these results, Neural Networks is a highly suitable model for our dataset, but Random Forest proves to be slightly better. Neural Network’s ability to model complex, non-linear relationships allowed it to uncover patterns that simpler models may have missed. Besides our effective data preprocessing techniques and how we handled missing data, the strong performance of this model is a result of Neural Networks ability to learn and adapt to new data making it more robust to overfitting. Similar to Random Forest, to improve the MSE score we can address outliers by identifying them and imputing them with the mean. Additionally, we can experiment with different learning rates, specifically by decreasing the current rate from 0.001 to 0.0005, which may help the model stabilize and more efficiently minimize loss, decreasing the MSE. 

Model: Random Forest, Mean Squared Error (MSE): 0.0007, R2 Score: 0.9876, Model Performance: Performed within the target threshold


Model: Linear Regression, Mean Squared Error (MSE): 0.0604, R2 Score: -0.0003, Model Performance: Did not perform within a model threshold

Model: Neural Networks, Mean Squared Error (MSE): 0.0018, R2 Score: 0.9704, Model Performance: Performed within the target threshold

[GanttChart - ML.xlsx](https://github.gatech.edu/cwyatt34/road-safety-prediction/files/2121/GanttChart.-.ML.xlsx)

Contribution Table:
| Name  | Proposal Contributions |
| ------------- | ------------- |
| Introduction/background  | George |
| Problem definition  | CJ  |
| Data Processing | Ruth  |
| Method 1 (Random Forest) | CJ |
| Method 2 (Linear Regression) | George |
| Method 3 (Neural Networks) | Ruth |
| Results and discussions  | Natalie & Arianne |
| Gantt Chart/Contribution Table  | CJ  |
| GitHub Rep & Pages  | CJ  |

Relevant directories:

/datasets/: Conatins our crash data

/datasets/cleaned_traffic_accidents(in).csv/: clean data set returned from preprocessing

/data_preprocessing.py: code to clean our dataset

/m1-regression.py: code to train our model using RandomForest

/linear_regression_model.py: code to train our model using Linear Regression

/m1_neural_networks.py: code to train our model using Neural Networks

/midtermresults.png: visualization of our RandomForest results



# road-safety-prediction
Spring '25 Machine Learning Project Proposal

Video Link: https://youtu.be/oHk-9q405tM

Road safety is a critical issue worldwide, leading to loss of life, injuries, and economic costs. Predicting and preventing crashes can save lives and enhance safety. A study by K Santos, JP Dias, C Amado at the university of Lisbon,suggests that machine learning can improve crash severity prediction by leveraging road safety patterns and data. The goal of this project is to apply ML models to predict accident severity and identify accident-prone areas, which enhances road safety efforts.

 A predictive model capable of estimating crash risk at specific locations can provide valuable insights for drivers. By identifying high-risk areas in advance, appropriate measures such as traffic rerouting, infrastructure improvements, or real-time warnings can be implemented to reduce accident likelihood.

Our Traffic Accidents Dataset [8] contains detailed information on traffic accidents across various locations and time periods, recently updated a month ago. 
To avoid sparsity, we will drop columns with over 75% missing values. For other columns, we will use mode imputation for categorical variables and mean or median imputation for numerical features.[1] We would also drop irrelevant features and duplicate records to avoid bias and redundancy in the training data.

We will convert the time-based features into cyclic representations using sine and cosine transformations to capture periodicity. To simplify severity prediction, we will merge redundant features into a single metric. We will categorize features using binary representation or a numerical scale, and use label encoding to maintain interpretability and avoid high-dimensionality from one-hot encoding.[2] We would implement Min-Max Scaling to the numerical features for consistent ranges, and standardize continuous variables to enhance model convergence and training stability. 

Principal Component Analysis will be used to reduce redundancy while preserving maximum variance. With PCA, we could retain enough principal components to be able to explain at least 95% of the variance in the dataset.[3]



We will use Supervised Learning Methods to predict and identify accident prone areas that require additional road safety measures.The algorithm will train on labeled data and predict based on the relationships that exist in the historical traffic data.

Given the nature of our problem, a hybrid regression-classification model is ideal. Regression will provide a continuous numerical "score" to identify accident-prone areas. Classification will categorize areas as high or low risk, which prioritizes areas that require safety interventions.[4]

To build an effective model, we will implement various machine learning algorithms. Random Forest is effective for crash prediction because it identifies the most influential factors contributing to crashes, and handles missing data effectively. [5] Neural Networks will be used to capture non-linear relationships and detect correlations between factors in the crash data. By combining these models, we ensure an accurate and interpretable crash prediction system that aids in proactive traffic safety interventions. [7]




We will evaluate our model using three quantitative metrics. Mean Squared Error will be used to ensure our regression model’s predictions are close to actual crash probabilities. F1-score will be used to balance and minimize false positive and negative classifications of high-risk crash sites. PR-AUC will assess the model’s success given an imbalanced dataset. Our goal is a F1-score and PR-AUC score above 0.7 and an MSE score below 0.05; this will ensure our model outputs accurate and balanced predictions [6]. Ethical considerations include addressing biased datasets caused by areas where crashes are underreported and imbalanced datasets. To mitigate this, we will use diverse data and extensive data cleaning to train our model. We expect our model to provide an accurate prediction of risk based on historical data, leading to improved road infrastructure.

References:

[1] X. Chen, H. Chen, S. Nan, X. Kong, H. Duan, and H. Zhu, “Dealing With Missing, Imbalanced, and Sparse Features During the Development of a Prediction Model for Sudden Death Using Emergency Medicine Data: Machine Learning Approach,” JMIR Medical Informatics, vol. 11, p. e38590, Jan. 2023, doi: https://doi.org/10.2196/38590

[2] P. Yadav, “Label Encoding vs. One-Hot Encoding: Making Sense of Categorical Data,” 𝐀𝐈 𝐦𝐨𝐧𝐤𝐬.𝐢𝐨, Oct. 24, 2023. Available: https://medium.com/aimonks/label-encoding-vs-one-hot-encoding-making-sense-of-categorical-data-1181914501f3

[3] P. Kashyap, “Understanding Principal Component Analysis (PCA) - Piyush Kashyap - Medium,” Medium, Dec. 05, 2024. Available: https://medium.com/@piyushkashyap045/understanding-principal-component-analysis-pca-e73c7810bbab. [Accessed: Feb. 15, 2025]

[4] S. Bansal, “Supervised and Unsupervised learning,” GeeksforGeeks, Apr. 17, 2019. https://www.geeksforgeeks.org/supervised-unsupervised-learning/

[5] AnalytixLabs, “Random Forest Regression — How it Helps in Predictive Analytics?,” Medium, Dec. 26, 2023. https://medium.com/@byanalytixlabs/random-forest-regression-how-it-helps-in-predictive-analytics-01c31897c1d4

[6] DeepChecks, “F1 Score, Accuracy, ROC AUC, and PR AUC Metrics for Models,” DeepChecks, Jun. 13, 2024. https://www.deepchecks.com/f1-score-accuracy-roc-auc-and-pr-auc-metrics-for-models/.

[7]“How are neural networks improving Machine Learning models?,” Linkedin.com, 2024. https://www.linkedin.com/advice/3/how-neural-networks-improving-machine-learning-jmzpe
 (accessed Feb. 17, 2025).

[8] [Oktay Ördekçi, “Traffic Accidents,” Kaggle.com, 2025, doi: https://doi.org/10524793/90a78e7f713bc4614c4b9bfddebf674b. Available: https://www.kaggle.com/datasets/oktayrdeki/traffic-accidents

[9] Santos, Kenny, et al. “A Literature Review of Machine Learning Algorithms for Crash Injury Severity Prediction.” Journal of Safety Research, vol. 80, Dec. 2021, https://doi.org/10.1016/j.jsr.2021.12.007

[GanttChart - ML.xlsx](https://github.gatech.edu/cwyatt34/road-safety-prediction/files/2121/GanttChart.-.ML.xlsx)

Contribution Table:
| Name  | Proposal Contributions |
| ------------- | ------------- |
| Introduction/background  | George |
| Problem definition  | CJ  |
| Methods (data processing methods)  | Ruth  |
| Methods (ML algos/models)  | Arianne  |
| Results and discussions  | Natalie  |
| References  | All  |
| Gantt Chart/Contribution Table  | CJ  |
| GitHub Rep & Pages  | CJ  |

