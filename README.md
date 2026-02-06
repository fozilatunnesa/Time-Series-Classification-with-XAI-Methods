# Time-Series-Classification-with-XAI-Methods
### 1. Introduction 
This work studies explainable artificial intelligence (XAI) methods for time series classification on two 
datasets from the UCR/UEA archive: a univariate dataset (FordA) and a multivariate dataset (NATOPS). 
For each dataset, we train an ante-hoc interpretable model and a black-box deep learning model. Post-hoc 
explanation methods are applied to interpret the predictions of the black-box models. We evaluate 
explanations both visually and quantitatively using faithfulness, stability, and sparsity metrics. The results 
highlight differences between univariate and multivariate explainability that is  how explanation methods 
behave in each case. 
### 2. Datasets 
#### 2.1 FordA (Univariate) 
The FordA dataset is a benchmark univariate time series classification dataset from the UCR/UEA Time 
Series Classification Archive. It is derived from automotive engine sensor data collected during diagnostic 
tests, where the objective is to distinguish between normal operating conditions and faulty or abnormal 
behavior based on vibration or sensor signals. The dataset consists of univariate time series, meaning that 
each sample contains a single sensor channel. The classification task is binary, with two classes that are 
commonly encoded as −1 and +1 in the original dataset. Every time series have a fixed length of 500-time 
steps, ensuring consistency across samples.
#### 2.2 NATOPS (Multivariate) 
The NATOPS dataset is a multivariate time series classification dataset from the UCR/UEA Time Series 
Classification Archive, derived from motion capture recordings of standardized Naval Air Training and 
Operating Procedures Standardization (NATOPS) hand and body gestures. The data consists of 
multivariate time series with 24 dimensions, corresponding to the x, y, and z coordinates of eight body 
locations, such as hand tips, wrists, elbows, and shoulders. The classification task is multiclass, with six 
distinct gesture classes representing different aircraft handling signals. The dataset is typically divided 
into 180 training samples and 180 testing samples, using an official and fixed split. Each time series has 
a fixed sequence length of 51-time steps, ensuring uniform temporal alignment across samples. Example 
gestures in the dataset include common naval signals such as brakes on, move ahead, turn left, turn right, 
and slow down. 
### 3. Preprocessing 
For both datasets, the original data is loaded using the sktime dataset loader and converted into NumPy 
arrays. 
- FordA: Data is reshaped into (n_samples, time_steps, 1) to match the input requirements of a 1D 
convolutional neural network. 
- NATOPS: Data is stored in (n_samples, time_steps, channels) format. Each sample is normalized 
using per-sample, per-channel z-normalization across time. This standardization improves training 
stability while avoiding train–test leakage. 
Labels are encoded into integer class indices suitable for machine learning models. 
### 4. Models 
#### 4.1 Ante-hoc (Interpretable) Models 
-  FordA: Catch22 features are extracted from each time series, and a Decision Tree and Logistic 
Regression classifier is trained. The limited tree depth ensures interpretability through explicit 
decision rules. 
-  NATOPS: MultiROCKET features are computed and fed into a RidgeClassifierCV. While 
ROCKET-based features are not directly human-interpretable, the final linear classifier allows 
inspection of feature importance and serves as a relatively transparent baseline. 
