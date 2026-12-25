# House Price Prediction — Exploratory Data Analysis & Learning Journal

**Project stage:** Week 1 EDA and initial feature experiments  
**Dataset:** Kaggle House Prices — Advanced Regression Techniques (Ames, Iowa)  
**Target variable:** `SalePrice`

## 1. Project Overview

This is my first end-to-end exploration of a real-world machine-learning regression problem. The goal is to understand which characteristics of a house are associated with its sale price, prepare the data carefully, and gradually build a model that can estimate house prices.

I did not want to jump directly into model training. I first explored the dataset, checked its structure, investigated missing values, studied the target variable, and examined relationships between house features and sale price. I also tried a few engineered features and evaluated them with an initial Linear Regression experiment.

This README records not only the results, but also the questions, experiments, limitations, and lessons from the process.

## 2. Dataset Information

The original Kaggle training dataset contains **1,460 rows and 81 columns**.

| Item | Details |
|---|---:|
| Rows | 1,460 |
| Original columns | 81 |
| Integer columns | 35 |
| Float columns | 3 |
| Object/categorical columns | 43 |
| Target variable | `SalePrice` |

`Id` is an identifier. `SalePrice` is the target that the model will learn to predict. The remaining columns describe different characteristics of the houses.

### Why data types matter

Numerical columns represent quantities or scores, while object columns commonly contain categories or labels. Identifying these types early helps determine which columns may need numerical cleaning, categorical encoding, or special treatment before modelling.

## 3. Missing Values Analysis

The dataset contains **7,829 missing cells** out of **118,260 total cells**, which is **6.62%** of all cells.

- 19 columns contain missing values.
- 62 columns have no missing values.

| Column | Missing values |
|---|---:|
| PoolQC | 1,453 |
| MiscFeature | 1,406 |
| Alley | 1,369 |
| Fence | 1,179 |
| MasVnrType | 872 |
| FireplaceQu | 690 |
| LotFrontage | 259 |
| GarageType | 81 |
| GarageYrBlt | 81 |
| GarageFinish | 81 |
| GarageQual | 81 |
| GarageCond | 81 |
| BsmtExposure | 38 |
| BsmtFinType2 | 38 |
| BsmtQual | 37 |
| BsmtCond | 37 |
| BsmtFinType1 | 37 |
| MasVnrArea | 8 |
| Electrical | 1 |

### What I learned

A missing value does not always mean that information was simply not recorded. For example, a blank in `PoolQC` may mean that the house does not have a pool. Similarly, missing garage-related values may indicate that a house has no garage.

This means that filling every missing value with a mean or median would be an unsafe shortcut. The meaning of missing data should be checked feature by feature.

**Current decision:** Missing values have been identified and counted. A final imputation strategy has not yet been applied.

## 4. Understanding the Target Variable: `SalePrice`

`SalePrice` is the value that the model is intended to predict.

| Statistic | Value |
|---|---:|
| Count | 1,460 |
| Mean | 180,921.20 |
| Median | 163,000 |
| Standard deviation | 79,442.50 |
| Minimum | 34,900 |
| 25th percentile (Q1) | 129,975 |
| 75th percentile (Q3) | 214,000 |
| Maximum | 755,000 |
| Skewness | 1.8829 |

The mean is higher than the median, and the positive skewness indicates a **right-skewed distribution**. In simple terms, many houses are concentrated in the lower-to-middle price ranges, while a smaller number of expensive houses extend the distribution towards higher values.

The standard deviation also indicates considerable variation in house prices.

### SalePrice visualisation

![Right-skewed distribution of SalePrice](images/saleprice_distribution.png)

The histogram above is the output from my Google Colab notebook (`house-price-week1.ipynb`), plotted with `plt.hist(df["SalePrice"], bins=30, edgecolor="black")` on all **1,460** `SalePrice` observations. Most houses are concentrated around the lower-to-middle price ranges, while a smaller number of expensive houses extend the distribution towards the right. The calculated skewness is **+1.8829**, confirming a positively (right) skewed distribution.

### IQR-based outlier check

- Q1 = 129,975
- Q3 = 214,000
- IQR = Q3 − Q1 = 84,025
- Lower bound = Q1 − 1.5 × IQR = 3,937.5
- Upper bound = Q3 + 1.5 × IQR = 340,037.5

The maximum sale price, 755,000, is above the upper IQR bound. This flags a potential high-price outlier for further inspection. It does not automatically mean that the record is incorrect or should be deleted. No outlier was removed during this analysis.

## 5. Correlation Analysis with `SalePrice`

Correlation measures the strength and direction of a linear relationship between two numerical variables. A value close to +1 indicates a strong positive linear association; a value close to −1 indicates a strong negative association; and a value near 0 indicates a weak linear association.

The five strongest numerical correlations with `SalePrice` are:

| Feature | Correlation |
|---|---:|
| OverallQual | 0.790982 |
| GrLivArea | 0.708624 |
| GarageCars | 0.640409 |
| GarageArea | 0.623431 |
| TotalBsmtSF | 0.613581 |

![Top five correlations with SalePrice](images/top5_saleprice_correlations.png)

The graph above is the output from my Google Colab notebook. The exact correlations are: `OverallQual` = 0.790982, `GrLivArea` = 0.708624, `GarageCars` = 0.640409, `GarageArea` = 0.623431, and `TotalBsmtSF` = 0.613581.

### Interpretation

1. `OverallQual` has the strongest correlation among the numerical features examined. Overall material and finish quality appears strongly associated with sale price.
2. `GrLivArea`, the above-ground living area, also has a strong positive relationship with price.
3. `GarageCars` and `GarageArea` both show positive associations, suggesting that garage capacity and size may carry useful information.
4. `TotalBsmtSF`, the total basement area, is also positively associated with sale price.

**Important:** Correlation does not prove causation. A high correlation also does not guarantee that a feature will improve validation performance.

## 6. Comparing the Most Expensive and Cheapest Houses

To make the relationships more concrete, I compared the ten highest-priced and ten lowest-priced houses using selected columns.

### Top 10 expensive houses

| Index | SalePrice | OverallQual | GrLivArea | GarageCars | TotalBsmtSF | YearBuilt |
|---:|---:|---:|---:|---:|---:|---:|
| 691 | 755000 | 10 | 4316 | 3 | 2444 | 1994 |
| 1182 | 745000 | 10 | 4476 | 3 | 2396 | 1996 |
| 1169 | 625000 | 10 | 3627 | 3 | 1930 | 1995 |
| 898 | 611657 | 9 | 2364 | 3 | 2330 | 2009 |
| 803 | 582933 | 9 | 2822 | 3 | 1734 | 2008 |
| 1046 | 556581 | 9 | 2868 | 3 | 1992 | 2005 |
| 440 | 555000 | 10 | 2402 | 3 | 3094 | 2008 |
| 769 | 538000 | 8 | 3279 | 3 | 1650 | 2003 |
| 178 | 501837 | 9 | 2234 | 3 | 2216 | 2008 |
| 798 | 485000 | 9 | 3140 | 3 | 1926 | 2008 |

### Bottom 10 cheapest houses

| Index | SalePrice | OverallQual | GrLivArea | GarageCars | TotalBsmtSF | YearBuilt |
|---:|---:|---:|---:|---:|---:|---:|
| 495 | 34900 | 4 | 720 | 0 | 720 | 1920 |
| 916 | 35311 | 2 | 480 | 1 | 480 | 1949 |
| 968 | 37900 | 3 | 968 | 0 | 600 | 1910 |
| 533 | 39300 | 1 | 334 | 0 | 0 | 1946 |
| 30 | 40000 | 4 | 1317 | 1 | 649 | 1920 |
| 710 | 52000 | 3 | 729 | 0 | 270 | 1935 |
| 1337 | 52500 | 4 | 693 | 0 | 693 | 1941 |
| 705 | 55000 | 4 | 1092 | 0 | 0 | 1930 |
| 1325 | 55000 | 4 | 796 | 0 | 796 | 1922 |
| 812 | 55993 | 5 | 1044 | 2 | 540 | 1952 |

### Observations

- The expensive group generally has higher `OverallQual` scores and larger living areas.
- All ten houses in the expensive group have `GarageCars = 3`.
- Several of the cheapest houses have no garage (`GarageCars = 0`).
- The expensive examples are generally newer than the cheapest examples, although age alone cannot explain the price difference.

These are observations from a small set of extreme examples, not proof that the same pattern applies to every house.

## 7. Comparing the Top 10% and Bottom 10%

I also compared broader groups rather than relying only on ten extreme records. Each group contains 146 houses.

| Feature | Top 10% average | Bottom 10% average |
|---|---:|---:|
| SalePrice | 357,009 | 85,936 |
| OverallQual | 8.34 | 4.47 |
| GrLivArea | 2,268 | 1,039 |
| GarageCars | 2.74 | 0.95 |
| TotalBsmtSF | 1,634 | 622 |
| YearBuilt | 1996 | 1940 |

### Observations

- The average sale price of the top group is about 4.15 times that of the bottom group.
- The top group has more than twice the average above-ground living area.
- Average basement area is considerably higher in the top group.
- The average construction year differs by about 56 years.

This broader comparison supports the earlier observation that quality, living area, garage capacity, basement area, and construction year are worth investigating.

## 8. Relationships Between Input Features

I checked selected feature-to-feature correlations to understand whether some variables may contain overlapping information.

| Feature pair | Correlation |
|---|---:|
| GarageCars – GarageArea | 0.882475 |
| GrLivArea – TotRmsAbvGrd | 0.825489 |
| TotalBsmtSF – 1stFlrSF | 0.819530 |
| YearBuilt – YearRemodAdd | 0.592855 |

For example, `GarageCars` and `GarageArea` are strongly correlated. This is reasonable because a larger garage often has room for more cars.

Strong correlation between input features can create **multicollinearity** in some models. This means multiple inputs may carry overlapping information. It does not automatically mean one feature must be removed; the effect should be evaluated in the context of the model and validation results.

## 9. Basement Area Investigation

The relevant basement columns are:

- `BsmtFinSF1`: finished basement area of type 1.
- `BsmtFinSF2`: finished basement area of type 2.
- `BsmtUnfSF`: unfinished basement area.
- `TotalBsmtSF`: total basement area.

The relationship is:

`TotalBsmtSF = BsmtFinSF1 + BsmtFinSF2 + BsmtUnfSF`

For a separate experiment, I defined:

`TotalFinishedBasement = BsmtFinSF1 + BsmtFinSF2`

This engineered feature intentionally excludes unfinished basement area. It should not be confused with `TotalBsmtSF`, which includes all three components.

The correlation of `TotalFinishedBasement` with `SalePrice` was approximately **0.366327**. This is a positive but more moderate association than the correlation observed for total basement area.

## 10. Feature Engineering: `TotalUsableArea`

Feature engineering means creating a new variable from existing columns when the combination may represent a useful concept for the model.

I experimented with:

`TotalUsableArea = GrLivArea + TotalFinishedBasement + GarageArea`

The idea was to combine above-ground living area, finished basement area, and garage area into one approximate measure of usable/covered space.

| Feature | Correlation with SalePrice |
|---|---:|
| GrLivArea | 0.708624 |
| TotalFinishedBasement | 0.366327 |
| GarageArea | 0.623431 |
| TotalUsableArea | approximately 0.7562 |

The engineered feature had a higher correlation with `SalePrice` than `GrLivArea` alone. However, correlation by itself is not enough to decide whether the feature is useful.

I also examined correlations among the components:

| Feature pair | Correlation |
|---|---:|
| GrLivArea – GarageArea | 0.468997 |
| GrLivArea – TotalFinishedBasement | approximately 0.1962 |
| TotalFinishedBasement – GarageArea | approximately 0.2783 |
| TotalUsableArea – GrLivArea | 0.799687 |

The components are not all strongly correlated with one another, while the combined feature is strongly correlated with `GrLivArea`. This is expected in part because `GrLivArea` is itself included in the sum.

### Learning from this experiment

A combined feature can show a stronger relationship with the target, but it may also duplicate information already present in its components. I therefore tested it with a model rather than assuming that a higher correlation must lead to better predictions.

## 11. Garage Feature Investigation

I compared two garage-related variables:

- `GarageCars`: garage capacity, measured by the number of cars.
- `GarageArea`: garage size, measured by area.

Their correlation is **0.882475**, showing a strong positive relationship.

Their correlations with `SalePrice` are:

| Feature | Correlation with SalePrice |
|---|---:|
| GarageCars | 0.640409 |
| GarageArea | 0.623431 |

I then experimented with:

`GarageSpacePerCar = GarageArea / GarageCars`

For houses with `GarageCars = 0`, the division is undefined, so those cases were represented as missing (`NaN`) rather than dividing by zero.

| Statistic | GarageSpacePerCar |
|---|---:|
| Count | 1,379 |
| Mean | 272.027 |
| Standard deviation | 63.898 |
| Minimum | 120 |
| 25% | 234 |
| Median | 264 |
| 75% | 294 |
| Maximum | 924 |

The correlation between `GarageSpacePerCar` and `SalePrice` was approximately **−0.014**, which is very close to zero. This experiment did not show a meaningful linear relationship with the target.

### Data-handling lesson

During experimentation, I initially added `GarageSpacePerCar` directly to my original DataFrame. I recognised that this changes the original dataset and makes it harder to distinguish source columns from engineered columns. The cleaner workflow is to preserve the original DataFrame and create a separate copy for experiments, for example `df_exp = df.copy()`.

## 12. Original Dataset and Experimental Dataset

The original Kaggle training file contains **1,460 rows and 81 columns**. Engineered features should be added to a separate experimental copy, not silently mixed into the original source DataFrame.

The three engineered columns discussed in these experiments are:

1. `TotalFinishedBasement`
2. `TotalUsableArea`
3. `GarageSpacePerCar`

If all three are added once to a clean copy of the original dataset, the expected experimental shape is **1,460 × 84**. This is an expected shape based on the three added columns; the notebook should be used to verify the actual runtime shape and ensure that no column was added twice.

## 13. Initial Linear Regression Experiments

I tested whether `TotalUsableArea` improved a simple Linear Regression model. The experiments used an 80:20 train-validation split with `random_state=42`.

| Experiment | Feature setup | Validation RMSE |
|---|---|---:|
| A | Original three-feature baseline | 48,062.28 |
| B | Original three features + TotalUsableArea | 48,062.28 |
| C | TotalUsableArea alone | 51,289.59 |

The split corresponds to 1,168 training rows and 292 validation rows.

### Interpretation

- Adding `TotalUsableArea` did not change the reported validation RMSE in this experiment.
- Using `TotalUsableArea` alone produced a higher RMSE, approximately 3,227.31 higher than the baseline.
- A lower RMSE indicates smaller prediction errors, so the single-feature experiment performed worse.

This was a small initial experiment, not a fully tuned model. The result suggests that a feature's correlation with the target does not necessarily translate into improved validation performance.

## 14. Ideas for Further Feature Engineering

The following are proposed ideas for future experiments. They have **not yet been tested**.

| Proposed feature | Possible definition | Reason to investigate |
|---|---|---|
| HouseAge | `YrSold - YearBuilt` | Represents the age of the house at sale time |
| TotalBathrooms | `FullBath + 0.5*HalfBath + BsmtFullBath + 0.5*BsmtHalfBath` | Combines full and half bathrooms |
| TotalPorchArea | `OpenPorchSF + EnclosedPorch + 3SsnPorch + ScreenPorch` | Combines different porch areas |

These features should be evaluated with a consistent train-validation split and compared against a baseline before deciding whether to keep them.

## 15. Overall Findings



1. SalePrice Distribution: The target variable is positively skewed (skewness ≈ 1.88), indicating that most houses are concentrated in lower-to-middle price ranges, with a smaller number of expensive houses.

   2.  Overall Quality: `OverallQual` has the strongest positive correlation with `SalePrice` (approximately 0.791) among the numerical features I investigated.

3. Living Area: `GrLivArea` has a strong positive correlation with `SalePrice` (approximately 0.709), suggesting that above-ground living area is an important feature to investigate.

4. Missing Values: The dataset contains 7,829 missing cells (approximately 6.62%). Some missing values may represent the absence of a facility, so their treatment requires understanding the feature meaning.

5. Garage Features: `GarageCars` and `GarageArea` are strongly correlated (approximately 0.882), indicating that these two features contain overlapping information about garage capacity and size.

## 16. Tools and Libraries

- Python
- pandas — loading, inspecting, and manipulating tabular data
- NumPy — numerical operations
- Matplotlib — data visualisation
- scikit-learn — train-validation split and Linear Regression evaluation
- VS Code — development environment
- Git and GitHub — version control and project documentation

## 17. Project Progress

| Task | Status |
|---|---|
| Load the training CSV and inspect its structure | Completed |
| Identify numerical and categorical data types | Completed |
| Count and inspect missing values | Completed |
| Analyse `SalePrice` statistics and skewness | Completed |
| Calculate correlations with `SalePrice` | Completed |
| Compare expensive and inexpensive houses | Completed |
| Explore feature-to-feature correlations | Completed |
| Investigate basement and garage variables | Completed |
| Create and inspect experimental features | Initial experiments completed |
| Run initial Linear Regression comparisons | Completed |

## 18. Closing Reflection

This stage taught me that exploratory data analysis is not just about generating plots or calculating correlations. It is about asking questions of the data, checking whether an observation makes sense, and being careful before changing the dataset.

Some experiments produced promising correlations, while the first Linear Regression comparison showed that a stronger correlation did not automatically improve validation RMSE. That difference between statistical association and actual model performance is one of the most important lessons I learned during this stage.

My next step is to make the data-cleaning process reproducible, verify the engineered dataset carefully, and build a stronger modelling pipeline using a consistent validation strategy.
