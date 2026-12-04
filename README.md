# Factors Influencing Performance of House Price Prediction in India

**Machine Learning | TF-IDF | Text Analytics | Geospatial Analytics | XGBoost**

## Project Overview

This project was developed as part of my MSc in Data Analytics at the Technological University of Shannon (TUS), Ireland.

The research investigates whether textual property descriptions and geographic coordinates improve house price prediction beyond traditional structured property characteristics in the Indian residential real estate market.

Four controlled experiments using XGBoost regression compare structured features, TF-IDF text features and geographic coordinates. The combined model achieved the highest test R² of **0.9243 (92.43% of variance in log-transformed prices)** and a mean five-fold cross-validation R² of **0.9210**.

## Research Objectives

- Develop a baseline house price prediction model using structured property characteristics.
- Evaluate the contribution of property descriptions using TF-IDF text vectorisation.
- Investigate the predictive value of latitude and longitude beyond city and state information.
- Compare the individual and combined contributions of textual and geographic features.
- Identify important property characteristics and textual terms associated with property prices.

## Dataset

The dataset was originally sourced from 99acres and published on Kaggle by Adithya Nand (2023).

- Original dataset: 23,623 residential property listings
- Research dataset: 23,565 property listings
- Unique locality-city combinations geocoded: 1,646
- Target variable: natural logarithm of property price (`Log_Price`)

### Geographic Coverage

| City | Average Property Price |
|---|---:|
| Gurgaon | ₹227 lakh |
| Mumbai | ₹211 lakh |
| Hyderabad | ₹142 lakh |
| Kolkata | ₹84 lakh |

### Feature Categories

| Structured features | Textual features | Geographic features |
|---|---|---|
| Property area, bedroom count, balconies | Property descriptions | Latitude |
| Property type, furnishing, ownership | TF-IDF word and phrase features | Longitude |
| Floor level, age, amenities | Developer and amenity-related terms | Locality-level coordinates |
| City, state and locality | Location-related terms | |

## Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Programming and data analysis |
| Jupyter Notebook | Research implementation |
| Pandas and NumPy | Data manipulation and numerical computation |
| Scikit-learn | Preprocessing, TF-IDF and model evaluation |
| XGBoost | Regression modelling |
| SciPy | Sparse feature matrix integration |
| TF-IDF | Text feature extraction |
| Matplotlib and Seaborn | Data visualisation |
| RapidMiner | Geographic analysis and visualisation |
| Google Geocoding API | Locality-level geographic data enrichment |

## Research Methodology

### 1. Data Preprocessing

- Missing value treatment and text cleaning
- Log transformation of property prices to address skewness
- Categorical feature encoding
- Consistent 80/20 train-test split with random state 42

### 2. Exploratory Data Analysis (EDA)

- Raw and log-transformed price distributions
- City-level price comparisons
- Bedroom configuration analysis
- Feature correlation analysis
- Geographic price distribution and mapping
- Property description analysis

### 3. Feature Engineering

- One-Hot Encoding for categorical features
- Target Encoding for locality information
- TF-IDF vectorisation of property descriptions
- Integration of latitude and longitude
- Combination of structured and textual feature matrices

### 4. TF-IDF Text Vectorisation

Term Frequency-Inverse Document Frequency (TF-IDF) converts unstructured property descriptions into weighted numerical features suitable for machine learning. It gives greater weight to distinctive terms and reduces the influence of commonly occurring words.

The study uses scikit-learn's `TfidfVectorizer` with the following configuration:

| Parameter | Value |
|---|---|
| `max_features` | 500 |
| `ngram_range` | (1, 2) |
| `stop_words` | english |

Both individual words and two-word phrases, such as `swimming pool` and `gated community`, are represented. The resulting sparse text matrix is combined with structured features using SciPy's `hstack` function.

### 5. Geographic Feature Engineering

Google Geocoding API was used to obtain latitude and longitude for 1,646 unique locality-city combinations. These coordinates were mapped back to the corresponding property listings, allowing the model to capture finer spatial variation beyond broad city and state categories.

### 6. XGBoost Regression

XGBoost was selected to model complex, non-linear relationships between property features and prices.

| Parameter | Value |
|---|---|
| `n_estimators` | 300 |
| `learning_rate` | 0.05 |
| `max_depth` | 6 |
| `random_state` | 42 |
| `n_jobs` | -1 |
| Training / testing split | 80% / 20% |
| Cross-validation | 5-fold |

The histogram tree method (`tree_method="hist"`) was used for experiments B and D with sparse combined feature matrices.

## Experimental Design

| Experiment | Input Features |
|---|---|
| A – Baseline | Structured features only |
| B – TF-IDF | Structured features + TF-IDF text features |
| C – Geospatial | Structured features + latitude and longitude |
| D – Combined | Structured features + TF-IDF + latitude and longitude |

## Model Performance

### Test Dataset Results

| Experiment | R² | MAE (Log) | MAE (€) | MAPE |
|---|---:|---:|---:|---:|
| A – Baseline | 91.12% | 0.1745 | €29,172 | 18.26% |
| B – TF-IDF | 91.79% | 0.1718 | €30,388 | 17.99% |
| C – Geospatial | 92.15% | **0.1635** | **€27,195** | **17.06%** |
| D – Combined | **92.43%** | 0.1642 | €28,874 | 17.18% |

R² refers to explained variance in log-transformed property prices, not percentage prediction accuracy. MAE measures mean absolute error; MAPE measures mean absolute percentage error. Results are reported from the thesis.

### Five-Fold Cross-Validation

| Experiment | Mean R² |
|---|---:|
| A – Baseline | 90.69% |
| B – TF-IDF | 91.47% |
| C – Geospatial | 91.87% |
| D – Combined | **92.10%** |

## Key Findings

- TF-IDF text features improved test R² from 91.12% to 91.79%, a gain of 0.67 percentage points, although euro-scale MAE increased.
- Geographic coordinates provided the strongest individual improvement, increasing test R² to 92.15%.
- The combined model achieved the highest test R² of 92.43%, an improvement of 1.31 percentage points over the baseline.
- The geospatial model achieved the lowest monetary MAE (€27,195), reducing average absolute monetary error by €1,977 compared with the baseline.
- Property descriptions contain predictive information about amenities, location and developer brands.
- The ranking of models by R² was consistent across the five cross-validation folds reported in the thesis.

## How to Run the Project

1. Clone or download this repository.
2. Install the Python libraries required by the notebook.
3. Obtain the original dataset and any required geocoded data, subject to their usage terms.
4. Open the `.ipynb` notebook in Jupyter Notebook or JupyterLab.
5. Update dataset paths to match your local environment.
6. If rerunning geocoding, configure your own Google Geocoding API credentials securely.
7. Run the notebook cells in order.

## Business Applications

- Automated property price estimation
- Real estate market analysis
- Property listing analytics
- Data-driven pricing strategies
- Geographic market segmentation

## Research Limitations

- The dataset covers four Indian cities and one real estate platform.
- The target represents listed property prices rather than verified transaction prices.
- Geographic coordinates represent localities rather than exact property locations.
- TF-IDF has limited ability to capture semantic meaning and context.
- Associations between textual terms and property prices do not establish causation.

## Future Enhancements

- Compare TF-IDF with advanced text representation techniques such as Word2Vec and BERT.
- Expand the dataset to additional Indian cities and real estate platforms.
- Incorporate proximity to schools, hospitals, metro stations and employment centres.
- Investigate city-specific prediction models.

## Conclusion

The research demonstrates that TF-IDF text features and geographic information provide complementary predictive value beyond structured property characteristics. The combined XGBoost model achieved the highest R², while the geospatial model achieved the lowest monetary prediction error.

## Author

**Seba Abraham**

- MSc in Data Analytics — Technological University of Shannon, Ireland
- BTech in Computer Science
- Research completed: August 2026

## Acknowledgements

Special thanks to my research supervisor, David Leonard, and the Technological University of Shannon for their guidance and academic support.

## Disclaimer

This project was developed for academic and research purposes. Model predictions should not be considered professional property valuations.
