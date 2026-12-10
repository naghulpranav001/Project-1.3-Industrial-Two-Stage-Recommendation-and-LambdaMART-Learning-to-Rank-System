# Industrial Two-Stage Recommendation & LambdaMART Learning-to-Rank System

An end-to-end movie recommendation system built with the MovieLens 1M
dataset. The project uses a two-stage recommendation architecture:

1.  **Candidate generation (retrieval):** generate a manageable set of
    candidate movies for each user using popularity, co-visitation,
    content similarity, and matrix factorization.
2.  **Learning-to-rank:** combine candidate and user/item features, then
    rank candidates with LambdaMART. A pointwise LightGBM model is also
    trained as a comparison baseline.

The final evaluation compares five approaches: Popularity, Content-only,
ALS-only, Pointwise LightGBM, and LambdaMART.

## Project Highlights

-   MovieLens 1M data exploration and chronological data splitting.
-   Candidate generation using popularity, co-visitation, TF-IDF content
    similarity, ALS, and BPR.
-   Candidate merging and retrieval evaluation.
-   26 ranking features, including user/item statistics, genre affinity
    and entropy, retrieval scores, and item positive rate.
-   Pointwise LightGBM and LambdaMART model training.
-   Final test evaluation, warm-start/cold-start analysis, and SHAP
    explainability.
-   End-to-end recommendation checks for warm-start, cold-start, and
    zero-positive-history users.
-   Automated tests for ranking metrics and recommendation output
    validation.

## Architecture

``` text
MovieLens 1M
    |
    v
Data loading, exploration and chronological splitting
    |
    v
Stage 1: Candidate generation
    |-- Popularity / trending
    |-- Co-visitation
    |-- TF-IDF content similarity
    |-- ALS retrieval
    |
    v
Candidate merging and retrieval evaluation
    |
    v
Stage 2: Feature engineering
    |-- User features
    |-- Item features
    |-- Content features
    |-- Retrieval and fusion features
    |
    v
Ranking models
    |-- Pointwise LightGBM
    |-- LambdaMART
    |
    v
Final ranking and recommendation
    |
    v
Evaluation, warm/cold-start analysis and SHAP
```

## Dataset

This project uses the **MovieLens 1M** dataset.

The raw dataset is expected under:

``` text
data/raw/ml-1m/
    movies.dat
    ratings.dat
    users.dat
```

The raw and processed datasets are excluded from Git by `.gitignore`.
Obtain MovieLens 1M separately and place its extracted files in the
directory above before running the notebooks.

The project creates chronological data splits for historical
interactions, ranker training, and final testing. Positive interactions
are defined in the implementation using the project's rating threshold.

## Repository Structure

``` text
Project-1.3/
├── data/
│   ├── raw/
│   │   └── ml-1m/
│   └── processed/
│       └── splits/
├── models/
│   ├── ranking/
│   └── retrieval/
├── notebooks/
│   ├── 01_data_loading_and_eda.ipynb
│   ├── 02_candidate_generation.ipynb
│   ├── 03_matrix_factorization_als_bpr.ipynb
│   ├── 04_candidate_merging_and_recall.ipynb
│   ├── 05_learning_to_rank_features.ipynb
│   ├── 06_model_training_and_comparison.ipynb
│   └── 07_final_evaluation_and_explainability.ipynb
├── results/
│   ├── day6/
│   ├── day7/
│   ├── matrix_factorization/
│   ├── retrieval/
│   └── stage2/
├── tests/
│   ├── test_ranking_metrics.py
│   └── test_recommendations.py
└── .gitignore
```

## Implementation Workflow

Run the notebooks in numerical order:

  ------------------------------------------------------------------------------------
  Notebook                                         Purpose
  ------------------------------------------------ -----------------------------------
  `01_data_loading_and_eda.ipynb`                  Load MovieLens data, explore
                                                   interactions, and prepare
                                                   chronological splits

  `02_candidate_generation.ipynb`                  Generate popularity, trending,
                                                   co-visitation, and content-based
                                                   candidates

  `03_matrix_factorization_als_bpr.ipynb`          Train and evaluate ALS and BPR
                                                   retrieval models

  `04_candidate_merging_and_recall.ipynb`          Merge retrieval candidates and
                                                   evaluate candidate recall

  `05_learning_to_rank_features.ipynb`             Build ranking features and prepare
                                                   grouped ranking data

  `06_model_training_and_comparison.ipynb`         Train and compare Pointwise
                                                   LightGBM and LambdaMART

  `07_final_evaluation_and_explainability.ipynb`   Evaluate final recommendations,
                                                   compare models, analyze
                                                   warm/cold-start users, and generate
                                                   SHAP explanations
  ------------------------------------------------------------------------------------

The later notebooks depend on artifacts generated by earlier notebooks.
Run them in order in an environment containing the required Python
packages.

## Models

The final 26-feature ranking models and their metadata are stored under
`models/ranking/`:

-   `lambdamart_26_features.pkl`
-   `pointwise_lightgbm_26_features.pkl`
-   `ranking_feature_columns.json`
-   `ranking_model_metadata.json`

The ALS and BPR retrieval model artifacts are stored under
`models/retrieval/`.

## Final Evaluation Results

The final test comparison evaluates the five ranking/retrieval
approaches on the same rankable test-user candidate set.

  Model                     NDCG@10       MAP@10    Recall@10
  -------------------- ------------ ------------ ------------
  **LambdaMART**         **0.2493**   **0.1459**   **0.2252**
  ALS-only                   0.1899       0.1027       0.1513
  Popularity                 0.1897       0.1105       0.1298
  Pointwise LightGBM         0.1605       0.0850       0.1206
  Content-only               0.1422       0.0690       0.1257

LambdaMART achieved the strongest result across all three reported
metrics in this comparison.

### End-to-End Retrieval and Ranking

The saved final evaluation reports:

-   Stage 1 Recall@100: **0.2379**
-   Conditional test NDCG@10: **0.2493**
-   Conditional test Recall@10: **0.2252**
-   End-to-end Recall@10: **0.0391**

Conditional ranking metrics evaluate users with at least one relevant
retrieved candidate. End-to-end recall also accounts for relevant test
interactions that were not retrieved in Stage 1, so it reflects the
complete retrieval-plus-ranking pipeline.

### Warm-start and Cold-start Evaluation

The warm-start comparison evaluated 825 rankable users with more than 20
historical interactions. LambdaMART achieved NDCG@10 of **0.2461**,
MAP@10 of **0.1437**, and Recall@10 of **0.2287** for this group.

The cold-start group contained only four evaluated users. Its metrics
are included in the saved comparison output, but the small sample size
limits general conclusions.

## Explainability

SHAP is used to inspect the contribution of the 26 ranking features. The
final explainability artifacts are stored in `results/day7/`, including:

-   Global feature importance.
-   SHAP summary plot.
-   Dependence plots for selected features.
-   Sampled SHAP values and feature importance data.

## Automated Tests

The project includes tests for ranking metrics and recommendation
validation.

From the repository root, run:

``` bash
python -m pytest tests/ -v
```

**Recorded test result:** 9 tests passed.

## Environment

The implementation was developed with Python 3.13.7. The project uses
Python data science and machine-learning libraries, including Pandas,
NumPy, LightGBM, the `implicit` library, SHAP, scikit-learn, and pytest.

Install the packages required by the notebooks in your Python
environment before execution. Package versions may need to be aligned
with the versions used in the original development environment.

## Notes on Generated Files

-   Raw MovieLens files and processed datasets are excluded from Git.
-   Large generated candidate exports may be excluded by `.gitignore`.
-   Trained ranking models, selected evaluation outputs, notebooks, and
    tests are included in the repository.
-   Results shown above are the recorded outputs from this project run;
    rerunning notebooks may produce differences if the environment,
    data, or execution settings change.

## Author

**Naghul Pranav**

Project: Industrial Two-Stage Recommendation & LambdaMART
Learning-to-Rank System
