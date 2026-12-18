# SmartBook — Book Recommendation System

SmartBook is an end-to-end machine learning project that helps readers discover books through personalized recommendations based on their reading preferences and historical ratings. The project compares collaborative filtering, content-based filtering and popularity-based approaches, with an interactive Streamlit interface.

## Business Objective

- Help readers discover relevant books and reduce search time.
- Generate personalized Top-10 recommendations.
- Compare recommendation algorithms using ranking metrics.
- Provide an accessible interface for exploring books and ratings.

## Dataset

The project uses the [Book-Crossing dataset](https://www2.informatik.uni-freiburg.de/~cziegler/BX/).

| File | Description |
| --- | --- |
| `Books.csv` | ISBN, title, author, publication year, publisher and image URLs |
| `Users.csv` | User ID, location and age |
| `Ratings.csv` | User ID, ISBN and book rating |

Explicit ratings range from 1 to 10; zero represents implicit feedback rather than a negative rating.

## Technologies Used

Python, Pandas, NumPy, SciPy, scikit-learn, Matplotlib, Seaborn, Jupyter Notebook and Streamlit.

## Project Workflow

1. **Data collection:** Load books, users and ratings.
2. **Exploratory data analysis:** Analyze rating distributions, popular books, active users and authors.
3. **Preprocessing:** Handle missing values, duplicates, invalid values and inconsistent data types; separate explicit and implicit feedback.
4. **Feature engineering:** Build a sparse user-item matrix, user and book rating features, and TF-IDF text features.
5. **Model building:** Train and compare four recommendation approaches.
6. **Evaluation:** Measure Top-10 ranking quality and rating prediction errors.
7. **Deployment:** Serve recommendations through a Streamlit application.

## Recommendation Models

| Model | Approach |
| --- | --- |
| Popularity Based | Recommends books using aggregate popularity and ratings. |
| User Based KNN | Finds similar users using cosine similarity and recommends books they prefer. |
| Item Based KNN | Finds books with similar user-rating patterns. |
| Content Based TF-IDF | Recommends books using similarities in textual metadata such as title, author and publisher. |

## Model Evaluation

The following results were obtained in the project's reported evaluation.

| Model | Precision@10 | Recall@10 | MAP@10 | NDCG@10 | Catalog Coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| **User Based KNN** | 0.016 | 0.073 | **0.048** | **0.061** | 0.264 |
| Content Based TF-IDF | **0.018** | **0.084** | 0.037 | 0.055 | **0.290** |
| Item Based KNN | 0.014 | 0.060 | 0.036 | 0.048 | 0.252 |
| Popularity Based | 0.001 | 0.004 | 0.001 | 0.003 | 0.002 |

### Rating Prediction Results

- RMSE: 1.79
- MAE: 1.4227

These rating prediction errors are separate from the ranking evaluation.

### Final Model Selection

**User Based KNN** was selected because it achieved the highest NDCG@10 and MAP@10. These metrics reward relevant recommendations appearing higher in the ranked list. Content Based TF-IDF achieved higher precision, recall and catalog coverage, making it a useful alternative. The final choice prioritizes ranking quality rather than claiming superiority across all metrics.

## Streamlit Application

- **Search Books:** Search by title or author.
- **User Recommendations:** Generate personalized recommendations for existing users.
- **Book Ratings:** Explore book information and rating statistics.
- **Model Performance:** Compare recommendation algorithms and evaluation metrics.

## Suggested Project Structure

```text
SmartBook/
├── app.py
├── data/
│   ├── Books.csv
│   ├── Users.csv
│   └── Ratings.csv
├── notebooks/
├── src/
│   ├── eda.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   └── train_model.py
├── processed_data/
├── features/
├── models/
├── reports/
├── requirements.txt
└── README.md
```

## Installation and Usage

Open a terminal in the project directory. Python 3.11 is recommended.

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

If a requirements file is not available, install the core dependencies:

```bash
python -m pip install pandas numpy scipy scikit-learn matplotlib seaborn streamlit joblib
```

Place the dataset files inside `data/`. If using the script-based structure above, generate the required artifacts in order:

```bash
python src/eda.py
python src/preprocessing.py
python src/feature_engineering.py
python src/train_model.py
```

If the pipeline is implemented in notebooks instead, run those notebooks in the corresponding order. Ensure the processed data, sparse matrix, mappings and evaluation reports required by `app.py` exist before launching.

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal (typically `http://localhost:8501`).

## Challenges and Limitations

- Sparse user-book interactions can reduce recommendation quality.
- New users and books may lack sufficient rating history (cold-start problem).
- KNN neighbor searches can become expensive as the dataset grows.
- Reported ranking scores leave substantial room for improvement; offline evaluation does not establish real-world user satisfaction.
- The application is a portfolio prototype, not a validated production service.

## Future Enhancements

- Hybrid collaborative and content-based recommendations.
- Cold-start recommendations using popularity and user-selected interests.
- Matrix factorization and hyperparameter optimization.
- Improved ranking evaluation, scalability and model monitoring.
- Cloud deployment and user feedback collection.

## Author

**Kancharla Sindhu** — Data Science Portfolio Project

## Acknowledgments

Book-Crossing dataset and the open-source Python machine learning community.
