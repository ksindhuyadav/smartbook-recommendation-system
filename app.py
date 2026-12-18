
import streamlit as st
import pandas as pd
import numpy as np
import pickle

from pathlib import Path
from scipy.sparse import load_npz
from sklearn.neighbors import NearestNeighbors


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Book Recommendation System | Discover Your Next Read",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. CUSTOM CSS - MODERN DARK UI
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #090d1a, #11172a, #17132b);
    color: #f5f5f5;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

.hero {
    background: linear-gradient(120deg, #29215b, #512b79, #242b58);
    padding: 38px;
    border-radius: 22px;
    margin-bottom: 28px;
    border: 1px solid rgba(255,255,255,0.12);
}

.hero h1 {
    color: white;
    font-size: 42px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #ded9f5;
    font-size: 16px;
}

.section-title {
    font-size: 25px;
    font-weight: 750;
    color: #ffffff;
    margin-top: 25px;
    margin-bottom: 18px;
}

.book-card {
    background: linear-gradient(145deg, #1c2440, #171c32);
    border: 1px solid #343d5c;
    border-radius: 16px;
    padding: 18px;
    margin-bottom: 16px;
    min-height: 175px;
}

.book-card h3 {
    color: #ffffff;
    font-size: 17px;
    margin-bottom: 10px;
}

.book-card p {
    color: #b8c0d9;
    font-size: 13px;
}

.metric-card {
    background: linear-gradient(145deg, #222b49, #171d32);
    border: 1px solid #394466;
    border-radius: 16px;
    padding: 22px;
    text-align: center;
}

.metric-card h2 {
    color: #b9a2ff;
    font-size: 29px;
}

.metric-card p {
    color: #c2c9df;
    font-size: 13px;
}

div[data-testid="stSidebar"] {
    background: #11172a;
    border-right: 1px solid #303957;
}

div[data-testid="stSidebar"] * {
    color: #ffffff;
}

.stButton > button {
    background: linear-gradient(90deg, #7655e8, #a05bea);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 22px;
    font-weight: 700;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #906df5, #bd75ef);
    color: white;
    border: none;
}

.stTextInput input {
    background: #1b2440;
    color: white;
    border-radius: 10px;
}

.stSelectbox div[data-baseweb="select"] {
    background: #1b2440;
    border-radius: 10px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #343d5c;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

FEATURE_DIR = BASE_DIR / "features"
DATA_DIR = BASE_DIR / "processed_data"
REPORT_DIR = BASE_DIR / "reports"


# ==========================================
# 4. LOAD PROJECT DATA
# ==========================================

@st.cache_resource
def load_data():

    matrix = load_npz(
        FEATURE_DIR / "user_item_matrix.npz"
    )

    with open(FEATURE_DIR / "user_mapping.pkl", "rb") as f:
        user_mapping = pickle.load(f)

    with open(FEATURE_DIR / "book_mapping.pkl", "rb") as f:
        book_mapping = pickle.load(f)

    books = pd.read_csv(
        DATA_DIR / "clean_books.csv",
        dtype={"ISBN": str},
        encoding="latin-1"
    )

    ratings = pd.read_csv(
        FEATURE_DIR / "train_ratings.csv",
        dtype={"ISBN": str}
    )

    comparison_path = REPORT_DIR / "model_comparison.csv"

    if comparison_path.exists():
        comparison = pd.read_csv(comparison_path)
    else:
        comparison = pd.DataFrame()

    books["ISBN"] = books["ISBN"].astype(str)
    ratings["ISBN"] = ratings["ISBN"].astype(str)

    return (
        matrix,
        user_mapping,
        book_mapping,
        books,
        ratings,
        comparison
    )


try:

    (
        user_item_matrix,
        user_mapping,
        book_mapping,
        books,
        ratings,
        comparison
    ) = load_data()

except Exception as e:

    st.error(f"Unable to load project files: {e}")
    st.info(
        "Please verify your features, processed_data "
        "and reports folders."
    )
    st.stop()


# ==========================================
# 5. PREPARE MAPPINGS
# ==========================================

# Convert mappings into dictionaries if they are lists

if isinstance(user_mapping, list):
    user_to_index = {
        user_id: index
        for index, user_id in enumerate(user_mapping)
    }
else:
    user_to_index = user_mapping

if isinstance(book_mapping, list):
    book_to_index = {
        isbn: index
        for index, isbn in enumerate(book_mapping)
    }
else:
    book_to_index = book_mapping

# Reverse book mapping
index_to_book = {
    index: isbn
    for isbn, index in book_to_index.items()
}

# Get user IDs
user_ids = sorted(user_to_index.keys())

# Books already rated by each user

seen_books = (
    ratings.groupby("User-ID")["ISBN"]
    .apply(lambda x: set(x.astype(str)))
    .to_dict()
)

book_rating_stats = (
    ratings.groupby("ISBN")["Book-Rating"]
    .agg(["mean", "count"])
    .reset_index()
)

book_rating_stats.columns = [
    "ISBN",
    "Average Rating",
    "Rating Count"
]

books = books.merge(
    book_rating_stats,
    on="ISBN",
    how="left"
)

books["Average Rating"] = books["Average Rating"].fillna(0)
books["Rating Count"] = books["Rating Count"].fillna(0)


# ==========================================
# 6. TRAIN USER BASED KNN
# ==========================================

@st.cache_resource
def train_user_knn(_matrix):

    model = NearestNeighbors(
        metric="cosine",
        algorithm="brute",
        n_neighbors=min(21, _matrix.shape[0]),
        n_jobs=-1
    )

    model.fit(_matrix)

    return model


user_knn = train_user_knn(user_item_matrix)


# ==========================================
# 7. RECOMMENDATION FUNCTION
# ==========================================

def recommend_user_based(user_id, n=10):

    if user_id not in user_to_index:
        return pd.DataFrame()

    user_index = user_to_index[user_id]

    distances, indices = user_knn.kneighbors(
        user_item_matrix[user_index],
        n_neighbors=min(21, user_item_matrix.shape[0])
    )

    neighbor_indices = indices.flatten()
    neighbor_distances = distances.flatten()

    scores = {}
    weights = {}

    for neighbor_index, distance in zip(
        neighbor_indices,
        neighbor_distances
    ):

        if neighbor_index == user_index:
            continue

        similarity = max(0, 1 - distance)

        if similarity <= 0:
            continue

        neighbor_ratings = user_item_matrix.getrow(
            neighbor_index
        )

        for book_index, rating in zip(
            neighbor_ratings.indices,
            neighbor_ratings.data
        ):

            isbn = index_to_book.get(book_index)

            if isbn is None:
                continue

            if isbn in seen_books.get(user_id, set()):
                continue

            scores[isbn] = (
                scores.get(isbn, 0)
                + float(rating) * similarity
            )

            weights[isbn] = (
                weights.get(isbn, 0)
                + similarity
            )

    if not scores:
        return pd.DataFrame()

    recommendations = []

    for isbn in scores:

        predicted_rating = (
            scores[isbn] / weights[isbn]
        )

        recommendations.append({
            "ISBN": isbn,
            "Predicted Rating": predicted_rating
        })

    result = pd.DataFrame(recommendations)

    result = result.sort_values(
        "Predicted Rating",
        ascending=False
    ).head(n)

    return result.merge(
        books,
        on="ISBN",
        how="left"
    )


# ==========================================
# 8. BOOK CARD FUNCTION
# ==========================================

def display_book_card(book, show_prediction=False):

    title = book.get("Book-Title", "Unknown Title")
    author = book.get("Book-Author", "Unknown Author")
    publisher = book.get("Publisher", "Unknown Publisher")

    average_rating = book.get("Average Rating", 0)
    rating_count = book.get("Rating Count", 0)

    image_url = book.get("Image-URL-M", "")

    with st.container():

        col1, col2 = st.columns([1, 3])

        with col1:

            if pd.notna(image_url) and str(image_url).startswith("http"):

                st.image(
                    image_url,
                    width=115
                )

            else:

                st.markdown("### 📖")

        with col2:

            st.markdown(
                f'<div class="book-card">'
                f'<h3>{title}</h3>'
                f'<p>✍️ Author: {author}</p>'
                f'<p>🏢 Publisher: {publisher}</p>'
                f'<p>⭐ Average Rating: {average_rating:.2f}/10</p>'
                f'<p>👥 Ratings: {int(rating_count)}</p>'
                f'</div>',
                unsafe_allow_html=True
            )

            if show_prediction:

                st.success(
                    f"Predicted Rating: "
                    f"{book['Predicted Rating']:.2f}/10"
                )


# ==========================================
# 9. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.markdown("# 📚 SmartBook")

st.sidebar.caption(
    "Your personal book discovery platform"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Home",
        "Search Books",
        "User Recommendations",
        "Book Ratings",
        "Model Performance"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### 🖥️ Recommendation Engine")

st.sidebar.success("User Based KNN")

st.sidebar.caption(
    "Machine Learning Powered Book Recommendation System"
)


# ==========================================
# 10. HOME PAGE
# ==========================================

if page == "Home":

    st.markdown("""
    <div class="hero">
        <h1>Discover Your Next Favourite Book📚</h1>
        <p>
        Welcome to Book Recommendation System — an intelligent book
        recommendation platform powered by Machine Learning.
        </p>
        <p>
        Explore books, discover new authors and find
        recommendations based on reading preferences.
        </p>
    </div>
    """, unsafe_allow_html=True)

    total_books = len(books)
    total_users = len(user_to_index)
    total_ratings = len(ratings)

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown(
            f'<div class="metric-card">'
            f'<h2>{total_books:,}</h2>'
            f'<p>Available Books</p></div>',
            unsafe_allow_html=True
        )

    with c2:

        st.markdown(
            f'<div class="metric-card">'
            f'<h2>{total_users:,}</h2>'
            f'<p>Active Users</p></div>',
            unsafe_allow_html=True
        )

    with c3:

        st.markdown(
            f'<div class="metric-card">'
            f'<h2>{total_ratings:,}</h2>'
            f'<p>Book Ratings</p></div>',
            unsafe_allow_html=True
        )

    st.markdown(
        '<div class="section-title">Explore SmartBook</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="book-card">
            <h3>🔍 Search Books</h3>
            <p>Search books by title and author.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="book-card">
            <h3>⭐ Book Ratings</h3>
            <p>Explore average book ratings and popularity.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="book-card">
            <h3>🧑‍💻 Personalized Recommendations</h3>
            <p>Discover books recommended using User Based KNN.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="book-card">
            <h3>📊 Model Performance</h3>
            <p>Compare machine learning recommendation models.</p>
        </div>
        """, unsafe_allow_html=True)


# ==========================================
# 11. SEARCH BOOKS PAGE
# ==========================================

elif page == "Search Books":

    st.markdown(
        '<div class="section-title">🔍 Search Your Favourite Books</div>',
        unsafe_allow_html=True
    )

    search_query = st.text_input(
        "Search by book title or author",
        placeholder="Example: Harry Potter, J.K. Rowling..."
    )

    if search_query:

        title_match = books["Book-Title"].fillna("").str.contains(
            search_query,
            case=False,
            regex=False
        )

        author_match = books["Book-Author"].fillna("").str.contains(
            search_query,
            case=False,
            regex=False
        )

        results = books[title_match | author_match]

        st.write(f"Found {len(results)} books")

        if results.empty:

            st.warning("No books found. Try another search.")

        else:

            for _, book in results.head(30).iterrows():

                display_book_card(book)

    else:

        st.info("Enter a book title or author name to search.")


# ==========================================
# 12. USER RECOMMENDATIONS PAGE
# ==========================================

elif page == "User Recommendations":

    st.markdown(
        '<div class="section-title">🧑‍💻 Personalized Recommendations</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Select a user to discover personalized book recommendations."
    )

 #   user_ids = sorted(user_to_index.keys())

    selected_user = st.selectbox(
        "Select User ID",
        user_ids
    )

    number_of_books = st.slider(
        "Number of recommendations",
        min_value=5,
        max_value=20,
        value=10
    )

    if st.button("✨ Generate Recommendations"):

        with st.spinner("Finding books for you..."):

            recommendations = recommend_user_based(
                selected_user,
                number_of_books
            )

        if recommendations.empty:

            st.warning(
                "No recommendations found for this user."
            )

        else:

            st.success(
                f"{len(recommendations)} recommendations generated!"
            )

            for _, book in recommendations.iterrows():

                display_book_card(
                    book,
                    show_prediction=True
                )


# ==========================================
# 13. BOOK RATINGS PAGE
# ==========================================

elif page == "Book Ratings":

    st.markdown(
        '<div class="section-title">⭐ Book Ratings & Insights</div>',
        unsafe_allow_html=True
    )

    rated_books = books[
        books["Rating Count"] > 0
    ].copy()

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Total Rated Books",
            f"{len(rated_books):,}"
        )

    with col2:

        st.metric(
            "Average Book Rating",
            f"{rated_books['Average Rating'].mean():.2f}/10"
        )

    st.markdown("### 🏆 Top Rated Books")

    minimum_ratings = st.slider(
        "Minimum number of ratings",
        min_value=1,
        max_value=50,
        value=5
    )

    top_books = rated_books[
        rated_books["Rating Count"] >= minimum_ratings
    ].sort_values(
        ["Average Rating", "Rating Count"],
        ascending=False
    ).head(10)

    if top_books.empty:

        st.info("No books match this rating filter.")

    else:

        for _, book in top_books.iterrows():

            display_book_card(book)

    st.markdown("### 📊 Rating Distribution")

    st.bar_chart(
        ratings["Book-Rating"].value_counts().sort_index()
    )


# ==========================================
# 14. MODEL PERFORMANCE PAGE
# ==========================================

elif page == "Model Performance":

    st.markdown(
        '<div class="section-title">📊 Model Performance Dashboard</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Evaluation results of the four recommendation algorithms."
    )

    if comparison.empty:

        st.warning(
            "Model comparison report not found in reports folder."
        )

    else:

        st.dataframe(
            comparison.round(4),
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### 📈 Model Comparison")

        metric = st.selectbox(
            "Select Evaluation Metric",
            [
                "Precision@10",
                "Recall@10",
                "MAP@10",
                "NDCG@10",
                "Catalog_Coverage"
            ]
        )

        if metric in comparison.columns:

            chart_data = comparison[
                ["Model", metric]
            ].set_index("Model")

            st.bar_chart(chart_data)

        st.markdown("### 🏆 Selected Final Model")

        st.markdown("""
        <div class="hero">
            <h1>User Based KNN</h1>
            <p>
            Selected based on the highest NDCG@10,
            Recall@10 and MAP@10 in model evaluation.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### Rating Prediction Performance")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "RMSE",
                "1.79"
            )

        with col2:

            st.metric(
                "MAE",
                "1.4227"
            )


# ==========================================
# 15. FOOTER
# ==========================================

st.divider()

st.markdown(
    "<center style='color:#929bb8;'>"
    "📚 Book Recommendation System | Machine Learning Book Recommendation System"
    "</center>",
    unsafe_allow_html=True
)
