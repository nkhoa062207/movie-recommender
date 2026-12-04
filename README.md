# Movie Recommender
A recommendation app that suggests movies based on what you like, built with Python, the MovieLens dataset, and Streamlit.

**[Try the live app](https://movie-recommender-avzpfbk5u8emn9zt5r3zkj.streamlit.app/)**

## Status
Work in progress.

## Progress
- [x] Loaded MovieLens (100k ratings) and explored rating patterns
- [x] Built a popularity baseline (top-rated movies)
- [x] Built a genre-based "similar movies" recommender
- [x] Improved it by breaking ties with popularity
- [x] Collaborative filtering ("people who liked this also liked")
- [x] Evaluate models with precision@k and recall@k
- [x] Streamlit web app

## Notebooks
- [`notebooks/01_explore_data.ipynb`](notebooks/01_explore_data.ipynb): data exploration and first recommenders

## Known limitations
- Genre-only matching gives many tied results, so popularity is used to order them.
- Doesn't yet personalize recommendations for individual users.

## Data
[MovieLens Latest Small](https://grouplens.org/datasets/movielens/latest/) from GroupLens Research.

## Results
Evaluated by hiding 20% of ratings, recommending 10 movies per user, and checking
whether they included movies the user rated 4+ stars in the hidden set.

| Model | Hit rate | Precision@10 | Recall@10 |
|---|---|---|---|
| Popularity baseline | 0.398 | 0.077 | 0.057 |
| Collaborative filtering | 0.441 | 0.069 | 0.069 |

Collaborative filtering personalizes better (higher hit rate and recall), while the
popularity baseline is slightly more precise. Results come from a single random split,
so small differences may be noise.
