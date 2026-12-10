import pandas as pd


def validate_recommendations(recommendations, watched_movies, top_n):
    """Validate count, uniqueness, watched-item exclusion and movie titles."""

    assert isinstance(recommendations, pd.DataFrame)
    assert len(recommendations) == top_n
    assert recommendations["MovieID"].nunique() == top_n
    assert not set(recommendations["MovieID"]).intersection(watched_movies)
    assert recommendations["Title"].notna().all()


def test_valid_recommendations():
    """Valid recommendations should pass all safety checks."""

    recommendations = pd.DataFrame({
        "MovieID": [101, 102, 103],
        "Title": ["Movie A", "Movie B", "Movie C"]
    })

    validate_recommendations(
        recommendations,
        watched_movies={10, 20},
        top_n=3
    )


def test_duplicate_movies_are_rejected():
    """Duplicate movie IDs should fail validation."""

    recommendations = pd.DataFrame({
        "MovieID": [101, 101, 103],
        "Title": ["Movie A", "Movie A", "Movie C"]
    })

    try:
        validate_recommendations(recommendations, set(), 3)
    except AssertionError:
        pass
    else:
        raise AssertionError("Duplicate movies were not rejected.")


def test_watched_movies_are_rejected():
    """Previously watched movies should fail validation."""

    recommendations = pd.DataFrame({
        "MovieID": [101, 102, 103],
        "Title": ["Movie A", "Movie B", "Movie C"]
    })

    try:
        validate_recommendations(recommendations, {102}, 3)
    except AssertionError:
        pass
    else:
        raise AssertionError("A watched movie was not rejected.")


def test_missing_titles_are_rejected():
    """Recommendations with missing movie titles should fail."""

    recommendations = pd.DataFrame({
        "MovieID": [101, 102, 103],
        "Title": ["Movie A", None, "Movie C"]
    })

    try:
        validate_recommendations(recommendations, set(), 3)
    except AssertionError:
        pass
    else:
        raise AssertionError("Missing movie titles were not rejected.")
