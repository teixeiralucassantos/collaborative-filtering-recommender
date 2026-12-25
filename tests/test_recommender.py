import pytest

from cf_recommender.recommender import CollaborativeFilteringRecommender, UserNotFoundError


def build_sample_recommender():
    rec = CollaborativeFilteringRecommender()
    # ana e bruno tem gosto parecido (notas altas para filme-a e filme-b)
    rec.add_rating("ana", "filme-a", 5)
    rec.add_rating("ana", "filme-b", 4)
    rec.add_rating("ana", "filme-c", 1)

    rec.add_rating("bruno", "filme-a", 5)
    rec.add_rating("bruno", "filme-b", 5)
    rec.add_rating("bruno", "filme-c", 1)
    rec.add_rating("bruno", "filme-d", 4)  # ana ainda nao avaliou filme-d

    # carla tem gosto oposto
    rec.add_rating("carla", "filme-a", 1)
    rec.add_rating("carla", "filme-b", 1)
    rec.add_rating("carla", "filme-c", 5)
    return rec


def test_similarity_between_identical_raters_is_close_to_one():
    rec = CollaborativeFilteringRecommender()
    rec.add_rating("ana", "x", 5)
    rec.add_rating("ana", "y", 3)
    rec.add_rating("bruno", "x", 5)
    rec.add_rating("bruno", "y", 3)

    assert rec.similarity("ana", "bruno") == pytest.approx(1.0, abs=0.01)


def test_similarity_with_no_common_items_is_zero():
    rec = CollaborativeFilteringRecommender()
    rec.add_rating("ana", "x", 5)
    rec.add_rating("bruno", "y", 5)
    assert rec.similarity("ana", "bruno") == 0.0


def test_similarity_unknown_user_raises():
    rec = CollaborativeFilteringRecommender()
    rec.add_rating("ana", "x", 5)
    with pytest.raises(UserNotFoundError):
        rec.similarity("ana", "fantasma")


def test_predict_rating_returns_actual_rating_if_already_rated():
    rec = build_sample_recommender()
    assert rec.predict_rating("ana", "filme-a") == 5


def test_predict_rating_for_unrated_item_uses_similar_users():
    rec = build_sample_recommender()
    predicted = rec.predict_rating("ana", "filme-d")
    assert predicted > 0  # bruno (similar a ana) avaliou bem o filme-d


def test_predict_rating_unknown_user_raises():
    rec = build_sample_recommender()
    with pytest.raises(UserNotFoundError):
        rec.predict_rating("fantasma", "filme-a")


def test_predict_rating_with_no_similar_raters_is_zero():
    rec = CollaborativeFilteringRecommender()
    rec.add_rating("ana", "filme-a", 5)
    rec.add_rating("bruno", "filme-b", 5)  # nenhum item em comum
    assert rec.predict_rating("ana", "filme-b") == 0.0


def test_recommend_excludes_already_rated_items():
    rec = build_sample_recommender()
    recommendations = rec.recommend("ana", top_n=10)
    recommended_items = [item for item, _ in recommendations]
    assert "filme-a" not in recommended_items
    assert "filme-b" not in recommended_items
    assert "filme-c" not in recommended_items


def test_recommend_suggests_item_liked_by_similar_user():
    rec = build_sample_recommender()
    recommendations = rec.recommend("ana", top_n=10)
    recommended_items = [item for item, _ in recommendations]
    assert "filme-d" in recommended_items


def test_recommend_respects_top_n_limit():
    rec = CollaborativeFilteringRecommender()
    for i in range(10):
        rec.add_rating("base", f"filme-{i}", 5)
    rec.add_rating("ana", "filme-0", 5)  # torna ana similar a "base"

    recommendations = rec.recommend("ana", top_n=3)
    assert len(recommendations) <= 3


def test_user_count_reflects_number_of_distinct_users():
    rec = build_sample_recommender()
    assert rec.user_count() == 3


def test_opposite_taste_users_have_lower_similarity_than_similar_ones():
    # cosseno sobre notas brutas (todas positivas) nunca fica negativo,
    # mas gostos opostos ainda devem resultar em similaridade bem menor
    # do que a de usuarios com gosto parecido.
    rec = build_sample_recommender()
    similarity_opposite = rec.similarity("ana", "carla")
    similarity_alike = rec.similarity("ana", "bruno")
    assert similarity_opposite < similarity_alike
