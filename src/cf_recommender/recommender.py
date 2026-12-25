import math
from typing import Dict, List, Tuple


class UserNotFoundError(Exception):
    pass


class CollaborativeFilteringRecommender:
    """Motor de recomendacao por filtragem colaborativa baseada em
    usuarios (user-based collaborative filtering): recomenda itens a um
    usuario com base nas avaliacoes de OUTROS usuarios com gosto
    semelhante, sem precisar de nenhuma informacao sobre o conteudo dos
    itens em si (diferente de recomendacao baseada em conteudo).

    A similaridade entre dois usuarios e calculada por similaridade de
    cosseno sobre os itens que ambos avaliaram em comum: usuarios que
    avaliam os mesmos itens de forma parecida tem similaridade proxima de
    1; usuarios com gostos opostos, proxima de -1. A nota prevista para
    um item que o usuario-alvo ainda nao avaliou e a media das notas que
    usuarios similares deram a esse item, ponderada pela similaridade de
    cada um com o usuario-alvo.
    """

    def __init__(self):
        self._ratings: Dict[str, Dict[str, float]] = {}

    def add_rating(self, user: str, item: str, rating: float) -> None:
        self._ratings.setdefault(user, {})[item] = rating

    def _require_user(self, user: str) -> None:
        if user not in self._ratings:
            raise UserNotFoundError(f"usuario desconhecido: '{user}'")

    def similarity(self, user_a: str, user_b: str) -> float:
        self._require_user(user_a)
        self._require_user(user_b)
        ratings_a = self._ratings[user_a]
        ratings_b = self._ratings[user_b]
        common_items = set(ratings_a.keys()) & set(ratings_b.keys())
        if not common_items:
            return 0.0

        dot_product = sum(ratings_a[item] * ratings_b[item] for item in common_items)
        norm_a = math.sqrt(sum(ratings_a[item] ** 2 for item in common_items))
        norm_b = math.sqrt(sum(ratings_b[item] ** 2 for item in common_items))

        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot_product / (norm_a * norm_b)

    def _similar_users(self, user: str) -> List[Tuple[str, float]]:
        similarities = []
        for other_user in self._ratings:
            if other_user == user:
                continue
            sim = self.similarity(user, other_user)
            if sim > 0:
                similarities.append((other_user, sim))
        similarities.sort(key=lambda item: -item[1])
        return similarities

    def predict_rating(self, user: str, item: str) -> float:
        self._require_user(user)
        if item in self._ratings[user]:
            return self._ratings[user][item]

        weighted_sum = 0.0
        similarity_sum = 0.0
        for other_user, sim in self._similar_users(user):
            other_ratings = self._ratings[other_user]
            if item in other_ratings:
                weighted_sum += sim * other_ratings[item]
                similarity_sum += sim

        if similarity_sum == 0:
            return 0.0
        return weighted_sum / similarity_sum

    def recommend(self, user: str, top_n: int = 5) -> List[Tuple[str, float]]:
        """Retorna os `top_n` itens com maior nota prevista entre os que o
        usuario ainda nao avaliou."""
        self._require_user(user)
        rated_items = set(self._ratings[user].keys())
        all_items = {item for ratings in self._ratings.values() for item in ratings}
        candidate_items = all_items - rated_items

        predictions = [(item, self.predict_rating(user, item)) for item in candidate_items]
        predictions = [p for p in predictions if p[1] > 0]
        predictions.sort(key=lambda item: (-item[1], item[0]))
        return predictions[:top_n]

    def user_count(self) -> int:
        return len(self._ratings)
