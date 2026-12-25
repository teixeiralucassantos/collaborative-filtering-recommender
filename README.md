# Collaborative Filtering Recommender

Motor de recomendacao por filtragem colaborativa baseada em usuarios
(user-based collaborative filtering): recomenda itens a um usuario com
base nas avaliacoes de outros usuarios com gosto semelhante, sem precisar
de nenhuma informacao sobre o conteudo dos itens.

## Funcionalidades

- `add_rating(usuario, item, nota)`: registra a avaliacao de um usuario
  para um item.
- `similarity(usuario_a, usuario_b)`: calcula a similaridade de cosseno
  entre dois usuarios, considerando apenas os itens que ambos avaliaram
  em comum.
- `predict_rating(usuario, item)`: prediz a nota que um usuario daria a
  um item ainda nao avaliado, como a media ponderada das notas de
  usuarios similares que ja avaliaram esse item.
- `recommend(usuario, top_n)`: retorna os itens nao avaliados com maior
  nota prevista, ordenados por relevancia.

## Problema resolvido / Arquitetura

Recomendar itens relevantes sem conhecer seu conteudo (genero, categoria,
tags) e possivel observando o padrao coletivo de avaliacoes: se dois
usuarios avaliaram varios itens de forma parecida no passado, e provavel
que concordem tambem sobre itens que apenas um deles ja avaliou. A
similaridade de cosseno mede o quao parecidos sao os vetores de notas de
dois usuarios (restritos aos itens em comum) — proxima de 1 quando
avaliam de forma semelhante, proxima de 0 quando nao ha relacao. A
predicao de nota para um item nao avaliado pondera a opiniao de cada
usuario similar pela forca dessa similaridade, entao usuarios muito
parecidos com o usuario-alvo influenciam mais a predicao do que usuarios
apenas vagamente parecidos.

- `src/cf_recommender/recommender.py` —
  `CollaborativeFilteringRecommender`: mantem a matriz esparsa
  usuario->item->nota e implementa similaridade de cosseno, predicao e
  geracao de recomendacoes.

## Instalacao

```powershell
pip install -r requirements.txt
```

## Uso

```python
from cf_recommender.recommender import CollaborativeFilteringRecommender

rec = CollaborativeFilteringRecommender()
rec.add_rating("ana", "filme-a", 5)
rec.add_rating("ana", "filme-b", 4)
rec.add_rating("bruno", "filme-a", 5)
rec.add_rating("bruno", "filme-b", 5)
rec.add_rating("bruno", "filme-c", 4)

print(rec.recommend("ana", top_n=5))  # sugere filme-c, que bruno (similar a ana) gostou
```

## Testes

```powershell
pytest -v
```

12 testes cobrindo similaridade entre avaliadores identicos e sem itens
em comum, predicao de nota usando usuarios similares, exclusao de itens
ja avaliados das recomendacoes, respeito ao limite `top_n`, e
similaridade mais baixa entre usuarios de gosto oposto comparada a
usuarios de gosto parecido.

## Limitacoes conhecidas

- Filtragem colaborativa baseada em usuarios escala mal com muitos
  usuarios (calcular similaridade com todos a cada recomendacao); sistemas
  reais usam filtragem baseada em itens ou fatoracao de matrizes para
  escalar melhor.
- Sofre do problema de "cold start": um usuario novo sem avaliacoes, ou
  um item que ninguem avaliou ainda, nao pode ser recomendado por este
  metodo.
- Cosseno sobre notas brutas (nao centralizadas pela media do usuario)
  nunca produz similaridade negativa entre usuarios que so dao notas
  positivas; uma implementacao mais sofisticada subtrairia a media de
  cada usuario antes de calcular a similaridade.

## Licenca

MIT
