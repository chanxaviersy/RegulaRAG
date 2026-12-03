"""Retrieval over regulatory articles.

Three retrievers are provided and combined.

``LexicalRetriever`` scores articles with Okapi BM25 over the article text.
It is strong on the vocabulary a regulation uses, which is exactly the
vocabulary a question about that regulation is likely to reuse.

``DenseRetriever`` scores articles with a TF-IDF vector space and cosine
similarity, with sublinear term frequency and character n-grams. Character
n-grams matter because regulations refer to one another with variations
such as "haircut" and "hair cuts", and word-level matching misses those.

``HybridRetriever`` fuses the two rankings with Reciprocal Rank Fusion.
The two retrievers fail differently: BM25 cannot match a paraphrase, while
the dense retriever can be distracted by a long article that shares common
words. Fusing them is more robust than either alone.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from regulrag.domain import Article, Evidence, Query

# Terms that carry no discriminative weight in a regulatory corpus. They
# appear in nearly every article and would otherwise dominate the scoring.
LEGAL_STOPWORDS = frozenset(
    {
        "a", "an", "the", "of", "to", "in", "for", "on", "at", "by", "is",
        "are", "be", "as", "and", "or", "any", "all", "it", "that", "this",
        "these", "those", "with", "from", "shall", "must", "must not",
        "may", "should", "would", "has", "have", "had", "been", "being",
        "there", "their", "its", "which", "if", "when", "than", "then",
        "such", "no", "not", "so", "up", "out", "about", "into", "over",
        "under", "after", "before", "between", "each", "other", "more",
        "most", "some", "only", "also", "here", "who", "what", "how",
    }
)

_WORD_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Split text into lowercase alphanumeric tokens."""
    return _WORD_PATTERN.findall(text.lower())


def content_tokens(text: str) -> list[str]:
    """Split text into tokens, dropping stopwords and single characters."""
    return [
        token
        for token in tokenize(text)
        if token not in LEGAL_STOPWORDS and len(token) > 1
    ]


def character_ngrams(text: str, size: int = 4) -> list[str]:
    """Return the character n-grams of a text, padded at both ends."""
    padded = f" {text.lower()} "
    if len(padded) <= size:
        return [padded]
    return [padded[index : index + size] for index in range(len(padded) - size + 1)]


def _term_frequencies(tokens: list[str]) -> Counter[str]:
    """Count how often each term occurs."""
    return Counter(tokens)


@dataclass
class ScoredArticle:
    """An article with its retrieval score."""

    article: Article
    score: float
    lexical_score: float = 0.0
    dense_score: float = 0.0
    matched_terms: tuple[str, ...] = ()

    @property
    def rank(self) -> int:
        """Return the article's position, counted from one."""
        return 0


class LexicalRetriever:
    """Okapi BM25 over article text.

    BM25 is a good fit here because a regulatory question usually reuses the
    regulatory vocabulary, and BM25 rewards a term that is rare in the corpus
    and frequent in the document. A long article does not win merely by
    being long, which is the main failure mode of plain term frequency.
    """

    def __init__(
        self,
        articles: list[Article],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.articles = articles
        self.k1 = k1
        self.b = b
        self.documents: list[Counter[str]] = []
        self.lengths: list[int] = []

        for article in articles:
            tokens = content_tokens(
                f"{article.title} {article.section} {' '.join(article.tags)} {article.text}"
            )
            frequencies = _term_frequencies(tokens)
            self.documents.append(frequencies)
            self.lengths.append(max(1, len(tokens)))

        self.average_length = sum(self.lengths) / max(1, len(self.lengths))
        self.document_frequency: Counter[str] = Counter()
        for frequencies in self.documents:
            self.document_frequency.update(frequencies.keys())

    def idf(self, term: str) -> float:
        """Return the inverse document frequency of a term."""
        count = self.document_frequency.get(term, 0)
        total = len(self.articles)
        return math.log(1 + (total - count + 0.5) / (count + 0.5))

    def score_document(self, query_tokens: list[str], index: int) -> float:
        """Return the BM25 score of one article for a set of query terms."""
        frequencies = self.documents[index]
        length = self.lengths[index]
        total = 0.0

        for term in set(query_tokens):
            frequency = frequencies.get(term, 0)
            if frequency == 0:
                continue
            denominator = frequency + self.k1 * (
                1 - self.b + self.b * length / self.average_length
            )
            total += self.idf(term) * (frequency * (self.k1 + 1)) / denominator

        return total

    def search(self, query: Query, top_k: int = 5) -> list[ScoredArticle]:
        """Return the highest scoring articles for a query."""
        tokens = content_tokens(query.text)
        if not tokens:
            return []

        scored = [
            ScoredArticle(
                article=article,
                score=self.score_document(tokens, index),
                lexical_score=self.score_document(tokens, index),
                matched_terms=tuple(sorted(set(tokens) & set(self.documents[index]))),
            )
            for index, article in enumerate(self.articles)
        ]
        scored.sort(key=lambda item: item.score, reverse=True)
        return [item for item in scored if item.score > 0][:top_k]


class DenseRetriever:
    """TF-IDF vectors with cosine similarity.

    The vector space is built over word unigrams, word bigrams, and
    character n-grams. The n-grams are what let a question about "hair cut"
    requirements reach an article that says "haircut".
    """

    def __init__(self, articles: list[Article]) -> None:
        self.articles = articles
        self.vocabulary: dict[str, int] = {}
        self.rows: list[dict[int, float]] = []
        self.norms: list[float] = []

        documents: list[dict[str, int]] = []
        for article in articles:
            counts: Counter[str] = Counter()
            words = content_tokens(
                f"{article.title} {article.section} {' '.join(article.tags)} {article.text}"
            )
            counts.update(words)
            counts.update(f"{a}_{b}" for a, b in zip(words, words[1:]))
            counts.update(character_ngrams(article.text, 4))
            documents.append(counts)

        for counts in documents:
            for term in counts:
                self.vocabulary.setdefault(term, len(self.vocabulary))

        document_frequency: Counter[str] = Counter()
        for counts in documents:
            document_frequency.update(counts.keys())

        total = max(1, len(documents))
        idf = {
            term: math.log((total + 1) / (document_frequency[term] + 1)) + 1.0
            for term in self.vocabulary
        }

        for counts in documents:
            row: dict[int, float] = {}
            for term, frequency in counts.items():
                # Sublinear term frequency stops a word that repeats many
                # times in one article from dominating the vector.
                weight = (1 + math.log(frequency)) * idf[term]
                row[self.vocabulary[term]] = weight
            self.rows.append(row)
            self.norms.append(math.sqrt(sum(value * value for value in row.values())))

    def _vector(self, query: Query) -> dict[int, float]:
        """Build the TF-IDF vector of a query."""
        words = content_tokens(query.text)
        counts: Counter[str] = Counter()
        counts.update(words)
        counts.update(f"{a}_{b}" for a, b in zip(words, words[1:]))
        counts.update(character_ngrams(query.text, 4))

        vector: dict[int, float] = {}
        for term, frequency in counts.items():
            index = self.vocabulary.get(term)
            if index is None:
                continue
            weight = (1 + math.log(frequency))
            vector[index] = weight
        return vector

    def search(self, query: Query, top_k: int = 5) -> list[ScoredArticle]:
        """Return the highest scoring articles for a query."""
        vector = self._vector(query)
        if not vector:
            return []

        norm = math.sqrt(sum(value * value for value in vector.values()))
        if norm == 0:
            return []

        scored: list[ScoredArticle] = []
        for index, article in enumerate(self.articles):
            row = self.rows[index]
            dot = 0.0
            for term_index, weight in vector.items():
                other = row.get(term_index)
                if other:
                    dot += weight * other
            if dot == 0:
                continue
            score = dot / (norm * self.norms[index]) if self.norms[index] else 0.0
            scored.append(
                ScoredArticle(
                    article=article,
                    score=score,
                    dense_score=score,
                    matched_terms=tuple(
                        sorted(set(content_tokens(query.text)) & article.token_set())
                    ),
                )
            )

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]


class HybridRetriever:
    """Reciprocal Rank Fusion over the lexical and dense retrievers.

    Rank fusion is used rather than a weighted sum of scores because the two
    retrievers' scores are not on a comparable scale. Fusing their rankings
    avoids having to calibrate one against the other, and it is robust when
    one retriever is confidently wrong.
    """

    def __init__(
        self,
        articles: list[Article],
        rrf_k: int = 60,
        lexical_weight: float = 1.0,
        dense_weight: float = 1.0,
    ) -> None:
        self.articles = articles
        self.rrf_k = rrf_k
        self.lexical_weight = lexical_weight
        self.dense_weight = dense_weight
        self.lexical = LexicalRetriever(articles)
        self.dense = DenseRetriever(articles)
        self._by_id = {article.article_id: article for article in articles}

    def search(self, query: Query, top_k: int = 5) -> list[Evidence]:
        """Return the fused top articles for a query."""
        candidates = max(top_k * 4, 20)

        lexical = self.lexical.search(query, top_k=candidates)
        dense = self.dense.search(query, top_k=candidates)

        fused: dict[str, float] = {}
        lexical_scores: dict[str, float] = {}
        dense_scores: dict[str, float] = {}
        matched: dict[str, tuple[str, ...]] = {}

        for rank, item in enumerate(lexical, start=1):
            key = item.article.article_id
            fused[key] = fused.get(key, 0.0) + self.lexical_weight / (
                self.rrf_k + rank
            )
            lexical_scores[key] = item.score
            matched.setdefault(key, item.matched_terms)

        for rank, item in enumerate(dense, start=1):
            key = item.article.article_id
            fused[key] = fused.get(key, 0.0) + self.dense_weight / (self.rrf_k + rank)
            dense_scores[key] = item.score
            terms = set(matched.get(key, ())) | set(item.matched_terms)
            matched[key] = tuple(sorted(terms))

        ranked = sorted(fused.items(), key=lambda pair: pair[1], reverse=True)

        evidence: list[Evidence] = []
        for position, (article_id, score) in enumerate(ranked[:top_k], start=1):
            article = self._by_id[article_id]
            evidence.append(
                Evidence(
                    article=article,
                    score=score,
                    lexical_score=lexical_scores.get(article_id, 0.0),
                    dense_score=dense_scores.get(article_id, 0.0),
                    rank=position,
                    matched_terms=matched.get(article_id, ()),
                )
            )
        return evidence


def build_retriever(
    articles: list[Article],
    strategy: str = "hybrid",
) -> LexicalRetriever | DenseRetriever | HybridRetriever:
    """Build the retriever named by a strategy string."""
    if strategy == "bm25":
        return LexicalRetriever(articles)
    if strategy == "dense":
        return DenseRetriever(articles)
    if strategy == "hybrid":
        return HybridRetriever(articles)
    raise ValueError(f"Unknown retrieval strategy: {strategy}")
