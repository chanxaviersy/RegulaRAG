# RegulaRAG

**Retrieval-augmented question answering over financial regulations, with citations and faithfulness checking.**

A compliance analyst asks a question — *"What is the equity position limit in
contracts for clearing member firms?"* — and gets back the number, the
sentence that states it, and the citation that says which rule it came from.
When the evidence does not support an answer, the system says so rather than
guessing.

The system is extractive by design. It never paraphrases: every claim it
makes is a verbatim span of the regulation text, and the answer carries the
offsets of those spans so a reviewer can verify them against the source.

```text
$ regulrag ask "What is the equity position limit in contracts for clearing member firms?"

6,947,500

Support: A covered participant must not establish or maintain a net position in
equity exceeding 6,947,500 contracts on a designated contract market. A covered
participant must collect initial margin equal to at least 17.5% of the market value
of any equity position.

Citations:
  REG-EX-101 § Position Limits (1) [REG-EX-101-ART-01] (SEC)

Confidence: 0.358   Grounded: True
```

---

## 繁體中文（香港）

**針對金融法規嘅檢索增強問答系統，附帶引證同忠實度檢查。**

合規分析員問一個問題 —— 「*結算會員喺清算合約嘅持倉上限係幾多？*」—— 系統會回傳數值、寫出呢個數值嘅句子，同埋指出係邊條規則寫明咗。當證據唔足以支撐一個答案，系統會老實話唔知，而唔係靠估。

系統刻意採用抽取式設計，永遠唔會改寫原文：每一句陳述都係法規文本嘅逐字片段，而且答案會附帶呢啲片段喺原文嘅位置，讓覆核人可以對返原文核對。

```text
$ regulrag ask "What is the equity position limit in contracts for clearing member firms?"

6,947,500

Support: A covered participant must not establish or maintain a net position in
equity exceeding 6,947,500 contracts on a designated contract market. A covered
participant must collect initial margin equal to at least 17.5% of the market value
of any equity position.

Citations:
  REG-EX-101 § Position Limits (1) [REG-EX-101-ART-01] (SEC)

Confidence: 0.358   Grounded: True
```

**點解要做呢個專案**

檢索增強生成通常只用「答案啱唔啱」去評估，但喺受規管嘅場景，真正要處理嘅失效模式係：答案行文流暢、數值亦都啱，引用嘅規則卻根本無寫過呢件事。

呢個專案將引證同忠實度當成一級輸出，每個答案都會分開報告四樣嘢：

| 輸出 | 回答緊嘅問題 |
|---|---|
| `text` | 答案係咩？ |
| `supporting_text` | 呢個答案係由法規入面邊啲字眼衍生？ |
| `citations` | 答案建基於邊一條？ |
| `faithfulness` | 引述嘅片段係咪真係出現喺所引用嘅條文入面？ |

一個引用咗錯誤條文、但數值啱嘅答案，喺呢套評估入面會拎到差成績 —— 呢個正正就係重點。

**評估結果**

喺保留作測試嘅分割上量度。分割係按法規做，唔會有同一份法規同時出現喺兩邊 —— 因為同一份法規嘅條文共用模板同詞彙，如果按問題分割，近似重複嘅內容就會同時出現喺兩邊。

| 指標 | 混合檢索 | 只有 BM25 | 只有稠密檢索 |
|---|---|---|---|
| 答案 exact match | **0.86** | 0.86 | 0.86 |
| 答案 token F1 | **0.86** | 0.84 | 0.86 |
| 檢索 recall@5 | **0.98** | 0.98 | 0.98 |
| 檢索 MRR | **0.91** | 0.90 | 0.88 |
| 忠實度 | **1.00** | 1.00 | 1.00 |
| 引證 precision | 0.49 | 0.50 | 0.53 |
| 引證 recall | 0.50 | 0.52 | 0.53 |

**常用指令**

```bash
regulrag ask "..."        # 提問
regulrag search "..."     # 純檢索
regulrag regulations      # 列出語料庫入面嘅法規
regulrag evaluate         # 跑內置評估
```

---

## Why this project exists

Retrieval-augmented generation is usually evaluated on whether the answer
text is right. That misses the failure mode that matters in a regulated
setting: an answer that is fluently worded, contains the right number, and
cites a rule that does not say that.

This project treats citation and faithfulness as first-class outputs. Every
answer reports four things separately:

| Output | Question it answers |
|---|---|
| `text` | What is the answer? |
| `supporting_text` | Which words in the regulation is it drawn from? |
| `citations` | Which article does it rest on? |
| `faithfulness` | Do the quoted spans actually appear in the cited article? |

A system that states a correct number from the wrong article scores badly
here, which is the point.

---

## Architecture

```text
┌──────────────┐   ┌───────────────┐   ┌────────────────┐   ┌─────────────┐
│   Question   │──▶│   Retrieval   │──▶│    Synthesis   │──▶│    Answer   │
│              │   │               │   │                │   │             │
│ instrument   │   │ BM25 (lexical)│   │ sentence       │   │ text        │
│ segment      │   │ TF-IDF (dense)│   │ selection      │   │ supporting  │
│ duty/focus   │   │ RRF fusion    │   │ span extraction│   │ citations   │
│ kind         │   │               │   │ grounding check│   │ spans       │
└──────────────┘   └───────────────┘   └────────────────┘   └─────────────┘
```

### Retrieval

Two retrievers are built and fused with Reciprocal Rank Fusion.

**`LexicalRetriever`** scores articles with Okapi BM25. BM25 is a good fit
for regulations because a compliance question reuses the regulatory
vocabulary, and BM25 rewards a term that is rare in the corpus and frequent
in the document. Plain term frequency would let a long article win by
being long.

**`DenseRetriever`** scores articles with a TF-IDF vector space and cosine
similarity, over word unigrams, word bigrams, and character n-grams. The
n-grams are what let a question about *hair cut* requirements reach an
article that says *haircut*. Term frequency is sublinear, so a word that
repeats many times in one article does not dominate its vector.

**`HybridRetriever`** fuses the two rankings with RRF rather than a weighted
sum of scores. The two score scales are not comparable, so fusing rankings
avoids having to calibrate one against the other, and it degrades
gracefully when one retriever is confidently wrong.

### Synthesis

The synthesiser works in three steps.

1. **Select.** Every sentence of every retrieved article is scored against
   the question's terms. The scope sentence that opens every article is
   scored to zero: it repeats the market segment, so it looks relevant, but
   it never states a rule.

2. **Extract.** The answer is the precise span within the selected
   sentence — the threshold value, the duty, or the scope statement. A
   threshold's value is read from the article's structured thresholds rather
   than parsed out of the sentence, because a single sentence can state two
   thresholds and picking the wrong one would state the wrong rule.

3. **Ground.** The answer is checked against the question's kind. A
   threshold question must be answered by a quantified sentence; a scope
   question must be answered by a sentence that states a duty. When the
   check fails, or the confidence is too low, the system abstains.

### The focus field

The single most important design decision is that a question names the
specific rule it asks about.

A question like *"Does the equity article require the participant to
comply?"* is unanswerable, because every equity article imposes some
duty. No retriever can pick one, and no summariser can either. The
question instead names the duty — *"the initial margin collection"* — and
the market segment, so exactly one article answers it.

The same applies to thresholds. An article reports several figures, so the
question names which one it wants. This is not a workaround; it is how
compliance questions are actually asked, and designing the system around it
is what makes retrieval and synthesis precise.

### Free-text questions

The evaluation set is generated, so every question in it arrives with its
kind, its scope and its focus already set. A deployed system never has
that. `regulrag.query` reads those annotations out of the question
itself, so the same pipeline serves a typed question.

The analysis is cue-based. The question is matched against phrase tables
for each query kind, each instrument, each authority and each duty, and
the longest matching cue wins. Two rules keep it honest:

- **Cues match on word boundaries.** A cue for "fine" does not match the
  word "define", which would turn a definition question into a penalty
  question.
- **A cue that names a duty is used, but only a duty the corpus knows
  about.** A wrong focus is worse than no focus: it would send the
  synthesiser looking for the wrong rule with confidence.

Two questions need the order of the checks to be right.

*"What is the initial margin rate for futures?"* names a threshold band,
an instrument and a duty. It is a threshold question, so the answer is the
number the futures article reports, not a sentence about margin in
general.

*"Which firms are covered by the net capital rule?"* also names a
threshold band, but it asks who is covered. The answer is a set of firms,
so scope is checked before threshold.

The scope the question names is applied to the retrieved articles as a
score adjustment rather than as a filter. A filter returns nothing when
the inference is wrong, and a question that returns nothing is worse than
a question that returns the right answer second. The adjustment is large
enough that a matching article always sorts ahead of a non-matching one,
and the unmatched articles stay available as a fallback.

---

## Results

Measured on a held-out split of the corpus. The split is by regulation, so
no regulation appears on both sides — articles of one regulation share
templates and vocabulary, and a question-level split would put
near-duplicates on both sides.

| Metric | Hybrid | BM25 only | Dense only |
|---|---|---|---|
| Answer exact match | **0.86** | 0.86 | 0.86 |
| Answer token F1 | **0.86** | 0.84 | 0.86 |
| Retrieval recall@5 | **0.98** | 0.98 | 0.98 |
| Retrieval MRR | **0.91** | 0.90 | 0.88 |
| Faithfulness | **1.00** | 1.00 | 1.00 |
| Citation precision | 0.49 | 0.50 | 0.53 |
| Citation recall | 0.50 | 0.52 | 0.53 |

The three strategies retrieve the same articles almost as often, because the
questions name the rule they ask about and all three retrievers can match
that name. They differ in how the article is *ordered*, and the hybrid
ordering is the one that puts the article the question is about first. The
answer scores barely move because the synthesiser identifies the rule
directly rather than by following the ranking.

Faithfulness is 1.00 by construction, and that is the honest reading: the
synthesiser quotes the corpus rather than generating prose, so a quoted span
either is in the article or the answer is rejected. The metric is still
worth reporting, because it is what proves the quoting is happening, and a
change to the synthesiser that introduced generation would show up here
immediately.

Citation precision and recall sit near 0.5 for a structural reason: many
articles state the same rule. A question about the initial margin duty is
answered by an article that states it, and the corpus contains several such
articles. The system cites the article it drew the answer from and the
others that corroborate it, and the metric charges for both.

---

## The corpus

17 regulations and 97 articles, generated from structured templates so that
every article has known obligations, thresholds, and status.

| | |
|---|---|
| Regulations | 17 |
| Articles | 97 |
| In force | 65 |
| Superseded | 17 |
| Proposed | 15 |
| Recorded thresholds | 87 |
| Average article length | 61 words |

Each article records its regulator, its instrument, its market segment, its
obligations, its thresholds, its effective date, and its status. Superseded
and proposed articles are still retrieved and reported, but they are never
used to ground a definitive answer: a proposed rule has no force, and a
superseded rule may state a limit that no longer applies.

The regulations are modelled on the shape of real market-conduct rules —
position limits, margin requirements, disclosure obligations, supervisory
expectations. **The identifiers, thresholds, and figures are synthetic.**

---

## Usage

### Install

```bash
git clone https://github.com/chanxaviersy/RegulaRAG.git
cd RegulaRAG
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Command line

```bash
# Answer a question
regulrag ask "What is the equity initial margin rate for clearing member firms?"

# See what a question retrieves, without answering it
regulrag search "net capital requirement"

# List the corpus
regulrag regulations

# Score the pipeline and write the artifacts
regulrag evaluate --strategy hybrid --show-cases
```

The `ask` command takes `--kind`, `--instrument`, `--authority`, `--top-k`,
and `--json`. Each of the first three is inferred from the wording when it
is not given, so the plain form above already answers a threshold
question with a number. Pass them explicitly to override the inference.

### HTTP service

```bash
uvicorn regulrag.server:app --reload
```

```bash
# Answer a question
curl -X POST http://localhost:8000/answer \
  -H 'Content-Type: application/json' \
  -d '{"question": "What is the equity haircut rate for clearing member firms?"}'

# Inspect the corpus
curl http://localhost:8000/regulations

# Check readiness
curl http://localhost:8000/health
```

The response carries the answer, the supporting quotation, the citations,
the evidence with its scores, and the quoted spans with their offsets.

```json
{
  "question": "What is the equity haircut rate for clearing member firms?",
  "answer": "3.4%",
  "supporting_text": "A covered participant must apply a haircut of 3.4% to any collateral that is pledged against an equity obligation and that is not a recognised government security.",
  "citations": ["REG-EX-201 § Haircut Application (1) [REG-EX-201-ART-01] (SEC)"],
  "confidence": 0.812,
  "grounded": true,
  "abstained": false,
  "evidence": [
    {
      "article_id": "REG-EX-201-ART-01",
      "citation": "REG-EX-201 § Haircut Application (1) [REG-EX-201-ART-01] (SEC)",
      "score": 0.0328,
      "rank": 1
    }
  ],
  "spans": [
    {
      "article_id": "REG-EX-201-ART-01",
      "text": "A covered participant must apply a haircut of 3.4% to any collateral that is pledged against an equity obligation and that is not a recognised government security.",
      "start": 91,
      "end": 270
    }
  ]
}
```

### As a library

```python
from regulrag.domain import Query, QueryKind
from regulrag.pipeline import build_pipeline

pipeline = build_pipeline()
answer = pipeline.answer(
    Query(
        text="What is the equity position limit in contracts for clearing member firms?",
        kind=QueryKind.THRESHOLD,
    )
)

print(answer.text)
print(answer.citations)
```

---

## Project layout

```text
RegulaRAG/
├── regulrag/
│   ├── __init__.py     Public types
│   ├── domain.py       Articles, queries, evidence, answers
│   ├── corpus.py       Regulation and article generator
│   ├── qgen.py         Question generation with exact answer offsets
│   ├── query.py        Inference of kind, scope and focus from free text
│   ├── retrieval.py    BM25, TF-IDF, and RRF hybrid retrievers
│   ├── scoping.py      Scope adjustment applied to retrieved articles
│   ├── synthesis.py    Sentence selection, span extraction, grounding
│   ├── evaluation.py   Exact match, F1, citation and retrieval metrics
│   ├── pipeline.py     End-to-end pipeline and evaluation
│   ├── api.py          FastAPI routes and schemas
│   ├── server.py       Application factory
│   ├── cli.py          Command line interface
│   └── evaluate.py     Evaluation entry point
├── tests/
│   ├── test_corpus.py     Corpus generation and its invariants
│   ├── test_qgen.py       Question generation and answer offsets
│   ├── test_query.py      Free-text question analysis
│   ├── test_retrieval.py  The three retrievers and their fusion
│   ├── test_scoping.py    Scope adjustment
│   ├── test_synthesis.py  Span extraction and grounding
│   ├── test_pipeline.py   Metrics and the end-to-end pipeline
│   └── test_api.py        HTTP interface
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Design notes

### Why extractive synthesis

A generative synthesiser would read better. It would also be unable to
promise that its answer is in the regulation text, which is the only
promise that matters here. Quoting the corpus makes the answer checkable,
and it makes faithfulness a property of the architecture rather than a
metric that has to be watched.

### Why the system abstains

Abstention is not a failure mode to be minimised; it is a feature. A
compliance system that answers every question confidently is more dangerous
than one that says "I could not find a rule for this". The grounding check
rejects an answer whose evidence does not bear on the question, and the
confidence threshold rejects an answer that is technically grounded but
weakly supported.

### Why the corpus is synthetic

The regulations are synthetic so that the project is reproducible offline
and so that every answer has a known ground truth. The trade-off is that
the corpus is easier than the real thing: real regulations cross-reference
each other, carry amendments, and are written in prose that does not
repeat a structure. The techniques here — question focus, threshold
disambiguation, rank fusion, faithfulness checking — are the ones that
transfer.

### What this project does not do

It does not use a language model. The question-and-answer pairs are
generated from templates, the retrieval is lexical and vector-based, and the
synthesis is span selection. That is a deliberate constraint: the project
has to run from a fresh checkout with no model download and no API key,
and every component has to be inspectable.

---

## Development

```bash
pip install -r requirements.txt
pytest                     # 154 tests
regulrag evaluate --show-cases
```

The test suite covers the corpus invariants, question generation, the three
retrievers, span extraction and grounding, the metrics, the end-to-end
pipeline, and the HTTP interface.

---

## License

MIT. See [LICENSE](LICENSE).
