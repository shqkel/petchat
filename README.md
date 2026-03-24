# PetChat - 반려동물 쇼핑몰 상품 추천 챗봇

반려동물 쇼핑몰을 위한 AI 상품 추천/검색 챗봇입니다.
사용자 질문을 자동 분류하여 반려동물 일반 질문에는 LLM이 직접 답변하고, 상품 추천 질문에는 하이브리드 검색(SQL + Vector) 기반 RAG로 응답합니다.

## 아키텍처

### 전체 시스템 구조

```mermaid
graph TB
    User([사용자]) -->|POST /chat| API[FastAPI Server]
    API --> Graph[LangGraph Pipeline]
    Graph --> IC{Intent Classifier<br/>LLM 의도 분류}
    IC -->|pet_qa| PQ[Pet QA Node<br/>LLM 직답]
    IC -->|product_recommend| PS[Product Search Node]
    PS --> SQL[SQL Search<br/>ILIKE 키워드]
    PS --> VEC[Vector Search<br/>pgvector cosine]
    SQL --> RRF[RRF 리랭킹<br/>k=60]
    VEC --> RRF
    RRF --> RAG[RAG Response Node<br/>검색결과 + LLM 응답생성]
    PQ --> RES([최종 응답])
    RAG --> RES

    subgraph Database
        PG[(PostgreSQL 16<br/>+ pgvector)]
    end
    SQL --> PG
    VEC --> PG

    subgraph OpenAI API
        EMB[text-embedding-3-small]
        LLM[gpt-4o-mini]
    end
    IC --> LLM
    PQ --> LLM
    RAG --> LLM
    VEC --> EMB

    style IC fill:#f9d71c,stroke:#333,color:#333
    style RRF fill:#4ecdc4,stroke:#333,color:#333
    style RAG fill:#ff6b6b,stroke:#333,color:#fff
    style PQ fill:#95e1d3,stroke:#333,color:#333
```

### LangGraph 그래프 구조

```mermaid
stateDiagram-v2
    [*] --> intent_classifier

    state intent_classifier <<choice>>
    intent_classifier --> pet_qa : intent = "pet_qa"
    intent_classifier --> product_search : intent = "product_recommend"

    pet_qa --> [*] : LLM 직답 반환

    product_search --> rag_response : search_results 전달
    rag_response --> [*] : RAG 응답 반환

    state product_search {
        [*] --> sql_search
        [*] --> vector_search
        sql_search --> rrf_reranking
        vector_search --> rrf_reranking
        rrf_reranking --> [*]
    }
```

### 상태 흐름 (ChatState)

```mermaid
graph LR
    A["{ query }"] -->|intent_classifier| B["{ query, intent }"]
    B -->|"pet_qa (intent=pet_qa)"| C1["{ query, intent, response }"]
    B -->|"product_search (intent=product_recommend)"| C2["{ query, intent, search_results }"]
    C2 -->|rag_response| D["{ query, intent, search_results, response }"]

    style A fill:#e0e0e0,stroke:#333
    style C1 fill:#95e1d3,stroke:#333
    style D fill:#ff6b6b,stroke:#333,color:#fff
```

### 하이브리드 검색 상세

```mermaid
graph LR
    Q[사용자 쿼리] --> S[SQL Search<br/>ILIKE 매칭]
    Q --> E[Embedding API] --> V[Vector Search<br/>cosine similarity]
    S -->|"rank 1,2,3..."| RRF["RRF Fusion<br/>score = Σ 1/(k+rank)"]
    V -->|"rank 1,2,3..."| RRF
    RRF -->|Top-K 정렬| R[최종 검색 결과]

    style RRF fill:#4ecdc4,stroke:#333,color:#333
```

## 기술 스택

| 구분 | 기술 |
|------|------|
| API 서버 | FastAPI |
| 챗봇 파이프라인 | LangGraph (조건부 분기 그래프) |
| LLM | OpenAI gpt-4o-mini |
| 임베딩 | OpenAI text-embedding-3-small (1536차원) |
| DB | PostgreSQL 16 + pgvector |
| ORM | SQLModel (동기) |
| 테스트 | pytest (46 test cases) |

## 프로젝트 구조

```
pet-chat/
├── app/
│   ├── main.py              # FastAPI 엔드포인트 (POST /chat, GET /health)
│   ├── database.py           # SQLModel DB 연결
│   ├── models.py             # Product, Review 테이블 모델
│   ├── embedding.py          # OpenAI 임베딩 유틸
│   ├── seed.py               # 샘플 데이터 생성 (상품 50건, 리뷰 50건)
│   ├── search/
│   │   ├── sql_search.py     # SQL ILIKE 키워드 검색
│   │   ├── vector_search.py  # pgvector 코사인 유사도 검색
│   │   └── hybrid.py         # RRF 리랭킹 하이브리드 검색
│   └── graph/
│       ├── state.py          # LangGraph 상태 스키마
│       ├── nodes.py          # 그래프 노드 (intent분류, pet응답, 검색, RAG)
│       └── builder.py        # 그래프 조립 및 컴파일
├── tests/
│   ├── test_models.py        # DB 모델 테스트 (7건)
│   ├── test_search.py        # 검색 기능 테스트 (7건)
│   ├── test_graph.py         # LangGraph 파이프라인 테스트 (5건)
│   ├── test_api.py           # FastAPI E2E 테스트 (5건)
│   └── test_rag.py           # RAG 종합 테스트 (22건)
├── docs/
│   └── implementation-plan.md
├── pyproject.toml
├── docker-compose.yml
├── .env
└── .gitignore
```

## 설치 및 실행

### 사전 요구사항

- Python 3.12+
- PostgreSQL 16 + pgvector 확장
- OpenAI API Key

### 1. DB 준비

기존 PostgreSQL이 있는 경우:
```bash
# pgvector 확장 활성화 (앱 시작 시 자동으로도 처리됨)
psql -U postgres -d vectordb -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

Docker로 새로 띄우는 경우:
```bash
docker-compose up -d
```

### 2. 환경변수 설정

`.env` 파일을 수정합니다:
```env
DATABASE_URL=postgresql://postgres:1234@localhost:5432/vectordb
OPENAI_API_KEY=sk-your-api-key-here
OPENAI_MODEL=gpt-4o-mini
```

### 3. 의존성 설치

```bash
pip install -e ".[dev]"
```

### 4. 샘플 데이터 생성

```bash
python -m app.seed
```

상품 50건(7개 카테고리), 리뷰 50건이 생성되며 각각 임베딩 벡터가 함께 저장됩니다.

### 5. 서버 실행

```bash
uvicorn app.main:app --reload
```

서버가 `http://localhost:8000`에서 시작됩니다.

## API 사용법

### POST /chat

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "강아지 간식 추천해줘"}'
```

응답 예시:
```json
{
  "query": "강아지 간식 추천해줘",
  "intent": "product_recommend",
  "response": "강아지 간식으로 추천드리는 제품들입니다:\n\n1. **동결건조 닭가슴살 트릿** - 12,000원\n   100% 국내산 닭가슴살...",
  "search_results": [
    {
      "id": 12,
      "name": "동결건조 닭가슴살 트릿",
      "category": "간식",
      "pet_type": "강아지",
      "price": 12000,
      "description": "100% 국내산 닭가슴살 동결건조 간식..."
    }
  ]
}
```

### GET /health

```bash
curl http://localhost:8000/health
# {"status": "ok"}
```

### Swagger UI

`http://localhost:8000/docs`에서 대화형 API 문서를 확인할 수 있습니다.

## 핵심 구현 상세

### Intent Classifier

LLM이 사용자 질문을 두 가지로 분류합니다:
- **pet_qa** — 반려동물 건강, 훈련, 생활, 질병 등 일반 질문 → LLM 직답
- **product_recommend** — 상품 추천, 검색, 비교, 구매 관련 질문 → 하이브리드 검색 + RAG

### 하이브리드 검색 (SQL + Vector → RRF)

두 가지 검색을 병렬 수행한 후 RRF(Reciprocal Rank Fusion)로 결합합니다:

| 검색 방식 | 대상 | 특징 |
|-----------|------|------|
| SQL 검색 | name, description, category, pet_type | ILIKE 키워드 매칭 |
| Vector 검색 | embedding 컬럼 | 코사인 유사도 (pgvector) |

**RRF 공식:**
```
score(d) = Σ 1/(k + rank_i)   (k=60)
```

각 검색 결과에서의 순위를 RRF 공식으로 통합하여 최종 순위를 결정합니다.

### LangGraph 파이프라인

위 [LangGraph 그래프 구조](#langgraph-그래프-구조) 다이어그램 참조.

- `StateGraph(ChatState)`로 4개 노드와 조건부 엣지를 정의
- `add_conditional_edges`로 `intent` 값에 따른 분기 (`pet_qa` / `product_recommend`)
- 각 노드는 `ChatState`를 입력받아 갱신된 상태를 반환
- `product_search` 내부에서 SQL/Vector 검색을 동시 수행 후 RRF로 결합

### DB 스키마

**Product (상품)**

| 컬럼 | 타입 | 설명 |
|------|------|------|
| id | Integer PK | 자동증가 |
| name | String(200) | 상품명 |
| category | String(50) | 사료, 간식, 장난감, 건강, 위생, 의류, 용품 |
| pet_type | String(20) | 강아지, 고양이, 공용 |
| price | Integer | 가격(원) |
| description | Text | 상품 설명 |
| embedding | Vector(1536) | text-embedding-3-small |

**Review (리뷰)**

| 컬럼 | 타입 | 설명 |
|------|------|------|
| id | Integer PK | 자동증가 |
| product_id | Integer FK | Product 외래키 |
| author | String(50) | 작성자 |
| rating | Float | 평점 (1.0~5.0) |
| content | Text | 리뷰 내용 |
| embedding | Vector(1536) | text-embedding-3-small |

## 테스트

### 전체 테스트 실행

```bash
pytest tests/ -v
```

### 테스트 구성 (46건)

| 파일 | 건수 | 검증 대상 |
|------|------|-----------|
| `test_models.py` | 7 | DB 모델 CRUD, 임베딩, 관계, 카테고리/pet_type |
| `test_search.py` | 7 | SQL/Vector/Hybrid 검색 동작, RRF 계산 정확도 |
| `test_graph.py` | 5 | Intent 분류, 전체 파이프라인, 한국어 응답 |
| `test_api.py` | 5 | /chat, /health 엔드포인트, 응답 스키마 |
| `test_rag.py` | 22 | RAG 종합 (아래 상세) |

### RAG 테스트 상세 (22건)

4가지 축으로 검증:

**검색 품질 (5건)** — 정확/의미적 매칭, pet_type 필터링, 교차 카테고리, 가격 민감도

**응답 충실도 (4건)** — 상품명 포함 여부, 가격 정확성, 환각 방지, 추천 이유 포함

**경계 케이스 (7건)** — 빈 검색결과, 모호한 쿼리, 복합 조건, 긴 쿼리, 혼합 의도, 특수문자, 단일 결과

**파이프라인 무결성 (6건)** — 상태 전파, 스키마 검증, 검색→RAG 연결, 한국어 응답, 상태 오염 방지
