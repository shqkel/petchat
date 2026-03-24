# 반려동물 쇼핑몰 추천 챗봇 - 구현 계획서

## 개요
반려동물 쇼핑몰 상품 추천/검색 챗봇. FastAPI + LangGraph 기반.
사용자 질문을 분류하여 반려동물 일반 질문은 LLM 직답, 상품 추천은 하이브리드 검색(SQL+Vector) → RRF 리랭킹 → RAG 응답 생성.

## 환경

| 항목 | 값 |
|------|-----|
| Python | 3.12 |
| DB | PostgreSQL 16 + pgvector (Docker: pgvector-lab) |
| DB URL | `postgresql://postgres:1234@localhost:5432/vectordb` |
| ORM | SQLModel (동기) |
| LLM | OpenAI gpt-4o-mini |
| Framework | FastAPI + LangGraph |

## 프로젝트 구조

```
pet-chat/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI 앱 + 엔드포인트
│   ├── database.py           # SQLModel DB 연결
│   ├── models.py             # Product, Review 테이블 모델
│   ├── seed.py               # 샘플 데이터 50건씩 INSERT
│   ├── embedding.py          # OpenAI 임베딩 생성 유틸
│   ├── search/
│   │   ├── __init__.py
│   │   ├── sql_search.py     # SQL 키워드 검색
│   │   ├── vector_search.py  # pgvector 유사도 검색
│   │   └── hybrid.py         # RRF 리랭킹 + 하이브리드 결합
│   └── graph/
│       ├── __init__.py
│       ├── state.py          # LangGraph 상태 정의
│       ├── nodes.py          # 각 노드 (intent분류, pet응답, 검색, RAG)
│       └── builder.py        # 그래프 조립
├── tests/
│   ├── __init__.py
│   ├── test_models.py        # DB 모델 테스트
│   ├── test_search.py        # 검색 기능 테스트
│   ├── test_graph.py         # LangGraph 파이프라인 테스트
│   └── test_api.py           # FastAPI 엔드포인트 E2E 테스트
├── docs/
│   └── implementation-plan.md
├── pyproject.toml
├── .env
└── .gitignore
```

## 구현 단계 (체크리스트)

### Phase 1: 기반 설정
- [x] 1-1. pyproject.toml 의존성 정의
- [x] 1-2. .env 환경변수 파일
- [x] 1-3. pip install 실행

### Phase 2: DB 모델 및 데이터
- [x] 2-1. `app/database.py` — SQLModel 엔진 + 세션
- [x] 2-2. `app/models.py` — Product 테이블 (id, name, category, pet_type, price, description, embedding)
- [x] 2-3. `app/models.py` — Review 테이블 (id, product_id, rating, content, embedding)
- [x] 2-4. pgvector 확장 활성화 + 테이블 생성
- [x] 2-5. `app/embedding.py` — OpenAI text-embedding-3-small 래퍼
- [x] 2-6. `app/seed.py` — 샘플 데이터 50건씩 생성 + 임베딩 저장
- [x] 2-7. seed 실행 및 데이터 확인

### Phase 3: 검색 엔진
- [x] 3-1. `app/search/sql_search.py` — ILIKE 키워드 검색 (name, description, category 대상)
- [x] 3-2. `app/search/vector_search.py` — pgvector cosine similarity 검색
- [x] 3-3. `app/search/hybrid.py` — 두 결과를 RRF(Reciprocal Rank Fusion)로 리랭킹

### Phase 4: LangGraph 챗봇 파이프라인
- [x] 4-1. `app/graph/state.py` — 상태 스키마 (query, intent, search_results, response)
- [x] 4-2. `app/graph/nodes.py` — intent_classifier 노드 (pet_qa / product_recommend 분류)
- [x] 4-3. `app/graph/nodes.py` — pet_qa 노드 (LLM 직답)
- [x] 4-4. `app/graph/nodes.py` — product_search 노드 (하이브리드 검색 호출)
- [x] 4-5. `app/graph/nodes.py` — rag_response 노드 (검색 결과 + LLM 응답 생성)
- [x] 4-6. `app/graph/builder.py` — 그래프 조립 (조건부 분기)

### Phase 5: API 엔드포인트
- [x] 5-1. `app/main.py` — POST /chat 엔드포인트
- [x] 5-2. `app/main.py` — 앱 시작 시 DB 초기화

### Phase 6: 테스트
- [x] 6-1. `tests/test_models.py` — DB 모델 CRUD 테스트 (7 passed)
- [x] 6-2. `tests/test_search.py` — SQL/Vector/Hybrid 검색 테스트 (7 passed)
- [x] 6-3. `tests/test_graph.py` — intent 분류 + 파이프라인 테스트 (5 passed)
- [x] 6-4. `tests/test_api.py` — /chat 엔드포인트 E2E 테스트 (5 passed)
- [x] 6-5. 전체 테스트 실행 및 통과 확인 (24/24 passed)

## 핵심 설계

### Intent Classifier
```
사용자 질문 → LLM 분류 → "pet_qa" | "product_recommend"
```
- 반려동물 건강, 훈련, 생활 등 일반 질문 → pet_qa
- 상품 추천, 검색, 비교 등 → product_recommend

### 하이브리드 검색 + RRF
```
query → [SQL 검색] ──┐
                      ├→ RRF 리랭킹 → Top-K 결과
query → [Vector 검색] ┘
```
- **SQL 검색**: 키워드 ILIKE 매칭 (name, description, category)
- **Vector 검색**: 쿼리 임베딩 ↔ 상품 임베딩 cosine similarity
- **RRF 공식**: `score = Σ 1/(k + rank_i)` (k=60)

### LangGraph 플로우
```
START → intent_classifier → [pet_qa?] → pet_qa_node → END
                           → [product?] → product_search → rag_response → END
```

### Product 테이블 스키마
| 컬럼 | 타입 | 설명 |
|------|------|------|
| id | Integer PK | 자동증가 |
| name | String | 상품명 |
| category | String | 카테고리 (사료, 간식, 장난감, 건강, 위생, 의류, 용품) |
| pet_type | String | 대상 (강아지, 고양이, 공용) |
| price | Integer | 가격(원) |
| description | String | 상품 설명 |
| embedding | Vector(1536) | text-embedding-3-small 벡터 |

### Review 테이블 스키마
| 컬럼 | 타입 | 설명 |
|------|------|------|
| id | Integer PK | 자동증가 |
| product_id | Integer FK | Product 외래키 |
| author | String | 작성자 |
| rating | Float | 평점 (1.0~5.0) |
| content | String | 리뷰 내용 |
| embedding | Vector(1536) | 리뷰 임베딩 |
