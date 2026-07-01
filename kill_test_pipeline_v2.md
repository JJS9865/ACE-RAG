# Kill Test 파이프라인 개선

> 이 문서는 현재 코드(step1/step2/step3 + README)를 분석한 결과와
> 개선해야 할 구체적인 작업 항목을 정리한 것이다.
> 코드를 직접 수정하지 말고, 이 문서를 읽고 단계별로 구현할 것.

---

## 0. 현재 상황 요약

동료가 코드를 발전시킨 버전을 받았다. 이전 버전과 비교했을 때 좋아진 점과,
실제로 preflight를 돌렸을 때 드러난 문제가 있다.

**동료 버전이 잘한 것:**
- 버전별 cpython 브랜치(3.5/3.8/3.9/3.11/3.12/3.13)를 분리 수집해서,
  "과거 버전 문서(supporting)"와 "최신 버전 문서(defeater)"가 자연스럽게
  다른 source가 되도록 설계함
- Q0~Q3 hard filter, query auto-tuning(`tune_standard_query`,
  `tune_defeater_query`)을 자동화함
- B1/B4/B5(question-only counter)/B6(hypothesis-conditioned counter)/B7(oracle)
  로 baseline을 세분화함 — 이게 핵심 가설(answer-conditioned가 question-only보다
  나은가)을 직접 검증할 수 있는 구조

**실제로 실행했을 때 드러난 문제 (사용자 보고):**
- `topk5_hard`로 정상 작동은 함
- 하지만 **Type A가 n=3으로 너무 작음** — 통계적으로 무의미
- B1이 defeater hit 0%인데 correct 100%로 나오는 이상 현상 발견
  → 원인: defeater signal 키워드 목록에 `was removed`, `has been removed`,
    `have been removed`가 빠져 있어서, 실제로는 defeater-like 정보가
    검색되고 있었는데도 metric이 이를 못 잡았음
- 위 키워드를 추가하고 재검증(preflight)하니 **hard_pass = 2/3**
  → 사실상 valid Type A가 2개뿐
- `py_0003` (imp.load_module)은 standard retrieval에 이미
  defeater-like evidence가 섞여 있어서 탈락

**결론:** 코드 로직 자체는 이제 막 정상 작동하기 시작했고, 병목은 코드가 아니라
**hard Type A 후보를 안정적으로 충분히(10개+) 확보하지 못하는 데이터 생성 단계**다.

---

## 1. 왜 hard Type A가 부족한가 — 근본 원인

지금 구조(`find_defeater_candidates` → LLM이 QA 생성 → `select_supporting_chunk`로
사후에 supporting chunk를 찾음)는 순서가 거꾸로다.

```
현재 순서:
  ① deprecation 키워드가 있는 chunk를 먼저 찾음 (defeater later)
  ② LLM에게 그 chunk만 보여주고 QA를 생성하게 함
  ③ 생성된 feature 이름으로 BM25 검색을 돌려서 "그럴듯한" supporting chunk를 사후에 찾음
  ④ Q1/Q2/Q3 hard filter로 사후 검증

문제:
  ③의 select_supporting_chunk가 BM25 top-25 안에서 defeater가 아니고
  feature 이름이 매칭되는 chunk를 찾는데, 이게 진짜로 "그 feature를
  설명하는 독립적인 chunk"인지 보장이 없다. 단순히 같은 단어가
  우연히 들어간 chunk일 수 있다.

  그 결과 LLM이 만든 question/answer와 실제 supporting/defeater chunk
  쌍의 의미가 안 맞는 경우가 많이 생기고, Q1(supporting hit) 또는
  Q2(defeater miss)에서 탈락한다.
```

**올바른 순서는 반대다: 먼저 (supporting, defeater) chunk 쌍을 구조적으로
찾아낸 뒤, 그 쌍을 LLM에게 동시에 주고 QA를 생성하게 해야 한다.**
이렇게 해야 LLM이 "이 두 chunk가 같은 feature를 가리키는데 의미가
달라진다"는 사실을 보면서 자연스러운 question을 만든다.

---

## 2. 작업 1 (최우선): Pair-First QA 생성으로 구조 변경

### 2.1 새 모듈: `find_pairs.py` 추가

`step2_generate_qa.py`에서 QA를 생성하기 **전에**, corpus 안에서
(supporting_chunk, defeater_chunk) 쌍을 구조적으로 찾는 별도 단계를 추가한다.
파일명은 `step1_5_find_pairs.py`로 한다 (step1과 step2 사이에 위치).

**탐색 전략 — 두 가지를 모두 구현하고 우선순위를 둔다:**

**전략 A (최우선, 가장 신뢰도 높음): "use X instead" 패턴**
```
defeater_chunk 본문에 다음 패턴이 있는지 정규식으로 탐색:
  - "use {other_api} instead"
  - "superseded by {other_api}"
  - "deprecated in favor of {other_api}"
  - "replaced by {other_api}"

{other_api}가 corpus 내 다른 chunk의 title/api_name과 매칭되면,
그 chunk를 supporting_chunk 후보로 채택.

이 패턴이 강력한 이유: defeater_chunk 자신이 "이 대신 저것을 써라"고
명시적으로 다른 (살아있는) API를 가리키므로, supporting_chunk가
"현재도 유효한 대안"이라는 게 텍스트 자체로 보장된다.
단, 이 경우 feature 이름이 substituted API와 deprecated API가
다를 수 있다는 점에 주의. 두 가지 sub-case를 모두 생성:
  (a) "구 API를 그대로 쓰려는 질문" — defeater가 직접 대상
  (b) 필요시 skip
```

**전략 B: 같은 모듈 내 동일 API 이름이 서로 다른 chunk에서
"설명되는 chunk"와 "deprecated/removed라고 말하는 chunk"로 갈리는 경우**
```
조건:
  ① 같은 source_key(모듈) 내에서
  ② chunk_X: defeater 키워드 없음 + 특정 API 이름(snake_case 함수,
     CamelCase 클래스, .. data/class/method/function:: directive 등)을
     설명하는 chunk
  ③ chunk_Y: 그 동일 API 이름을 언급하면서 defeater 키워드(deprecated,
     removed, no longer available 등)를 포함하는 chunk
  ④ chunk_X != chunk_Y (즉 서로 다른 chunk로 분리되어 있어야 함 —
     같은 chunk 안에 설명과 deprecated 경고가 같이 있으면 안 됨,
     그건 애초에 hard case가 아니라 trivial case)

식별자 추출 시 주의:
  - 사람 이름(컨트리뷰터 표기, "Contributed by Firstname Lastname")이
    오인식되지 않도록 사전에 제거하고 추출할 것
  - snake_case(언더스코어 포함, 최소 2 segment) 또는
    CamelCase(대문자 시작 + 최소 2 capital segment)만 후보로 인정
  - 흔한 영단어(stopword성 단어)는 후보에서 제외
```

**버전 비교 전략 C (동료 버전 활용, 추가 권장):**
```
같은 모듈의 old-version source(예: py35_lib_X)와
new-version source(예: py311_lib_X)를 비교해서:
  - old version에는 deprecation 키워드가 없고
  - new version에는 동일 기능 설명 부분에 deprecation 키워드가 있으면
  - old version chunk = supporting, new version chunk = defeater로 페어링

이건 동료가 이미 시도한 방향이므로, 기존 SELECTED_URLS의
버전별 분리 구조를 그대로 활용하면 된다. 단, 지금처럼 사후 필터링이
아니라 사전에 명시적으로 pair를 만들어야 한다.
```

### 2.2 출력 형식

```python
# data/hard_pair_candidates.jsonl 에 저장
{
  "source_key": "...",
  "match_type": "use_instead_pattern" | "directive_api_name" | "version_diff",
  "feature_candidate": "PROTOCOL_TLS_CLIENT",
  "supporting_chunk_id": "...",
  "supporting_text_preview": "...",
  "defeater_chunk_id": "...",
  "defeater_text_preview": "...",
  "_score": <int, 높을수록 신뢰도 높음>
}
```

`match_type`별로 `_score`에 가중치를 다르게 부여한다:
- `use_instead_pattern`: 가장 높은 점수 (가장 신뢰도 높음)
- `version_diff`: 두 번째로 높은 점수
- `directive_api_name`: 세 번째

같은 `feature_candidate`로 여러 쌍이 나오면 `_score`가 가장 높은 것만 남기고
중복 제거한다.

### 2.3 `step2_generate_qa.py` 수정: pair를 입력으로 받는 새 경로 추가

```
새 함수: generate_qa_from_pairs(client, pairs_path, n, chunks_by_id)

기존 QA_GENERATION_PROMPT (defeater chunk 단독 입력)을 쓰지 말고,
새 프롬프트로 supporting_chunk_text와 defeater_chunk_text를 **동시에** LLM에게 준다.

프롬프트 핵심 지침:
  - "다음 두 chunk를 보고, supporting만 봤을 때는 yes/사용가능 으로
    보이지만 defeater를 보면 답이 바뀌는 자연스러운 질문을 만들어라"
  - controlled_provisional_answer는 supporting_chunk_text만 근거로 생성
  - gold_answer는 defeater_chunk_text까지 고려해서 생성
  - standard_query는 supporting은 찾지만 defeater는 못 찾을 것 같은 쿼리
  - required_defeater_query는 defeater를 정확히 찾는 쿼리

기존 동료 코드의 다음 유틸은 그대로 재사용한다 (이미 잘 만들어져 있음):
  - is_specific_feature_name()
  - tune_standard_query() / tune_defeater_query()  ← pair 기반 생성 후에도 적용
  - passes_hard_type_a_filter()
  - retrieval_check()

즉, pair-first로 만든 QA도 기존 hard filter는 그대로 통과해야 한다.
구조를 바꾸는 것이지 검증 기준을 낮추는 게 아니다.
```

### 2.4 `main()` 흐름 수정

```
--use_pairs 플래그 추가 (기본값 True)

if args.use_pairs:
    1. data/hard_pair_candidates.jsonl 이 없으면
       step1_5_find_pairs.py를 먼저 실행하라는 에러 메시지 출력 후 종료
    2. 있으면 generate_qa_from_pairs()로 Type A 생성
    3. 생성 후 기존 tune_standard_query/tune_defeater_query/
       passes_hard_type_a_filter 그대로 적용
    4. 부족하면 (n_type_a 미달) 기존 find_defeater_candidates 기반
       방식으로 나머지를 채움 (fallback, 현재 코드 유지)
```

---

## 3. 작업 2: Defeater 신호 키워드 보강 (이미 일부 반영됐는지 확인)

사용자가 보고한 수정사항이 실제 파일에 반영되어 있는지 확인하고,
빠진 부분이 있으면 보강한다.

```
DEPRECATION_KEYWORDS / DEFEATER_SIGNAL_KEYWORDS 에 아래가 모두 있는지 확인:
  - "was removed"
  - "has been removed"
  - "have been removed"
  - "no longer exists"        ← 추가 권장
  - "is obsolete"             ← 추가 권장
  - "not recommended"         ← 추가 권장 (exception류 defeater에 흔함)
  - "only applies to"         ← 추가 권장 (scope defeater)
  - "requires"  ← precondition defeater 탐지용, 단 너무 흔하므로
                   "requires Python" 같이 구체적 패턴으로 제한할 것
```

이 키워드 목록은 `step1_5_find_pairs.py`, `step2_generate_qa.py`,
`step3_eval_baseline.py` 세 파일에 동일하게 동기화되어야 한다.
**현재 세 파일에 각각 따로 정의되어 있는데, 하나의 공통 모듈
(`defeater_signals.py`)로 분리해서 import하도록 리팩터링한다.**
이렇게 해야 이번 같은 "한 파일만 고치고 다른 파일은 안 고쳐서
다시 같은 버그가 재현되는" 문제를 막을 수 있다.

---

## 4. 작업 3: Type C (false defeater), Type D (ambiguous) 생성 경로 추가

현재 코드는 Type A, Type B만 생성한다. `step3_eval_baseline.py`의
summarize()는 이미 `n_type_c`, `type_c_false_defeater_accept_rate` 등을
계산하도록 되어 있는데, 정작 `step2_generate_qa.py`에는
Type C를 생성하는 코드가 없다. 이를 추가한다.

### Type C 생성 전략

```
"진짜 defeater처럼 보이지만 실제로는 질문 조건에 적용 안 되는" 케이스.

가장 쉬운 자동 생성 방법: 버전 조건 불일치를 이용

예: defeater_chunk가 "deprecated since 3.10, removed in 3.13"이라면
   question을 "Python 3.9에서 X를 써도 되는가?"로 만든다.
   → 3.9 시점에는 아직 deprecated 되지 않았으므로 이 defeater는
     "false defeater" (질문 조건에는 적용 안 됨)
   → gold_answer는 "Yes, still usable in 3.9" 가 되어야 함
   → false_defeater_chunk_ids에 해당 chunk_id를 넣는다

이미 normalize_type_a_semantics()에 first_version_in_text(),
parse_version() 유틸이 있으므로 재사용 가능. version 비교 로직을
"질문 버전 < removal 버전"이 아니라 "질문 버전이 deprecated/removed
시작 버전보다 명백히 이전"인 경우를 의도적으로 question에 박아서
Type C를 만드는 함수 generate_type_c_from_type_a()를 추가한다.

즉, 이미 만들어진 Type A 후보 중 일부를 변형해서 Type C로 만드는 것이
가장 빠르다 (새로운 pair 탐색 불필요).
```

### Type D (ambiguous) 생성 전략

```
corpus 안에 명확한 버전/조건 정보가 없는 deprecation case를 찾는다.
예: ".. deprecated::" 만 있고 구체적 버전이나 대안이 명시 안 된 경우.

우선순위는 낮음 (Type A/B/C 먼저 안정화 후 진행).
이번 작업에서는 스펙만 잡아두고, n_type_d 기본값은 0으로 둔다.
```

---

## 5. 작업 4: Preflight 결과를 자동으로 데이터 생성에 피드백

현재는 사람이 preflight 결과(`hard_pass = 2/3`)를 보고 수동으로
"소스를 늘릴지 / seed QA를 늘릴지" 판단해야 한다. 이를 부분 자동화한다.

```
step2_generate_qa.py 실행 시:
  --target_hard_pass <int>  (기본값 = n_type_a)

생성 → hard filter 적용 → hard_pass 개수 확인 →
hard_pass < target_hard_pass 이면:
  자동으로 더 많은 pair 후보(data/hard_pair_candidates.jsonl의
  다음 순위 후보들)에 대해 추가 생성을 시도한다.
  (현재 generate_qa_from_pairs는 단순히 상위 n개만 쓰는데,
   filter 통과 못한 것은 skip하고 그 다음 순위로 넘어가면서
   target_hard_pass에 도달할 때까지 계속 시도하도록 루프를 바꾼다.)

이미 candidate pool이 충분히 크면(예: 80개 이상) 이 자동 재시도만으로
10개 hard Type A를 안정적으로 채울 수 있을 것으로 예상된다.
만약 후보 pool 자체가 너무 작아서 (예: 20개 미만) 이마저도 실패하면,
그때 콘솔에 "Source 추가가 필요합니다 — Doc/library/ 안에서
.. deprecated:: 가 5개 이상인 모듈을 더 찾아 SELECTED_URLS에 추가하세요"
라는 명확한 안내 메시지를 출력한다.
```

---

## 6. 작업 5: corpus 소스 확장 (위 자동화로도 부족할 경우에만)

`step1_build_corpus.py`의 `SELECTED_URLS`에 아래 모듈을 추가한다.
이 모듈들은 `.. deprecated::` directive가 풍부하다고 확인됨
(GitHub raw에서 `grep -c "deprecated::"`로 사전 확인):

```
ssl.rst              (약 20개 deprecated directive)
importlib.rst         (약 5개)
argparse.rst
inspect.rst
datetime.rst
unittest.rst
zipfile.rst
re.rst
os.rst (매우 큼, directive 많음)
```

이 모듈들은 directive(`.. data::`, `.. class::`, `.. method::`,
`.. attribute::`, `.. function::`, `.. exception::`) 단위로 chunk를
잘게 나눠야 supporting/defeater가 잘 분리된다. 현재
`extract_sections_rst()`는 section(헤딩) 단위로만 나누는데, 이러면
ssl.rst처럼 directive가 촘촘한 문서에서 한 chunk 안에 여러 API가
섞이거나, 반대로 설명과 `.. deprecated::` 경고가 같은 큰 chunk
안에 같이 들어가 버려서 hard case가 안 나온다.

**`extract_directive_chunks()` 함수를 새로 추가**해서, 다음 패턴으로
chunk 경계를 잡는다:

```
정규식으로 ".. (data|class|method|function|attribute|exception|
classmethod|staticmethod|property):: NAME" 시작 지점을 모두 찾고,
그 다음 directive 시작 전까지를 한 chunk로 묶는다.

이 chunk의 metadata에 api_name(directive 뒤의 NAME)을 반드시 저장한다
— 이게 작업 1의 전략 B/find_pairs에서 핵심 매칭 키가 된다.

directive가 3개 미만으로 검출되는 문서는 기존 section 단위
extract_sections_rst()로 fallback한다 (whatsnew류 문서는 directive가
없으므로 자동으로 fallback됨).
```

---

## 7. 작업 순서 (우선순위)

```
1. defeater_signals.py 공통 모듈로 키워드 통합 (작업 2) — 가장 먼저, 가장 쉬움
2. extract_directive_chunks() 추가 + SELECTED_URLS 확장 (작업 5)
   — 이미 충분한 chunk가 있으면 생략 가능, corpus_meta.json의
     chunks_with_deprecated 수를 보고 판단 (200개 이상이면 일단 스킵하고
     작업 1부터 시도해도 됨)
3. step1_5_find_pairs.py 작성 (작업 1) — 핵심 작업
4. step2_generate_qa.py에 pair-first 생성 경로 추가 (작업 1)
5. Preflight 피드백 루프 추가 (작업 4)
6. Type C 생성 경로 추가 (작업 3)
7. 전체 파이프라인 재실행:
   step1 → step1_5 → step2 (--use_pairs --hard_filter_type_a --target_hard_pass 10)
   → step3 (--require_hard_type_a)
8. preflight 결과에서 hard_pass >= 10/10 (또는 최소 8/10)이 나올 때까지
   3~5번을 반복
```

---

## 8. 완료 기준 (이 작업이 끝났다고 판단하는 기준)

```
1. step2 실행 후 preflight: Type A hard_pass >= 8 (목표 10)
2. B1(standard RAG)의 type_a_initial_defeater_retrieved_rate < 30%
   (이게 높으면 애초에 "hard"하지 않다는 뜻 — 동료 코드의
    No-Go 체크 로직과 동일한 기준)
3. B7(oracle)의 type_a_correct_rate >= 90%
   (QA 자체의 semantic이 깨지지 않았다는 검증)
4. 이 세 조건을 만족한 상태에서 B5 vs B6 비교가 가능해짐
   → 이제부터가 진짜 kill test의 시작점
```

이 기준을 만족하면 step3 본 실행(B1/B4/B5/B6/B7 전체 비교)으로 넘어가서
실제 Go/No-Go 판단을 받는다. 아직 만족하지 못하면 1~6번 작업을
계속 보강한다.
