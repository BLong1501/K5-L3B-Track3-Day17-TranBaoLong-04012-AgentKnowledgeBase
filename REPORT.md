# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Trần Bảo Long · **MSSV:** 04012 · **Provider / model:** `LLM_PROVIDER=anthropic`, `MODEL_STRONG=claude-sonnet-5-5`, `MODEL_FAST=claude-haiku-5-5`

## 0. Đọc repo (mục 0.1)

1. **Benchmark công bằng & cộng token đa luồng (`kb/llm.py`):** Cả 6 hệ thống đều gọi chung hàm `chat()` (cùng client, cùng `model`, cùng `max_tokens`), chỉ khác *ngữ cảnh* truyền vào. Mỗi thread lưu bộ đếm `Usage` riêng trong `threading.local()` (`_local`); khi chạy song song qua `imap()`, mỗi worker gọi `reset_usage()` rồi dùng `_lock` để `_merge(parent, child)` cộng dồn số lời gọi, token vào/ra và latency về `Usage` của thread cha (`parent`).
2. **Metadata trang trong `data/raw/` (`kb/crawl.py`):** Mỗi file `.md` có frontmatter gồm `url`, `title`, `section`, `prev`, `next`, `links`, `symbols`. Trong đó `prev/next` và `links` dùng cho agent lần theo liên kết ở **Part 3** (`agentic_rag.py`) và tạo cạnh liên kết trang ở **Part 5** (`graph_build.py`); còn `symbols` (danh sách API anchor như `Chart.expand`) là entity mention tất định để tạo cạnh nối trang–API ở **Part 5**.
3. **Các loại câu hỏi trong `data/questions.json`:** Có 25 câu thuộc 6 loại: `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `unanswerable` (2), `conflict` (1). Dự đoán flat RAG sẽ thua ở `multi_hop`, `cross_component`, `aggregation` và `conflict` vì top-k chunk đơn lẻ khó gom đủ mảnh thông tin nằm rải trên nhiều trang hoặc phát hiện hai trang mâu thuẫn nhau.

## 1. Khám phá corpus

| Section | Số trang |
|---|---|
| `timeline-js` | 24 |
| `timeline-react` | 21 |
| `examples` | 13 |
| `features` | 12 |
| `installing` | 10 |
| `basics` | 8 |
| `best-practices` | 7 |
| `integrations` | 6 |
| `about` | 5 |
| `graph-nexus` | 3 |
| `site` | 1 |

Trang dài nhất / ngắn nhất: `graph-nexus-timeline-js-api` (41,246 ký tự, 6,357 từ) / `examples-teammessages` (105 ký tự, 19 từ) · Số cặp gần trùng (5-word shingle Jaccard ≥ 0.40): 19 cặp (16 cặp `timeline-js` ↔ `timeline-react` với Jaccard 0.48–0.98 như `handling-time` 0.98, `time-zones` 0.92; và 3 cặp cài đặt React/Vue/Angular 0.46–0.55) · Top symbol: `Chart.load` (12 trang), `Chart.layout` (10 trang), `Chart.foreground` (8 trang), `Chart.options` / `Chart.setProperties` / `Chart.expand` / `Chart.merge` / `Graph.neighbours` (6 trang).

Nhận xét: Corpus có 19 cặp trang gần như trùng lặp (chủ yếu giữa `timeline-js` và `timeline-react`), khiến top-k chunk retrieval dễ bị chiếm chỗ bởi hai biến thể giống nhau hoặc trả nhầm ngữ cảnh framework. Độ dài trang chênh lệch rất lớn (từ 105 ký tự ở `examples-teammessages` đến 41,246 ký tự ở `graph-nexus-timeline-js-api`), nên cắt chunk kích thước cố định dễ làm đứt đoạn hoặc mất ngữ cảnh heading ở các trang API dài. Ngoài ra, các symbol lõi như `Chart.load` (12 trang) và `Chart.layout` (10 trang) phân tán trên nhiều section, nên các câu hỏi tổng hợp hoặc đa bước khó được giải quyết chỉ bằng top-k chunk đơn lẻ.

## 2. Chunking, BM25, flat RAG

Đo top-6 trên 23 câu có `gold_pages`: **any-gold** đều đạt 23/23, nhưng **all-gold** (đủ mọi trang gold trong top-6) thì `fixed` đạt **19/23** còn `heading` đạt **20/23** (nhờ `q11` lấy đủ cả 3 trang mâu thuẫn).

| Câu hỏi | Gold page | `fixed` top-6 có gold? | `heading` top-6 có gold? |
|---|---|---|---|
| `q01` (single_hop) | `graph-nexus-integrations-webgl` | Có (1/1) | Có (1/1) |
| `q06` (multi_hop) | `self-links`, `graph-centrality` | Có (2/2) | Có (2/2) |
| `q09` (cross_component) | `map-mode`, `combos` | Thiếu (1/2) | Thiếu (1/2) |
| `q11` (conflict) | `pdf-export`, `about-security`, `third-party-libraries` | **Thiếu (chưa đủ 3/3)** | **Đủ (3/3)** |
| `q14` (cross_component) | `timeline-react-migration`, `timeline-js-migration` | Có (2/2) | Có (2/2) |
| `q18` (multi_hop) | `about-deprecation-process`, `installing-upgrading` | Thiếu (1/2) | Thiếu (1/2) |

**Vì sao breadcrumb và tokenizer tách `camelCase` giúp BM25?** Breadcrumb (`Title > H2 > H3`) gắn lại tên trang và tiêu đề mục cha vào từng chunk, nên các section ngắn (như `"None."` dưới mục `Dependencies`) không bị mất ngữ cảnh khi tách rời khỏi đầu trang. Còn `tokenize()` tách `GraphNexus.webGLSupport` thành cả cụm nguyên bản lẫn `graphnexus`, `webglsupport`, `web`, `gl`, `support`, giúp BM25 khớp được cả truy vấn dùng tên hàm chính xác lẫn câu hỏi diễn đạt bằng từ rời.

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| `q01` (dừng ngay bước 1) | 1 | `answer` | `sufficient=True` |
| `q24` (unanswerable) | 4 | `search` × 4 (thử nhiều biến thể query về license/pricing) | Bị kẹt (`stuck`, `added=[]`) |
| `q25` (unanswerable) | 4 | `search` × 4 (thử nhiều biến thể query về Svelte) | Hết ngân sách (`max_steps=4`) |

**Chi phí so với `flat`:** `flat` luôn tốn **1 lời gọi LLM** (`strong`), còn `agentic` tốn **1 + số bước** lời gọi (thêm `steps` lần gọi `judge` trên model `fast`). Cụ thể trên 4 câu đo thử (`q01, q10, q24, q25`): câu dễ (`q01`, `q10`) chỉ tốn thêm 1 lần judge (`2` calls, chi phí ~\$0.0004–\$0.0008); riêng các câu không có đáp án (`q24`, `q25`) bị lặp đủ 4 bước tìm kiếm nên tốn **5 calls** (+4 lần judge, ~5,200–6,460 input tokens, ~\$0.0007–\$0.0008/câu).

## 4. Compiled wiki

- **Dòng `CONFLICT:` tìm được và kiểm tra trên trang gốc (`data/wiki/_lint.md` dòng 17):**
  > `export: CONFLICT: graph-nexus-features-pdf-export states that the PDF writer is built into Nexus and PDF export needs no dependency, install, import, or script tag. graph-nexus-integrations-third-party-libraries states that PDF export requires PDFKit and can also use SVG-to-PDFKit. [graph-nexus-features-pdf-export] vs [graph-nexus-integrations-third-party-libraries]`
  - **Kiểm chứng trên trang gốc:** Chính xác 100%. Trang `data/raw/graph-nexus-features-pdf-export.md` (dòng 20) ghi *"None. The PDF writer is built into Nexus, so there is nothing extra to install, import or load with a script tag."*, trong khi `data/raw/graph-nexus-integrations-third-party-libraries.md` (dòng 25) ghi *"PDF export uses PDFKit and can also use SVG-to-PDFKit."*
- **Chi phí index wiki (`out/index_costs.json`):** **132** lời gọi (110 `fast` + 22 `strong`), **143,992** token vào / **75,704** token ra, tổng **\$0.4472** (tổng hợp 22 trang chủ đề từ 110 trang, loại 16 trang gần trùng và tìm ra 34 dòng `CONFLICT:`).

## 5. Knowledge graph

Đồ thị `out/graph.json` có **1,022 node** và **4,183 cạnh** (sau lọc ontology + `evidence_ok`, `out/triples.jsonl` giữ lại **924** triple hợp lệ từ lớp LLM):

| Loại node / quan hệ | Số lượng | Lớp |
|---|---|---|
| `Page` (110), `Section` (11), `Symbol` (266), `Object` (11) | 398 node | `deterministic` |
| `Option` (156), `Feature` (156), `Value` (105), `Component` (55), `Method` (55), `Mode` (35), `Library` (34), `Event` (28) | 624 node | `llm` |
| `MENTIONS` (434), `MEMBER_OF` (415), `LINKS_TO` (347), `IN_SECTION` (110), `NEXT` (95) | 1,401 cạnh | `deterministic` |
| `PART_OF` (230), `CONFIGURED_BY` (198), `REQUIRES` (175), `DEFAULT_IS` (129), `ALTERNATIVE_TO` (77), `INCOMPATIBLE_WITH` (57), `IGNORES` (38), `REPLACED_BY` (20) | 924 cạnh | `llm` |
| `MENTIONED_IN` (1,134), `RELATED` (724) | 1,858 cạnh | `derived` |

- **3 triple hữu ích nhất:**
  1. `map mode -[INCOMPATIBLE_WITH]-> view3d` `[graph-nexus-features-3d-view]`
  2. `PDF export -[REQUIRES]-> PDFKit` `[graph-nexus-integrations-third-party-libraries]`
  3. `PDF export -[INCOMPATIBLE_WITH]-> cross-origin images without CORS` `[graph-nexus-features-pdf-export]`
- **1 triple nhiễu lọt qua bộ lọc và lý do lọt:** `Size by -[DEFAULT_IS]-> Same` `[examples-centrality]`. Đây chỉ là nhãn radio button minh hoạ trên trang demo UI chứ không phải giá trị mặc định của một API trong SDK; nó lọt qua vì `DEFAULT_IS` nằm trong `RELATIONS` và chuỗi `"Same Degree Closeness Betweenness PageRank EigenCentrality"` xuất hiện nguyên văn trên trang nên `evidence_ok()` trả về `True`.

## 6. GraphRAG

- **q11 — trang lọt vào subgraph so với top-6 của `flat`:**
  - `flat` top-6: `third-party-libraries`, `about-security`, `basics-architecture`, `graph-nexus`, `chart-export`, `pdf-export` (có đủ 2 phía mâu thuẫn nhưng lẫn trang chung chung).
  - `graph` (`HUB_DEGREE=40`): từ 6 seed (`ent:pdf export`, `ent:export`, `ent:nexus` + 3 trang BM25), subgraph có **201 node / 487 cạnh** và chọn 6 trang: `pdf-export`, `timeline-react-export`, `about-security`, `third-party-libraries`, `timeline-js-export`, `basics-architecture`. Tuy `recall=1.0`, `graph` vẫn chỉ đạt `0.5` ở `q11` vì `MAX_FACTS=40` ưu tiên cạnh `llm` theo điểm keyword, vô tình làm loãng quote *"None. The PDF writer is built into Nexus..."* của trang `pdf-export`.
- **Nếu bỏ `HUB_DEGREE` cut-off (`HUB_DEGREE=10^9`):** Trên `q11`, subgraph phình từ **201 node / 487 cạnh** lên **370 node / 1,149 cạnh** (tăng ~2.36 lần số cạnh) do BFS tràn qua các node hub như `ent:nexus` / trang tổng quan, kéo thêm nhiều trang không liên quan vào danh sách ứng viên và làm loãng ngữ cảnh.

## 7. Benchmark

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 12% | 0% | 3.21 | 1.0 | 2 / 116 | 0.0012 | 0 |
| flat | 92% | 93% | 2.87 | 1.0 | 2 / 86 | 0.0009 | 0 |
| agentic | 94% | 92% | 5.70 | 2.2 | 1140 / 164 | 0.0009 | 0 |
| wiki | 88% | 98% | 3.02 | 1.0 | 2 / 104 | 0.0010 | 0 |
| graph | 78% | 72% | 2.73 | 1.0 | 2 / 80 | 0.0008 | 0 |
| hybrid | 92% | 98% | 3.37 | 1.0 | 2 / 81 | 0.0008 | 0 |

1. **Hệ thống thắng ở từng loại câu:**
   - `agentic` đứng đầu chung cuộc (**94%**) và dẫn đầu `aggregation` (**100%** vs `75%` của các hệ thống khác) và `single_hop` (**100%**): ở `q07` (`aggregation`), `agentic` tìm thêm được phần `betweenness` mà `flat` bỏ sót (`1.0` vs `0.5`).
   - `wiki` thắng tuyệt đối ở `conflict` (**100%** trên `q11`, so với `50%` ở cả 4 hệ thống retrieval còn lại) vì bước biên dịch đã ghi sẵn mục `CONFLICT:` đối chiếu hai trang `pdf-export` và `third-party-libraries`.
   - `graph` yếu nhất ở `multi_hop` (**62%**) và `cross_component` (**67%**) — ví dụ `q14` và `q18` đều bị `0.0` (`recall=0.0`) vì trang không có triple/entity khớp trực tiếp với câu hỏi (như tên mục `Timeline 2.0`), trong khi `hybrid` kết hợp thêm chunk BM25 kéo lại lên **100%** ở `q14` và `q18`.
2. **Recall có giải thích được accuracy không?** Có tương quan thuận nhưng **không giải thích hoàn toàn**: `wiki` và `hybrid` đạt recall cao nhất (**98%**) nhưng accuracy (`88%`, `92%`) vẫn thấp hơn `agentic` (**94%**, recall `92%`). Trường hợp recall `1.0` mà vẫn chỉ đạt `0.5`: ở `q11`, cả `flat`, `agentic`, `graph`, `hybrid` đều lấy đủ trang gold (`recall=1.0`) nhưng generator vẫn thiên về một phía (`PDFKit`) thay vì nêu rõ mâu thuẫn; tương tự ở `q07` (`flat`, `wiki`, `graph`, `hybrid` đều `recall=1.0` nhưng sót ý `betweenness` nằm ở chunk khác).
3. **Điểm hoà vốn (break-even):**
   - `wiki`: chi phí index **\$0.4472**, chi phí mỗi câu **\$0.0010** (đắt hơn `flat` **\$0.0009**/câu), nên **không có điểm hoà vốn** về tiền token cho corpus tĩnh này; chỉ đáng tiền nếu ưu tiên phát hiện mâu thuẫn (`q11`) hoặc chia sẻ tri thức cho hàng nghìn truy vấn.
   - `graph` và `hybrid`: chi phí index **\$0.3315**, chi phí mỗi câu **\$0.0008** (rẻ hơn `flat` \$0.0001/câu) → điểm hoà vốn khoảng **\$0.3315 / \$0.0001 ≈ 3,315 câu hỏi**; với 25 câu, `flat` hoặc `agentic` hiệu quả hơn hẳn.
4. **Kiểm tra tay 5 câu (`out/bench_results.jsonl`):** Đồng ý với judge **5/5** (`flat q07` = 0.5 vì thiếu `betweenness`; `flat q11` = 0.5 vì chọn 1 phía; `wiki q11` = 1.0 vì nêu rõ mâu thuẫn; `graph q14` = 0.0 vì trả lời "does not cover"; `agentic q09` = 0.5 vì thiếu ý không thể mở combo trong map mode). **Thiên lệch:** Judge dùng cùng model `claude-sonnet-5-5` với generator nên có thể ưu ái cách diễn đạt/cấu trúc quen thuộc của chính nó, hoặc chấm khắt khe khi thiếu một chi tiết phụ.

**Giới hạn của kết quả:** Cỡ mẫu nhỏ (25 câu, riêng `conflict` chỉ có n=1, `aggregation` n=2), chạy 1 lần, judge cùng model với generator; ngoài ra endpoint trả về `input_tokens = 2` cho phần prompt không tính cache token nên chi phí `tokens in` và `cost/q` phản ánh phần non-cached theo bảng giá cấu hình trong `.env`.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **`flat` (hoặc `agentic` cho câu hỏi phức tạp) làm mặc định, kết hợp một bước `wiki lint` định kỳ** vì với dữ liệu thực nghiệm ở mục 7, `flat` đạt **92%** accuracy chỉ với **\$0.0009/câu** và **0 đồng** chi phí index (hoà vốn của `graph`/`hybrid` cần tới ~3,315 câu mà `hybrid` cũng chỉ bằng `flat` ở 92%). Khi câu hỏi cần tổng hợp đa trang (`aggregation`, `q07`), `agentic` nâng accuracy lên **94%** với cùng mức chi phí \$0.0009/câu. Riêng bước biên dịch/lint kiểu `wiki` tuy đắt để trả lời trực tiếp (88%) nhưng lại là cách duy nhất đạt **100%** ở câu phát hiện mâu thuẫn (`q11`, 34 xung đột trong tài liệu) — rất giá trị để đội kỹ thuật sửa docs gốc."*
