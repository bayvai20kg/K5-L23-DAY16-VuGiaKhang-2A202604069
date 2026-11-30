# Day 16 · Đề A · Tìm thêm ảnh có người nhỏ bị bỏ sót (Nhóm 069)

Tìm thêm ảnh chứa người nhỏ mà mô hình đã bỏ sót. So sánh cách tìm của nhóm (**Bất đồng liên kiến trúc `YOLOv12l` + `RT-DETR-L`**) với chọn ngẫu nhiên trên bộ dữ liệu **WiderPerson**. Đây là bài làm theo nhóm (`group_id = "069"`).

## Nộp bài theo 4 bước

1. Sao chép cả thư mục mẫu của đề A. Giữ nguyên tên tệp và tiêu đề cột CSV.
2. Mở `submission.json`. Điền mã nhóm vào `group_id` (`069`) và cấu hình thử nghiệm vào mục `protocol`. Giữ nguyên `schema` và `track`. Đổi `status` thành `completed` nếu đã hoàn thành, hoặc `partial` nếu nộp phần đã làm. Với bài chạy lỗi, ghi bước lỗi, log và hướng sửa trong báo cáo.
3. Điền `data_manifest.csv` và các bảng trong `evidence/` rồi lưu CSV dạng UTF-8. Hoàn thành phần **Khung báo cáo nộp bài** bên dưới.
4. Chuẩn bị một link repo hoặc notebook mà người chấm có quyền xem. Đặt README, JSON và CSV cùng bài nộp. Nếu dùng notebook, đính kèm hoặc liên kết tới các tệp minh chứng từ notebook. Xem thông báo của Lab Coach về kênh nộp, thời hạn và ai cần gửi link.

## Cách làm và ghi kết quả

- Trong `protocol.target_failure`, định nghĩa người nhỏ và thế nào là một ca bỏ sót. Nếu dùng mô hình phát hiện, ghi phiên bản, ngưỡng tin cậy và ngưỡng IoU (độ chồng giữa hai khung bao) dùng để xác minh.
- Chọn cùng `K` ảnh từ cùng kho ứng viên cho hai cách. Dùng chọn ngẫu nhiên làm đối chứng. Tách tập dùng để phát triển phương pháp khỏi kho ứng viên. Nếu giả lập kho chưa gán nhãn, chỉ mở nhãn sau khi đã chốt danh sách.
- Điền `evidence/selected.csv`. Đặt `method=baseline` cho chọn ngẫu nhiên và `method=proposed` cho cách của nhóm. Đánh `rank` từ 1 đến `K` riêng cho mỗi cách. `verified=true` khi ảnh có lỗi mục tiêu đã xác minh, `false` khi đã kiểm và ảnh không có lỗi đó.
- Báo tỷ lệ ảnh có lỗi mục tiêu cho từng cách và mức chênh theo điểm phần trăm. Nếu đối chứng bằng 0, chỉ báo chênh lệch. Minh họa ít nhất **3 ảnh** đúng hoặc sai bằng tư liệu được phép chia sẻ.

## Các cột dễ nhầm

| Trường | Cách điền |
| --- | --- |
| `group_id` | Trong `submission.json` là mã **nhóm học viên** (`069`). Trong `data_manifest.csv` là mã **cảnh, chuyến, phiên thu hoặc người tham gia** dùng để gom mẫu liên quan. Dùng `unknown` khi chưa xác định. |
| `sample_id`, `source_item_id` | `sample_id` là mã nhóm đặt để nối manifest với các bảng minh chứng (`wp-<image_id>`). `source_item_id` là mã mẫu tại nguồn (`<image_id>.jpg`). |
| `role` | `train` = huấn luyện, `dev` = phát triển, `pool` = kho ứng viên hoặc nguồn đang phân tích, `test` = kiểm tra độc lập, `excluded` = loại khỏi thử nghiệm. Mẫu trong danh sách đã chọn phải thuộc `pool`. Tách các nhóm mẫu liên quan khi chúng thuộc những tập cần độc lập. |
| Quyền sử dụng | Ghi nguồn, URL, giấy phép hoặc điều khoản dùng, mục đích dùng, ngày và người kiểm quyền. `rights_status` dùng `allowed`, `review` hoặc `blocked`. `share_allowed` dùng `yes`, `no` hoặc `review`. Đưa mẫu chưa rõ quyền dùng vào `excluded`. Chỉ chia sẻ tư liệu gốc khi có quyền chia sẻ. |
| `seed`, `reference` | `seed` là số nguyên để có thể lặp lại lựa chọn ngẫu nhiên. Dùng `null` cho cách chạy tất định. `reference` ghi vị trí bằng chứng đã kiểm trong báo cáo hoặc tệp được phép chia sẻ. Các cờ trong CSV dùng `true` hoặc `false`. |

---

## Khung báo cáo nộp bài

### Vấn đề và nghiên cứu

- **Phạm vi & Định nghĩa lỗi mục tiêu (`target_failure`):**
  - Mô hình phát hiện chính (**`YOLOv12l`**, ngưỡng tin cậy `conf = 0.25`) thường bỏ sót người ở xa hoặc có kích thước nhỏ trong các cảnh đông đúc. Cần một phương pháp tự động khai thác kho ảnh chưa gán nhãn (`pool`) để ưu tiên chọn đúng các ảnh chứa lỗi này đưa vào vòng lặp gán nhãn và huấn luyện lại (Active Error Mining).
  - **Định nghĩa "người nhỏ":** Một đối tượng người hợp lệ trong nhãn gốc WiderPerson (`class_label ∈ {1: pedestrians, 2: riders, 3: partially-visible persons}`) có diện tích khung bao $\text{area} < 1024\text{ px}^2$ ($32 \times 32\text{ px}$ theo chuẩn COCO small object).
  - **Định nghĩa "ca bỏ sót":** Một khung bao người nhỏ trong Ground Truth không có bất kỳ dự đoán nào của mô hình chính `YOLOv12l (conf >= 0.25)` khớp với nó đạt $\text{IoU} \ge 0.50$. Một ảnh (`evaluation_unit = image`) được xác minh là có lỗi mục tiêu (`verified = true`) nếu chứa ít nhất 1 người nhỏ bị `YOLOv12l` bỏ sót.
- **Giả thuyết và lựa chọn kỹ thuật:**
  - Sử dụng **bất đồng liên kiến trúc (Cross-Architecture Disagreement)** giữa họ mô hình CNN one-stage (**`YOLOv12l`**, `conf = 0.25`) và họ mô hình Transformer/DETR (**`RT-DETR-L`**, `conf = 0.15`) kết hợp quy tắc lọc diện tích khung bao nhỏ ($\text{area} < 1600\text{ px}^2$, tức $40 \times 40\text{ px}$ để tạo biên dung sai cho dự đoán của mô hình phụ).
  - Nhờ cơ chế Self-Attention toàn cục và truy vấn đối tượng không qua NMS truyền thống, `RT-DETR-L` nhạy hơn với các đối tượng người nhỏ ở hậu cảnh đông đúc. Công thức tính điểm bất đồng trên kho chưa gán nhãn:
    $$\text{disagreement\_score}(I) = \sum_{b \in B_{\text{RTDETR}}^{\text{unmatched\_small}}} \text{conf}(b) + 0.05 \times \max\left(0, N_{\text{RTDETR}}^{\text{small}} - N_{\text{YOLO}}^{\text{small}}\right)$$
    trong đó $B_{\text{RTDETR}}^{\text{unmatched\_small}}$ là tập các khung bao người của `RT-DETR-L` có diện tích $< 1600\text{ px}^2$ và có $\max\text{IoU} < 0.50$ so với mọi khung bao của `YOLOv12l`.
- **Tài liệu kỹ thuật tham khảo:**
  1. Zhang, S. et al. (2019), *"WiderPerson: A Diverse Dataset for Dense Pedestrian Detection in the Wild"*, IEEE Transactions on Multimedia (`dataset/ReadMe.txt`).
  2. Lin, T.-Y. et al. (2014), *"Microsoft COCO: Common Objects in Context"*, ECCV 2014 (Chuẩn đánh giá vật thể nhỏ $\text{area} < 32^2\text{ px}^2$).
  3. Zhao, Y. et al. (2024), *"DETRs Beat YOLOs on Real-time Object Detection (RT-DETR)"*, CVPR 2024 & Tài liệu kỹ thuật Ultralytics (`YOLOv12`, `RT-DETR`).

### Dữ liệu và quyền sử dụng

- **Nguồn dữ liệu:**
  - Bộ dữ liệu **WiderPerson** (*A Diverse Dataset for Dense Pedestrian Detection in the Wild*, URL: http://www.cbsr.ia.ac.cn/users/sfzhang/WiderPerson/), gồm 13.382 ảnh (8.000 train / 1.000 val / 4.382 test).
  - **Lý do chọn dữ liệu:** WiderPerson có mật độ người cao, nhiều người ở xa/kích thước nhỏ và bị che khuất trong bối cảnh thực tế đa dạng; tập `val.txt` (1.000 ảnh) có đầy đủ nhãn Ground Truth trong `dataset/Annotations/*.jpg.txt` để định lượng chính xác tỷ lệ tìm đúng lỗi sau khi khóa danh sách ứng viên.
  - **Tiền xử lý nhãn:** Chỉ giữ các lớp người hợp lệ `class_label ∈ {1: pedestrians, 2: riders, 3: partially-visible persons}` (loại bỏ `4: ignore regions` và `5: crowd`).
- **Cách chia tập (`SEED = 42`):**
  - Từ 1.000 ảnh của `val.txt`, trộn ngẫu nhiên với `seed = 42` (`split_dev_and_pool` trong `src/mining_poc.py`) và tách độc lập thành 2 tập không giao nhau (danh sách ID lưu tại `outputs/split_ids.json` và liệt kê đầy đủ 450 dòng trong `data_manifest.csv`):
    1. **Tập phát triển (`role = dev` — 150 ảnh):** Dùng để kiểm chứng hiện tượng bỏ sót người nhỏ của `YOLOv12l` trước khi thiết kế bộ lọc. Trên tập `dev`, `YOLOv12l (conf = 0.25)` bỏ sót ít nhất 1 người nhỏ trên **104 / 150 ảnh (69,33%)**, bỏ sót **1.420 / 1.496** khung bao người nhỏ GT.
    2. **Kho ứng viên (`role = pool` — 300 ảnh):** Giả lập kho ảnh chưa gán nhãn trong bước xếp hạng; nhãn Ground Truth bị ẩn hoàn toàn khi chấm điểm và chỉ được mở ra **sau khi** đã chốt danh sách Top $K = 20$ để đánh giá. Trong toàn bộ 300 ảnh `pool`, thực tế có **223 / 300 ảnh (74,33%)** chứa lỗi mục tiêu với tổng cộng **2.534** khung bao người nhỏ bị bỏ sót.
- **Quyền sử dụng và giấy phép:**
  - Dữ liệu **WiderPerson**: Chỉ sử dụng cho mục đích nghiên cứu/học thuật theo điều khoản của tác giả WiderPerson (`license_ref = WiderPerson-Academic-Research-Only`, `rights_status = allowed`, `approved_use = academic-lab-evaluation`, `share_allowed = review` — không phân phối lại toàn bộ tập dữ liệu gốc nếu không có quyền chia sẻ).
  - Mô hình **`yolo12l.pt` (`YOLOv12l`)** và **`rtdetr-l.pt` (`RT-DETR-L`)**: Sử dụng thông qua thư viện `ultralytics` (`8.4.210`, giấy phép AGPL-3.0); trọng số RT-DETR gốc từ Baidu PaddleDetection theo giấy phép Apache-2.0.

### Cài đặt và chạy lại

- **Môi trường & Phiên bản thư viện đã kiểm chứng:**
  - **Python**: `3.11.9`
  - **PyTorch**: `2.6.0+cu124` (GPU: `NVIDIA GeForce GTX 1650 with Max-Q Design`)
  - **Ultralytics**: `8.4.210`
  - **OpenCV**: `4.12.0`
  - **NumPy**: `2.2.6`
- **Cấu trúc tệp mã nguồn & Kết quả tái lập:**
  - `PoC_Small_Person_Mining.ipynb`: Notebook chính chạy toàn bộ quy trình, hiển thị bảng so sánh, biểu đồ và ảnh minh họa trực quan.
  - `src/mining_poc.py`: Module Python lõi (chạy trực tiếp từ CLI hoặc import vào notebook). Chạy tuần tự từng mô hình (`YOLOv12l` xong rồi giải phóng VRAM trước khi nạp `RT-DETR-L`) để chạy ổn định trên GPU 4GB VRAM.
  - `requirements.txt`: Danh sách thư viện và phiên bản.
  - `outputs/`: Chứa toàn bộ kết quả thực nghiệm tái lập (`results_summary.json`, `split_ids.json`, `pool_predictions.csv`, `comparison_chart.png`, `benchmark_curves.png`, `case_studies/`).
- **Tham số & Seed cố định:**
  - `SEED = 42`, `DEV_SIZE = 150`, `POOL_SIZE = 300`, `TOP_K = 20`.
  - `CONF_PRIMARY = 0.25` (`YOLOv12l`), `CONF_AUX = 0.15` (`RT-DETR-L`), `CONF_LOW = 0.10`, `IOU_MATCH = 0.50`.
  - `SMALL_AREA_PX = 1024` ($32 \times 32\text{ px}^2$ cho GT), `AUX_SMALL_AREA_PX = 1600` ($40 \times 40\text{ px}^2$ cho dự đoán của mô hình phụ).
- **Lệnh cài đặt & Chạy lại khi Demo:**
  ```bash
  pip install -r requirements.txt
  python src/mining_poc.py
  ```
  Hoặc mở `PoC_Small_Person_Mining.ipynb` và chọn **Run All**.

### Đối chứng và kết quả

- **Điều kiện so sánh & Đối chứng:**
  - Cùng kho ứng viên: `pool` gồm **300 ảnh** từ `WiderPerson val` (tổng cộng có 223 ảnh chứa lỗi và 2.534 box người nhỏ bị bỏ sót).
  - Cùng số lượng ảnh chọn: **$K = 20$ ảnh** (`evaluation_unit = image`), danh sách chi tiết 40 dòng (`20 baseline` + `20 proposed`) được ghi tại [evidence/selected.csv](evidence/selected.csv).
  - **Đối chứng (`method = baseline`):** Chọn ngẫu nhiên $K = 20$ ảnh với `seed = 42` (và đo thêm trung bình $\pm$ độ lệch chuẩn trên 10 seeds từ `42` đến `51`).
  - **Đề xuất (`method = proposed`):** Xếp hạng giảm dần theo `disagreement_score` giữa `YOLOv12l` và `RT-DETR-L` trên khung bao nhỏ (`seed = null`). Ngoài ra nhóm thực hiện benchmark mở rộng với 3 chiến lược heuristic khác (`YOLOv12l Crowd Count`, `Global Count Disagreement`, `YOLOv12l Low-Conf Small`).
- **Bảng so sánh chính tại $K = 20$ (Candidate Pool = 300 ảnh):**

| Phương pháp | Số ảnh chọn ($K$) | Số ảnh chứa lỗi (`verified=true`) | Tỷ lệ trúng (Precision@20) | Tổng box người nhỏ bị sót thu được (Yield) | TB box bỏ sót / ảnh |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Đối chứng: Chọn ngẫu nhiên (`baseline`, `seed=42`)** | **20** | **15 / 20** | **75,00%** | **199** | **9,95** |
| Chọn ngẫu nhiên (Trung bình 10 seeds `42..51`) | 20 | — | 79,50% ± 7,23% | 183,0 | 9,15 |
| YOLOv12l Crowd Count | 20 | 13 / 20 | 65,00% | 147 | 7,35 |
| Global Count Disagreement | 20 | 17 / 20 | 85,00% | 429 | 21,45 |
| YOLOv12l Low-Conf Small (`0.10 <= conf < 0.25`) | 20 | 19 / 20 | 95,00% | 464 | 23,20 |
| **Đề xuất (`proposed`: `YOLOv12l + RT-DETR-L Small`)** | **20** | **20 / 20** | **100,00%** | **694** | **34,70** |

- **Mức cải thiện so với Đối chứng (`baseline`, `seed=42`) tại $K = 20$:**
  - Tỷ lệ ảnh có lỗi mục tiêu tăng từ **15/20 (75,00%)** lên **20/20 (100,00%)**, chênh lệch **+25,00 điểm phần trăm** (gấp **1,33 lần**).
  - Tổng số khung bao người nhỏ bị bỏ sót thu thập được (Missed Small Yield) đạt **694 boxes** so với **199 boxes** của chọn ngẫu nhiên — **cao gấp 3,49 lần** (`34,70` người nhỏ bị sót/ảnh so với `9,95` người/ảnh).

- **Benchmark mở rộng đa mốc $K \in \{10, 20, 30, 50\}$ & Độ trễ suy luận (GTX 1650):**

| Phương pháp | K=10 (Prec / Yield) | K=20 (Prec / Yield) | K=30 (Prec / Yield) | K=50 (Prec / Yield) |
| :--- | :---: | :---: | :---: | :---: |
| **Random (`seed=42`)** | 90,0% / 114 | 75,0% / 199 | 70,0% / 261 | 74,0% / 528 |
| **YOLOv12l Crowd Count** | 50,0% / 44 | 65,0% / 147 | 66,67% / 239 | 68,0% / 371 |
| **Global Count Disagreement** | 80,0% / 291 | 85,0% / 429 | 86,67% / 599 | 86,0% / 821 |
| **YOLOv12l Low-Conf Small** | 100,0% / 366 | 95,0% / 464 | 96,67% / 590 | 98,0% / 905 |
| **Đề xuất (`YOLOv12l + RT-DETR-L Small`)** | **100,0% / 346** | **100,0% / 694** | **100,0% / 866** | **100,0% / 1.123** |

  - **Độ trễ suy luận trung bình:** `YOLOv12l` = **81,15 ms/ảnh**, `RT-DETR-L` = **96,29 ms/ảnh**, tổng quy trình mining = **177,44 ms/ảnh** (~5,6 ảnh/giây trên GPU GTX 1650).
  - Biểu đồ so sánh: [evidence/figures/comparison_chart.png](evidence/figures/comparison_chart.png) và [evidence/figures/benchmark_curves.png](evidence/figures/benchmark_curves.png).

![So sánh hiệu quả tìm dữ liệu lỗi](evidence/figures/comparison_chart.png)
![Benchmark đa phương pháp theo K](evidence/figures/benchmark_curves.png)

- **Minh họa 5 ảnh bằng chứng trực quan (3 ca đúng + 2 ca sai trong `evidence/figures/` và `outputs/case_studies/`):**
  1. **Ca tìm đúng #1 (`wp-010614`, Proposed Rank 1, `verified=true`):** `YOLOv12l` không bắt được người nào (`0` detections) và bỏ sót **116 / 116** người nhỏ GT trên khán đài/đám đông ở xa. Trong khi đó `RT-DETR-L` phát hiện **108** người (`+108` box nhỏ chưa khớp với YOLO), đạt `disagreement_score = 31.1666`, đưa ảnh lên Top-1. Xem hình: [evidence/figures/hit_1_010614.jpg](evidence/figures/hit_1_010614.jpg).
  2. **Ca tìm đúng #2 (`wp-013429`, Proposed Rank 2, `verified=true`):** Ảnh có 65 người (32 người nhỏ GT). `YOLOv12l` chỉ bắt được 7 người gần và bỏ sót toàn bộ **32 / 32** người nhỏ GT; `RT-DETR-L` phát hiện 71 khung bao (`+61` khung bao nhỏ bất đồng, `disagreement_score = 19.2086`). Xem hình: [evidence/figures/hit_2_013429.jpg](evidence/figures/hit_2_013429.jpg).
  3. **Ca tìm đúng #3 (`wp-007941`, Proposed Rank 3, `verified=true`):** Ảnh có 54 người (47 người nhỏ GT). `YOLOv12l` chỉ phát hiện 7 người và bỏ sót **44 / 47** người nhỏ GT; `RT-DETR-L` phát hiện 38 người (`+30` khung bao nhỏ bất đồng, `disagreement_score = 12.1298`). Xem hình: [evidence/figures/hit_3_007941.jpg](evidence/figures/hit_3_007941.jpg).
  4. **Ca lỗi bỏ sót bởi bộ lọc #4 (`wp-014193`, `disagreement_score = 0.0` nhưng có 5 người nhỏ GT bị sót):** Xem hình [evidence/figures/failure_missed_both_1_014193.jpg](evidence/figures/failure_missed_both_1_014193.jpg) (phân tích chi tiết bên dưới).
  5. **Ca lỗi ảnh độ phân giải cực lớn #5 (`wp-019381`, `3456x2304`, `disagreement_score = 0.0` nhưng có 1 người nhỏ GT bị sót):** Xem hình [evidence/figures/failure_missed_both_2_019381.jpg](evidence/figures/failure_missed_both_2_019381.jpg) (phân tích chi tiết bên dưới).

### Phân tích lỗi và bước tiếp theo

- **Phân tích các ca sai / giới hạn của phương pháp:**
  1. **Ca lỗi #1 — Lệch diện tích do suy luận toàn thân khi bị che khuất (`wp-014193` — [failure_missed_both_1_014193.jpg](evidence/figures/failure_missed_both_1_014193.jpg)):**
     - Ảnh có `5 / 5` người nhỏ GT bị `YOLOv12l` bỏ sót ở hàng sau (bị che khuất nửa dưới bởi hàng người đứng trước), nhưng `disagreement_score = 0.0`.
     - **Nguyên nhân:** `RT-DETR-L` thực tế **có nhận diện được** các người ở hàng sau (`23` detections so với `12` của `YOLOv12l`), nhưng `RT-DETR-L` dự đoán khung bao mở rộng kéo dài xuống cả phần thân bị che khuất khiến diện tích dự đoán $\text{area} \ge 1600\text{ px}^2$, trong khi nhãn GT của WiderPerson chỉ đóng khung phần đầu/vai nhìn thấy được ($\text{area} < 1024\text{ px}^2$). Do đó bộ lọc cứng `area < 1600` đã loại bỏ các khung bao bất đồng này.
  2. **Ca lỗi #2 — Ngưỡng pixel tuyệt đối trên ảnh độ phân giải cao (`wp-019381` — [failure_missed_both_2_019381.jpg](evidence/figures/failure_missed_both_2_019381.jpg)):**
     - Ảnh gốc có độ phân giải rất lớn (`3456 × 2304 px`). Ở độ phân giải này, một người ở xa dù chỉ chiếm tỷ lệ rất nhỏ so với khung hình nhưng diện tích tính theo pixel tuyệt đối trên ảnh gốc vẫn vượt ngưỡng `1600 px²`, làm bộ lọc diện tích cố định theo pixel bỏ qua sự bất đồng giữa `RT-DETR-L` (`47` dets) và `YOLOv12l` (`16` dets).
  3. **Giới hạn của tập dữ liệu đánh giá:** Tỷ lệ nền ảnh có lỗi bỏ sót người nhỏ trong `WiderPerson val` vốn đã cao (`74,33%`), nên biên độ cải thiện về mặt Precision@K tối đa bị chặn trên ở mức `100%` (`+25,0 điểm phần trăm`), dù sản lượng số lượng người nhỏ thu được (Yield) tăng vượt trội gấp `3,49 lần`.
- **Kế hoạch xử lý và kiểm chứng tiếp theo:**
  1. **Chuẩn hóa ngưỡng kích thước theo tỷ lệ khung hình:** Thay ngưỡng diện tích pixel cố định bằng diện tích/chiều cao tương đối so với kích thước ảnh ($h / H$ hoặc $\text{area} / (W \times H)$) kết hợp nới biên diện tích cho các vùng có mật độ che khuất cao để khắc phục triệt để hai ca `014193.jpg` và `019381.jpg`.
  2. **Kết hợp đa tín hiệu (Hybrid Scoring) & Khử trùng lặp:** Tích hợp thêm điểm bất định độ tin cậy thấp (`0.10 <= conf < 0.25`) của chính `YOLOv12l` (vốn đạt `Precision@20 = 95%`) với điểm bất đồng của `RT-DETR-L`, đồng thời lọc trùng lặp ngữ cảnh bằng Perceptual Hash / Embedding trước khi gửi đi gán nhãn.

### Demo và đóng góp

- **Mã nhóm:** `069`
- **Phân công đóng góp các thành viên trong nhóm (5 thành viên):**
  - **Nguyễn Huy Thiên Hòa:** Đóng góp ý tưởng thiết kế giải pháp và giao thức thử nghiệm (`protocol`) cho bài toán tìm ảnh chứa lỗi bỏ sót người nhỏ.
  - **Vũ Gia Khang:** Thiết kế thí nghiệm, xử lý dữ liệu WiderPerson (`dev = 150`, `pool = 300`) và viết pipeline đánh giá (`src/mining_poc.py`).
  - **Khưu Minh Phú:** Triển khai so sánh `YOLOv12l` + `RT-DETR-L`, trực quan hóa ca lỗi (`evidence/figures/`) và viết báo cáo tổng hợp.
  - **Trần Khánh Chi:** Kiểm tra bản quyền dữ liệu, lập bảng `data_manifest.csv` (450 mẫu) và đối chiếu quy tắc chia tập độc lập.
  - **Nguyễn Tuấn Dũng:** Xác minh kết quả Top-20 cho `baseline` và `proposed` trong `evidence/selected.csv`, kiểm thử chạy lại notebook `PoC_Small_Person_Mining.ipynb` và chuẩn bị kịch bản demo.
- **Kịch bản đã chuẩn bị để Demo:**
  1. Mở `PoC_Small_Person_Mining.ipynb` (hoặc chạy `python src/mining_poc.py`) để đối chiếu trực tiếp bảng kết quả thực nghiệm tại $K = 20$ (`Proposed: 20/20 = 100%, 694 missed small boxes` vs `Baseline: 15/20 = 75%, 199 missed small boxes`).
  2. Trình chiếu ảnh minh chứng 3-panel (`GT Missed Small | YOLOv12l | RT-DETR-L`) cho các ca tìm đúng (`hit_1_010614.jpg`, `hit_2_013429.jpg`, `hit_3_007941.jpg`) và giải thích nguyên nhân kỹ thuật của ca sai `failure_missed_both_1_014193.jpg`.
