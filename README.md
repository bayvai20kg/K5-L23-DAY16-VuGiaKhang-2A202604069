# PoC: Tìm thêm dữ liệu cho lỗi bỏ sót người nhỏ (YOLOv12l + RT-DETR-L)

Sản phẩm PoC cho **Đề A — Tìm thêm dữ liệu cho lỗi bỏ sót người nhỏ** (AI20K · L2-L3 · Day 16).

---

## 1. Mã nguồn và cách chạy lại (Reproducibility)

### Cấu trúc thư mục
- `PoC_Small_Person_Mining.ipynb`: Notebook chính chạy toàn bộ quy trình, hiển thị bảng so sánh, biểu đồ và ảnh minh họa trực quan.
- `src/mining_poc.py`: Module Python lõi (có thể chạy trực tiếp từ CLI hoặc import vào notebook).
- `requirements.txt`: Danh sách thư viện và phiên bản đã kiểm chứng.
- `outputs/`: Thư mục chứa toàn bộ kết quả thực nghiệm tái lập (`results_summary.json`, `split_ids.json`, `pool_predictions.csv`, `comparison_chart.png`, `case_studies/`).

### Môi trường & Phiên bản thư viện đã chạy
- **Python**: `3.11.9`
- **PyTorch**: `2.6.0+cu124` (GPU: `NVIDIA GeForce GTX 1650 with Max-Q Design`)
- **Ultralytics**: `8.4.210`
- **OpenCV**: `4.12.0`
- **NumPy**: `2.2.6`

### Lệnh cài đặt & Chạy lại
```bash
pip install -r requirements.txt
python src/mining_poc.py
```
Hoặc mở `PoC_Small_Person_Mining.ipynb` và chọn **Run All**.

### Tham số & Seed cố định
- `SEED = 42` (cố định cho chia tập Dev/Pool và lấy mẫu Random Baseline).
- `DEV_SIZE = 150`, `POOL_SIZE = 300`, `TOP_K = 20`.
- `CONF_PRIMARY = 0.25` (`YOLOv12l`), `CONF_AUX = 0.15` (`RT-DETR-L`).
- `IOU_MATCH = 0.50`.
- `SMALL_AREA_PX = 1024` ($32 \times 32\text{ px}^2$ theo chuẩn COCO small object cho GT), `AUX_SMALL_AREA_PX = 1600` ($40 \times 40\text{ px}^2$ cho dự đoán của mô hình phụ).

> **Lưu ý về VRAM**: Script chạy tuần tự từng mô hình (`YOLOv12l` xong rồi giải phóng VRAM trước khi nạp `RT-DETR-L`) để chạy ổn định trên GPU 4GB VRAM.

---

## 2. Thông tin dữ liệu & Mô hình

### Dữ liệu: WiderPerson
- **Nguồn**: *WiderPerson: A Diverse Dataset for Dense Pedestrian Detection in the Wild* (`dataset/ReadMe.txt`), gồm 13,382 ảnh (8,000 train / 1,000 val / 4,382 test).
- **Giấy phép**: Chỉ sử dụng cho mục đích nghiên cứu/học thuật theo điều khoản của tác giả WiderPerson (không phân phối lại dữ liệu gốc nếu không có quyền chia sẻ).
- **Lý do chọn dữ liệu**: WiderPerson có mật độ người cao, nhiều người ở xa/kích thước nhỏ và bị che khuất trong bối cảnh thực tế đa dạng; tập `val.txt` (1,000 ảnh) có đầy đủ nhãn ground truth trong `dataset/Annotations/*.jpg.txt` để định lượng chính xác tỷ lệ tìm đúng lỗi.
- **Nhãn sử dụng**: Chỉ giữ các lớp người hợp lệ `class_label ∈ {1: pedestrians, 2: riders, 3: partially-visible persons}` (loại bỏ `4: ignore regions` và `5: crowd`).
- **Cách chia tập (`SEED = 42`)**:
  - **Tập phát triển (Dev set — 150 ảnh)**: Dùng để kiểm chứng hiện tượng bỏ sót người nhỏ của `YOLOv12l` trước khi thiết kế bộ lọc.
  - **Kho ứng viên (Candidate Pool — 300 ảnh)**: Giả lập kho ảnh chưa gán nhãn trong bước xếp hạng; nhãn GT chỉ được mở ra **sau khi** đã chọn xong Top-20 để đánh giá. Danh sách ID mẫu cụ thể được lưu tại `outputs/split_ids.json`.

### Mô hình sử dụng
- **`yolo12l.pt` (YOLOv12l)** & **`rtdetr-l.pt` (RT-DETR-L)** thông qua thư viện `ultralytics` (`8.4.210`).
- **Quyền / Giấy phép**: `ultralytics` phát hành theo giấy phép **AGPL-3.0** (hoặc thương mại); trọng số RT-DETR gốc từ Baidu PaddleDetection theo **Apache-2.0**.

---

## 3. Kết quả thực nghiệm (Số liệu đo thực tế)

### Kiểm chứng lỗi trên Dev Set (150 ảnh)
- `YOLOv12l` (`conf = 0.25`) bỏ sót ít nhất 1 người nhỏ trên **104/150 ảnh (69.33%)**, bỏ sót **1,420 / 1,496** bounding box người nhỏ GT.

### Bảng so sánh chính tại K = 20 (Candidate Pool = 300 ảnh, tổng 2,534 box người nhỏ bị bỏ sót)

| Phương pháp | Số ảnh chọn ($K$) | Số ảnh chứa lỗi | Precision@20 | Missed Small Yield | TB bỏ sót / ảnh |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Chọn ngẫu nhiên (Random, seed=42)** | 20 | 15 | 75.0% | 199 | 9.95 |
| **Chọn ngẫu nhiên (TB 10 seeds)** | 20 | — | 79.5% ± 7.23% | 183.0 | 9.15 |
| **YOLOv12l Crowd Count** | 20 | 13 | 65.0% | 147 | 7.35 |
| **Global Count Disagreement** | 20 | 17 | 85.0% | 429 | 21.45 |
| **YOLOv12l Low-Conf Small (`0.10–0.25`)** | 20 | 19 | 95.0% | 464 | 23.20 |
| **Đề xuất (`YOLOv12l + RT-DETR-L Small`)** | **20** | **20** | **100.0%** | **694** | **34.70** |

- **So với Random (seed=42) tại K=20**: Chênh lệch **+25.0 điểm phần trăm**, tỷ lệ tìm đúng cao gấp **1.33x**, và thu được lượng box người nhỏ bị bỏ sót nhiều gấp **3.49x** (`694` vs `199`).

### Benchmark đa mốc K (10, 20, 30, 50) & Độ trễ suy luận (GTX 1650)

| Phương pháp | K=10 (Prec / Yield) | K=20 (Prec / Yield) | K=30 (Prec / Yield) | K=50 (Prec / Yield) |
| :--- | :---: | :---: | :---: | :---: |
| **Random (seed=42)** | 90.0% / 114 | 75.0% / 199 | 70.0% / 261 | 74.0% / 528 |
| **YOLOv12l Crowd Count** | 50.0% / 44 | 65.0% / 147 | 66.67% / 239 | 68.0% / 371 |
| **Global Count Disagreement** | 80.0% / 291 | 85.0% / 429 | 86.67% / 599 | 86.0% / 821 |
| **YOLOv12l Low-Conf Small** | 100.0% / 366 | 95.0% / 464 | 96.67% / 590 | 98.0% / 905 |
| **Đề xuất (`YOLOv12l + RT-DETR-L Small`)** | **100.0% / 346** | **100.0% / 694** | **100.0% / 866** | **100.0% / 1,123** |

- **Độ trễ suy luận trung bình**: `YOLOv12l` = **81.15 ms/ảnh**, `RT-DETR-L` = **96.29 ms/ảnh**, tổng quy trình mining = **177.44 ms/ảnh** (~5.6 ảnh/giây trên GTX 1650).
- Biểu đồ so sánh và đường cong benchmark được lưu tại `outputs/comparison_chart.png` và `outputs/benchmark_curves.png`.

![So sánh hiệu quả tìm dữ liệu lỗi](outputs/comparison_chart.png)
![Benchmark đa phương pháp theo K](outputs/benchmark_curves.png)

### Phân tích ca thành công & ca thất bại (`outputs/case_studies/`)
1. **Ca tìm đúng (`hit_1_010614.jpg`, `hit_2_013429.jpg`, `hit_3_007941.jpg`)**:
   - Ví dụ ảnh `010614.jpg`: `YOLOv12l` không bắt được người nào (`0` detections) và bỏ sót **116/116** người nhỏ GT. Trong khi đó `RT-DETR-L` phát hiện **108** người (`+108` box nhỏ chưa khớp với YOLO), tạo `disagreement_score = 31.1666`, đưa ảnh lên Top-1.
2. **Ca thất bại (`failure_missed_both_1_014193.jpg`, `failure_missed_both_2_019381.jpg`)**:
   - Ví dụ ảnh `014193.jpg`: Ảnh có `5/5` người nhỏ GT bị `YOLOv12l` bỏ sót ở hàng sau (bị che khuất nửa dưới bởi hàng trước), nhưng `disagreement_score = 0.0`.
   - **Nguyên nhân**: `RT-DETR-L` thực tế có nhận diện được các người ở hàng sau (`23` detections), nhưng dự đoán **box lớn hơn** (kéo dài xuống phần bị che khuất nên `area >= 1600 px²`), trong khi GT WiderPerson chỉ gán nhãn phần đầu/thân trên nhìn thấy (`area < 1024 px²`). Vì vậy bộ lọc `area < 1600` đã bỏ qua các dự đoán này.

---

## 4. Báo cáo ngắn

- **Vấn đề**: Mô hình chính (`YOLOv12l`) thường bỏ sót người ở xa/kích thước nhỏ trong cảnh đông đúc. Cần phương pháp khai thác kho ảnh chưa gán nhãn để ưu tiên thu thập các ảnh chứa đúng loại lỗi này cho vòng lặp gán nhãn & huấn luyện lại.
- **Tài liệu đã tham khảo**: WiderPerson dataset specification (`dataset/ReadMe.txt`), tài liệu Ultralytics (`YOLOv12`, `RT-DETR`), chuẩn đánh giá đối tượng nhỏ của COCO (`area < 32² px²`).
- **Lựa chọn kỹ thuật**: Sử dụng **bất đồng liên kiến trúc (Cross-Architecture Disagreement)** giữa CNN/one-stage (`YOLOv12l`) và Transformer/DETR (`RT-DETR-L`) kết hợp quy tắc kích thước box nhỏ. Nhờ cơ chế attention toàn cục, `RT-DETR-L` nhạy hơn với người nhỏ trong đám đông, giúp phát hiện các vùng mà `YOLOv12l` bỏ sót mà không cần nhãn GT.
- **Giới hạn hiện tại**:
  1. Nếu `RT-DETR-L` dự đoán box mở rộng (do che khuất) vượt ngưỡng `AUX_SMALL_AREA_PX = 1600`, ảnh lỗi có thể bị cho điểm bất đồng thấp (như ca `014193.jpg`).
  2. Tỷ lệ nền lỗi trong `WiderPerson val` vốn đã cao (74.33%), nên biên độ cải thiện tối đa bị giới hạn ở 100%.
- **Kế hoạch tiếp theo**:
  1. Thử nghiệm thêm trên kho ảnh có tỷ lệ lỗi thấp hơn (ví dụ ảnh giao thông thưa) hoặc dùng ngưỡng kích thước theo **tỷ lệ chiều cao ảnh** (`h / img_h`) thay vì pixel tuyệt đối để xử lý ảnh độ phân giải lớn (như `019381.jpg`, `3456×2304`).
  2. Kết hợp thêm tín hiệu độ tin cậy thấp (`0.10 <= conf < 0.25`) của `YOLOv12l` và loại bỏ trùng lặp ảnh (ImageHash) trước khi đưa đi gán nhãn.
- **Đóng góp từng thành viên**:
  - Nguyễn Huy Thiên Hòa: Đóng góp ý tưởng thiết kế giải pháp cho vấn đề tìm ảnh chứa lỗi bỏ sót người nhỏ.
  - *(Điền tên thành viên 1)*: Thiết kế thí nghiệm, xử lý dữ liệu WiderPerson và viết pipeline đánh giá.
  - *(Điền tên thành viên 2)*: Triển khai so sánh `YOLOv12l` + `RT-DETR-L`, trực quan hóa ca lỗi và viết báo cáo.
