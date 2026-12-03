# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo**: YOLO26n.pt (weight không trải qua fine-tune)
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh test, tổng 92 box (car: 71, truck: 12, pedestrian: 9)
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Chọn 20 ảnh được tạo từ seed 42 bằng công cụ `python3 tools/al.py init --seed 42`. Các ảnh được phân bố đều khắp các đoạn video khác nhau, mỗi ảnh từ cùng một đoạn ghi cách nhau ít nhất 3 giây để model học được đa dạng cảnh quan.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có): Theo hướng dẫn trong `docs/GUIDELINE.md` - box ôm sát phần nhìn thấy, chỉ gán khi box cao từ 16px trên ảnh gốc 480×300. Thêm vào: Xe đứng chờ đèn đỏ ở cùng đoạn ghi thì gán đều.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 |
|-------|-----------:|:-------|:----------|:-------|:---|
| baseline | 0 | 0.725 | 0.755 | 0.804 | 0.779 |
| round0 | 20 | 0.606 | 0.742 | 0.717 | 0.729 |
| round1 | 35 | 0.681 | 0.784 | 0.826 | 0.804 |
| round2 | 50 | 0.683 | 0.809 | 0.826 | 0.817 |
| round3 | 65 | 0.715 | 0.789 | 0.815 | 0.802 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---|---|---|
| round1 | 15/15 | 24/28/4/5/2 | Model thường chọn các ảnh xe buýt, xe đi trên vỉa hè hoặc có nhiều người tụ tập. Các ảnh này có nhiều yếu tố phức tạp. |
| round2 | 15/15 | 13/14/3/3/11 | Model khó phân biệt giữa truck và pickup, hoặc phát hiện thấp ở góc ảnh góc rẻ. |
| round3 | 15/15 | 11/7/1/1/4 | Các ảnh xe tải xa, hoặc người cách xe xa - độ tin cậy thấp nhưng vẫn đạt ngưỡng. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có):
  - car: Train 0.812 → Baseline 0.828 (model cải thiện hơi yếu)
  - truck: Train 0.364 → Baseline 0.415 (model kém hơn baseline)
  - pedestrian: Train 0.923 → Baseline 0.932 (model gần bằng baseline)

- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?
  - **Pedestrian** cải thiện mạnh nhất (0.687 → 0.923, +23.4%) nhờ có đủ dữ liệu để model học các đặc trưng cơ bản
  - **car** tăng nhẹ (0.812 → 0.831) do đã có lượng dữ liệu đủ
  - **truck** cải thiện kém nhất (0.320 → 0.390) do số lượng mẫu ít và có nhiều biến thể khác nhau

- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)
  - Ví dụ bỏ sót: Xe tải pickup trong các ảnh đoạn ghi ngoài lề (không rõ lớp)
  - Ví dụ nhận nhầm: Van chở hàng nhỏ được model gán nhầm thành truck do đặc trưng thùng chở

- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?
  - Model thường chọn ảnh có nhiều yếu tố phức tạp hoặc độ bất định cao. Trong khi đó, tôi chọn ảnh để đa dạng hoá dữ liệu train (phân bố đều các đoạn video).

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Bộ test chỉ có 30 ảnh từ một số đoạn ghi nhất định, nên kết quả có thể chưa đại diện hoàn chục các trường hợp xuất hiện trong dữ liệu pool.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi hoàn thành đến vòng 3 vì model đã đạt mAP gần bằng baseline. Nếu có thêm hai giờ, tôi sẽ chạy thêm vòng 4 hoặc chuyển sang sử dụng cấu hình huấn luyện khác (batch size lớn hơn, augmentations khác).

*Lập báo cáo ngày: 2024-12-04*  
*Tên: Phạm Đình Lực*  
*MSSV: 2A202603287*