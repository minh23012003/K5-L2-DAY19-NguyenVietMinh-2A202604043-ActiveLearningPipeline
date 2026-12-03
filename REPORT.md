# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (trọng số COCO), dùng chung cho baseline và mọi vòng. Cấu hình giữ nguyên: 50 epoch; imgsz 640; `freeze=23` (theo `results/*/metrics.json`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh test từ R04, R05, R06; tổng 96 box: `car` 76, `truck` 8, `pedestrian` 12.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Chạy `al.py init --seed 42` và giữ nguyên danh sách gợi ý. 20 ảnh trải đủ 7 đoạn ghi của pool: R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 2 ảnh; ảnh cùng đoạn cách nhau ít nhất 3 giây. Lý do: lấy từ nhiều đoạn để tập train đầu có nhiều tình huống (khung cảnh đường, ánh sáng, mật độ xe) hơn, tránh 20 ảnh gần giống nhau trong cùng một đoạn; tôi không đổi ảnh vì không có tiêu chí nội dung rõ ràng để thay. Sau khi gán: 47 box (`car` 36, `truck` 5, `pedestrian` 6); 4/20 ảnh không có vật đạt tiêu chí (d19_039, d19_155, d19_195, d19_278).
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Box xe dừng ở cản sau, không tính móc kéo hay khớp nối rơ-moóc nhô ra phía sau (guideline chỉ nhắc gương, cản và bánh xe). Áp dụng cho mọi ảnh có móc kéo ở bộ test và các vòng train; tôi không ghi lại ID cụ thể.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.594 | 0.745 | 0.760 | 0.753 | 0.827 | 0.226 | 0.728 |
| round0 | 20 | 0.660 | 0.786 | 0.802 | 0.794 | 0.911 | 0.445 | 0.623 |
| round1 | 35 | 0.741 | 0.802 | 0.844 | 0.822 | 0.901 | 0.625 | 0.698 |
| round2 | 50 | 0.732 | 0.808 | 0.833 | 0.821 | 0.916 | 0.567 | 0.713 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 59 / 6 / 0 / 10 / 11 | d19_191 (uncertainty 0,977 – cao nhất; 7 box conf ≥ 0,05; sau duyệt còn 4 `car` + 1 `truck`); d19_117 (model gợi ý cả `car` lẫn `truck` chồng lên cùng một xe, tôi xóa một box và giữ `car`). Vì sao phân vân: ở cả hai ảnh model ra cùng lúc box `car` và box `truck` gần trùng nhau trên một xe, tức là phân vân đúng ở ranh giới `car`/`truck`; cả hai ảnh còn có xe tải nhỏ (cao 16–25 px) bị model bỏ sót và tôi phải thêm. |
| round2 | 15 / 15 | 38 / 4 / 0 / 3 / 2 | d19_177 (uncertainty 0,874 – cao nhất; 6 box conf ≥ 0,05; sau duyệt 6 `car`); d19_048 và d19_061 (model không ra box nào nên nhận điểm 0,5; sau duyệt đúng là 0 box). Vì sao phân vân: ở d19_177 là cụm xe nhỏ (cao 17–28 px) đứng sát và chồng nhau; một box gợi ý ôm lẫn hai xe nên tôi thu box lại và thêm 2 xe bị sót. d19_048 và d19_061 không phải do phân vân mà do quy tắc chọn: ảnh không có box nào nhận điểm 0,5. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Model cuối (round2, 50 ảnh train) đạt mAP50 0,732 so với 0,594 của baseline (+0,138); precision 0,745 → 0,808; recall 0,760 → 0,833. Theo lớp: `car` 0,827 → 0,916 (+0,088); `truck` 0,226 → 0,567 (+0,341); `pedestrian` 0,728 → 0,713 (−0,015). mAP cao nhất ở round1 (0,741), round2 thấp hơn 0,009.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? Cải thiện nhiều nhất là `truck` (+0,341). Baseline có 11 FP `truck`, trong đó 8 box nằm đúng lên xe tôi gán `car` (cao 28–111 px; d19_024, d19_037, d19_049, d19_084, d19_184, d19_220, d19_272, d19_280); round2 chỉ còn 1 FP `truck`. Giả thuyết: COCO coi nhiều pickup/SUV lớn là truck, còn guideline xếp pickup thùng thấp vào `car`; train trên nhãn theo guideline đã sửa được độ lệch định nghĩa này. Kém nhất là `pedestrian`, lớp duy nhất thấp hơn baseline (recall 7/12 → 5/12). Giả thuyết: train chỉ có 14 box `pedestrian` trên 50 ảnh (so với 143 `car`, 10 `truck`); với `freeze=23` chỉ đầu phát hiện được train lại nên số ví dụ người quá ít để giữ được khả năng nhận người vốn đã tốt của COCO.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) Bỏ sót (round2, FN = 16): d19_266 có 5 người, model chỉ bắt được 2 người bên phải (x ≈ 326–364); hai người ở x ≈ 278–298 và x ≈ 309–321 (cao 45 và 44 px) không có dự đoán nào từ 0,25. Giả thuyết: train quá ít người nên sau khi fine-tune model yếu đi ở lớp này – baseline COCO vẫn bắt được người ở x ≈ 309–321 (conf 0,31) nhưng round2 thì không; người ở x ≈ 278–298 bị cả baseline lẫn round2 bỏ sót nên là ca khó hơn và cần thêm ví dụ tương tự trong train. Nhận nhầm (round2, FP = 19): d19_037 có một `truck` cao 27 px bị đoán là `car` với conf 0,90 (IoU 0,92), tính thành 1 FP `car` và 1 FN `truck`. Đây là kiểu lỗi chung: 4/5 truck bị sót đều bị gọi là `car` (d19_037, d19_070, d19_170 ×2, d19_212) và d19_037, d19_170, d19_212 bị nhầm như vậy ở cả 4 lần đo (baseline, round0, round1, round2). Giả thuyết: mất cân bằng lớp (train 10 `truck` so với 143 `car`) cộng với kích thước nhỏ (các truck này chỉ cao 16–27 px, trừ d19_070) nên model ít chi tiết để phân biệt và nghiêng về lớp đông hơn. Ví dụ thêm ở d19_253: một người bị đoán là `car` (conf 0,90); xem lại ảnh tôi thấy đúng là người nhưng ảnh mờ, không rõ chân nên box tôi vẽ bị lệch chiều cao, box bè ngang làm vật trông giống xe.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 tôi chọn trải đều 7 đoạn: 2,35 box/ảnh và 4/20 ảnh trống. Ở round1 model chọn ảnh đông xe hơn: 5,0 box/ảnh, không ảnh trống, uncertainty 0,80–0,98, dồn vào R03 và R07 (mỗi đoạn 4 ảnh); vòng này tăng mAP nhiều nhất (+0,081). Tuy vậy 67/75 box vẫn là `car` (chỉ 4 `truck`, 4 `pedestrian`), nên chọn theo độ bất định không tự bù cho lớp yếu. Ở round2 uncertainty thấp hơn (0,50–0,87), 3,0 box/ảnh, 2 ảnh trống và chỉ 1 `truck`; mAP giảm nhẹ 0,741 → 0,732, chủ yếu do `truck` 0,625 → 0,567: d19_070 (truck cao 67 px) được round0 và round1 nhận đúng nhưng round2 gọi là `car` (conf 0,45). Mức chênh này nằm trong độ nhiễu của bộ test (mục 5).

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Test chỉ có 8 `truck` và 12 `pedestrian`, nên 1 box truck tương đương 12,5% recall `truck` và 1 người tương đương 8,3% recall `pedestrian`; chỉ riêng d19_266 đã chiếm 3/7 FN `pedestrian` của round2. Vì vậy chênh 0,009 mAP giữa round1 và round2 có thể chỉ là nhiễu, không đủ để kết luận vòng 2 làm model kém đi. Test chỉ gồm 3 đoạn ghi (R04–R06) và không có cảnh đêm nên kết quả khó khái quát sang điều kiện khác. Nhãn test của tôi cũng có chỗ chưa sát (d19_253, ảnh mờ).
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng ở vòng 2 vì đã đủ các vòng rubric yêu cầu; vòng 3 là tự chọn và không cộng điểm. Nếu có thêm hai giờ, tôi sẽ làm vòng 3 với 15 ảnh đã có trong `selections/round3.txt`, rồi chủ động bổ sung ảnh có `truck` và người đi bộ để cân bằng lớp (ví dụ ưu tiên ảnh bất định mà model dự đoán `truck`/`pedestrian`), và kiểm lại các box test ở ảnh mờ như d19_253 trước khi làm một lần đo mới.
