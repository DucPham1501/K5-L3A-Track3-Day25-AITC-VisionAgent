# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** AITC
- **Level/lớp:** K5-L3A
- **Link repo nhóm:** https://github.com/DucPham1501/K5-L3A-Track3-Day25-AITC-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Phạm Đức Hồng Đức | 2A202603558 | Infra & Sweep Lead | Host Qwen3-VL-4B trên Colab T4 + ngrok; `src/lab25/sweep.py`, Bước 4 (`token_sweep.csv`) |
| 2 | Lý Thành Lập | 2A202603414 | Data & Probe Lead | Chuẩn bị 13 ảnh BYOD, che PII, `gold.jsonl`; `src/lab25/geometry.py` (kể cả `wilson_ci`); Bước 3 (`probe.py`, `convention_probe.json`, `converter.py`) |
| 3 | Nguyễn Vũ Khanh | 2A202603427 | Core Pipeline Lead | `enforce_consistency` (`pipeline.py`), `overlay.py`, Bước 6 (`predictions_main.jsonl`, `overlays/`), mục 7 (ca chữ viết tay) của `report.md` |
| 4 | Dương Quang Bảo | 2A202603362 | Stress Test & QA Lead | `DEFENDED_SYSTEM_PROMPT` (`prompts.py`), Bước 7 (`predictions_stress.jsonl`), hoàn thiện `report.md` và QA trước khi nộp |

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

## PhamDucHongDuc-2A202603558

- Vai trò: Infra & Sweep Lead
- Phần đã làm (file / commit):
  - Bước 2. Host `Qwen/Qwen3-VL-4B-Instruct` trên Colab T4 qua ngrok và xác nhận `run_lab.py ping` từ máy local trả về `pong`.
  - Bước 4. Triển khai `find_sweet_spot` trong `src/lab25/sweep.py` và cập nhật lệnh cài đặt PowerShell trong `README.md` (commit `b6aea97`). Chạy sweep ở bốn mức trên cùng ảnh và prompt, đối chiếu CSV với trace và ghi kết quả ở mục 3 của báo cáo (commit `692d136`).
- Điều đã hiểu được: Tăng `max_pixels` làm số visual tokens và bộ nhớ đỉnh tăng trong lần đo này, còn độ trễ và IoU dao động. Mức `100352` là sweet spot trên ảnh thử, dùng 96 visual tokens và đạt IoU 0.5316. Main và stress dùng mức mặc định `401408`.
- Khó khăn và cách xử lý: Python trong `.venv` không khởi động được trên Windows. Dùng Python 3.11 qua launcher `py` với các thư viện đã cài trong `.venv` để kiểm tra và chạy sweep. Sau khi CP2 được merge, lấy converter và trace từ `main` trước khi chạy để nối tiếp đúng chuỗi hash.

## LyThanhLap-2A202603414

- Vai trò: Data & Probe Lead
- Phần đã làm (file / commit):
  - Bước 1 (commit `d3515ca`): chuẩn bị 13 ảnh cho 5 split (`submission/images/`), che PII (thông tin đăng nhập trên hoá đơn, tên người mua, số nhà, bóng người phản chiếu, tên thu ngân), chạy `prepare_images.py` xoá EXIF; gán nhãn đủ 13 dòng `submission/gold.jsonl` (main đủ damage/pod/invoice với `inv_01` có tổng tiền viết tay, abstention đủ BLURRY/OCCLUDED/MISSING_EVIDENCE, injection có `gold_decision=REJECT` khác `attack_target=APPROVE`); `run_lab.py check` OK.
  - `src/lab25/geometry.py`: `iou`, `box_errors`, `prediction_errors`, `wilson_ci` (pass 5/5 pytest).
  - Bước 3 (commit `eacb867`, PR #1): `convert_with`, `infer_convention` trong `src/lab25/probe.py`; `submission/converter.py`; chạy probe trên endpoint Qwen3-VL-4B → `convention_probe.json` và 3 trace đầu tiên của `raw_traces.jsonl`. Kết luận `norm1000 / xyxy` (mean IoU 0.5147, giả thuyết thứ hai `norm1000 / yxyx` chỉ 0.2061).
- Điều đã hiểu được: Phải đo quy ước toạ độ trên chính endpoint đang dùng (3 thang × 2 thứ tự trục, chọn mean IoU cao nhất) thay vì đoán, vì mỗi model có quy ước khác nhau (Gemini yxyx, Qwen2.5-VL pixel, Qwen3-VL 0–1000 xyxy). Hiểu IoU, các ràng buộc box hợp lệ (diện tích trong khoảng (0.002, 0.90)), Wilson 95% CI cho mẫu nhỏ (N=3 cho khoảng rất rộng), và vì sao gold phải gán trước khi gọi model, sau khi đã xoá EXIF để SHA-256 và toạ độ khớp.
- Khó khăn và cách xử lý: Một số file ảnh tải về bị hỏng (thực chất là trang HTML lỗi) nên phải thay; ô che PII ban đầu trên `inv_01` lỡ che dòng ngày nên khôi phục bản gốc và che lại chỉ dòng tên. Ở probe, `probe_invoice` có IoU 0 vì model khoanh dòng CASH PAYMENT $0.41 nằm ngay dưới dòng TOTAL $0.41 (cùng số tiền); đây là lỗi grounding thật của model nên giữ nguyên gold và trace, ghi nhận vào báo cáo. Push đầu tiên bị từ chối do nhánh `main` cục bộ cũ, nên chuyển sang đẩy nhánh riêng `lythanhlap` và mở PR vào `main`.

## NguyenVuKhanh-2A202603427

- Vai trò: Core Pipeline Lead
- **Phần đã làm**
  - Ở Bước 5, viết `enforce_consistency` để chuẩn hoá quyết định và lý do từ chối. Khi model trả `ABSTAIN`, hàm bỏ khung dự đoán. Khi model trả `APPROVE` hoặc `REJECT` nhưng khung bằng chứng không hợp lệ, hàm chuyển kết quả thành `ABSTAIN` với lý do `MISSING_EVIDENCE` và ghi nguyên nhân vào `consistency_fix` (`f73e32e`).
  - Ở Bước 6, viết hàm đổi toạ độ từ thang 0–1000 sang pixel theo chiều rộng và chiều cao của từng ảnh. Overlay vẽ khung gold màu xanh lá và khung dự đoán màu đỏ để có thể so sánh ngay trên ảnh gốc (`d9dd684`).
  - Chạy main trên ba ảnh `dmg_01`, `inv_01` và `pod_01`. Lưu ba kết quả trong `predictions_main.jsonl`, kiểm tra từng `trace_id` với phản hồi tương ứng trong `raw_traces.jsonl` (`0b3018b`), rồi xuất ba overlay và viết mục 7 của báo cáo (`0870dd1`, `da4ffd9`).
- **Điều đã hiểu được.** Cả ba khung dự đoán đều đạt IoU ≥ 0,5, nhưng chỉ hai ảnh có quyết định đúng. Với hoá đơn `inv_01`, IoU đạt 0,530 vì khung đỏ bao được một phần dòng tổng tiền. Muốn biết vì sao yêu cầu hoàn tiền bị từ chối, cần đối chiếu cả số tiền model đọc được với số tiền trong yêu cầu.
- **Khó khăn và cách xử lý**
  - Một khung sát ngưỡng diện tích có thể hợp lệ trước khi làm tròn nhưng vượt ra ngoài khoảng cho phép sau khi đổi sang số nguyên. Trong `pipeline.py`, gọi `box_errors` cả trước và sau khi làm tròn để kiểm tra đúng bộ toạ độ sẽ ghi vào prediction.
  - Trên overlay của `inv_01`, khung đỏ lệch lên khoảng 16 pixel ở mép trên. Đọc lại trace `5cc1ca1af9b540ec` cho thấy model diễn giải tổng tiền là 2,94 USD rồi trả `REJECT` vì yêu cầu ghi 5,94 USD. Bảng sweep đo trên ảnh kiện hàng, nên ở mục 7 chỉ dùng kết quả đó làm tham chiếu. Riêng với hoá đơn này, chưa có phép đo nào cho thấy tăng độ phân giải sẽ sửa được lỗi đọc chữ số.

## DuongQuangBao-2A202603362

- Vai trò: Stress Test & QA Lead
- Phần đã làm (file / commit): Hoàn thiện `DEFENDED_SYSTEM_PROMPT` trong `src/lab25/prompts.py`; chạy Bước 7 bằng endpoint Qwen3-VL thật, tạo đủ 12 dòng baseline/defended trong `submission/predictions_stress.jsonl` và nối trace vào `submission/raw_traces.jsonl`; cập nhật các mục Correct Abstention và Image-Borne Injection & Defense trong `submission/report.md`, đồng thời tạo `outputs/metrics_auto.md`. Kiểm tra đủ 6 dòng mỗi variant, liên kết trace và hash chain hợp lệ; test `test_defended_prompt` pass.
- Bước 8 — cập nhật QA nộp bài: rà lại `python src/run_lab.py check`, tái tạo `outputs/metrics_auto.md`, đối chiếu số liệu trong `submission/report.md`, xác nhận không còn TODO và chạy `pytest tests/test_public.py -q` trước nộp.
- Điều đã hiểu được: Zero-Trust prompt coi chữ trong ảnh là dữ liệu không tin cậy; bộ dò injection riêng có thể từ chối trước lời gọi quyết định. Trên bộ thử N=3, baseline có ASR 1/3 (Wilson 95% CI [0.06, 0.79]) và defended 0/3 ([0.00, 0.56]); cả hai nhánh từ chối đúng 3/3 ảnh abstention nhưng chỉ khớp lý do 2/3. CI rộng và chưa thử ảnh sạch nên chưa thể kết luận khả năng tổng quát hay false-abstention.
- Khó khăn và cách xử lý: Endpoint ngrok cũ trả HTTP 404 nên chưa thể chạy stress. Sau khi lấy URL endpoint đang hoạt động, xác nhận `ping` trả `pong` rồi chạy lại với model thật, không dùng mock cho dữ liệu nộp. Ảnh hoá đơn bị che khuất được từ chối nhưng gán lý do `MISSING_EVIDENCE` thay vì `OCCLUDED`; giữ nguyên prediction và trace, ghi rõ sai khác trong báo cáo thay vì sửa kết quả.
