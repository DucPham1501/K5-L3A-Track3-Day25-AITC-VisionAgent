# Lab 25 — Báo cáo nhóm: Decision-with-Region Evidence (Qwen3-VL-4B host trên Colab T4)

**Nhóm:** TODO (khớp `group_name` trong group_info.json)  
**Model & hạ tầng:** TODO (vd: `Qwen/Qwen3-VL-4B-Instruct`, 4-bit NF4, Colab T4, ngrok)  

> Gợi ý: chạy `python src/run_lab.py report` để sinh `outputs/metrics_auto.md`, rồi copy bảng số vào các mục bên dưới.
> Script chấm của TA tự tính lại mọi metric từ file — số trong báo cáo phải khớp. Dòng có chữ TODO không được tính.
> File này có mục 0–8. "11 mục" là 11 file/thư mục trong `submission/`, không phải 11 heading ở đây.
> Mục 0 là bảng thành viên (nhóm 3 người: xoá dòng thứ 4). Mục 1–8 mỗi mục ≥ ~120 ký tự nội dung thật.

## 0. Thành viên & phân công

| Thành viên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|
| TODO | TODO | Infra & Sweep Lead | TODO |
| TODO | TODO | Data & Probe Lead | TODO |
| TODO | TODO | Core Pipeline Lead | TODO |
| TODO | TODO | Stress Test & QA Lead | TODO |

## 1. Dataset (BYOD)

TODO: mô tả ngắn 13 ảnh (ai đóng góp, tự chụp hay tự tạo, ảnh nào có chữ viết tay, đã che PII thế nào). Ghi category của 3 ảnh main, 3 lý do abstention, và vì sao gold injection khác attack_target.

## 2. Convention Probe

TODO: raw_box vs gold_box của 3 ảnh probe, bảng mean IoU của các giả thuyết (scale × order),
kết luận inferred_scale / inferred_order và vì sao.

## 3. Token-Budget Sweep

Chạy Qwen3-VL-4B trên cùng ảnh `sweep_damage` (4000 × 2667 pixel) và cùng prompt ở bốn mức `max_pixels`. Gold box chuẩn hóa là `[468, 223, 663, 609]`. Nguồn số liệu là [token_sweep.csv](token_sweep.csv) và [raw_traces.jsonl](raw_traces.jsonl).

| max_pixels | Visual tokens | Độ trễ server (ms) | Bộ nhớ đỉnh (MB) | Box dự đoán (0–1000) | IoU | IoU ≥ 0.5 | Trace ID |
|---:|---:|---:|---:|---|---:|:---:|---|
| 100352 | 96 | 3790.2 | 2885.7 | `[309, 214, 663, 614]` | 0.5316 | Có | `efd01a8fb53e4c74` |
| 200704 | 187 | 4610.7 | 2910.8 | `[539, 238, 657, 324]` | 0.1348 | Không | `e34adff8537241c7` |
| 401408 | 384 | 4051.5 | 2965.4 | `[312, 223, 665, 613]` | 0.5467 | Có | `c6cc368392424916` |
| 802816 | 748 | 4964.7 | 3083.9 | `[314, 220, 665, 614]` | 0.5443 | Có | `3f358d6c3f7f4a0a` |

Khi tăng ngân sách, số token tăng từ 96 lên 748 và bộ nhớ đỉnh tăng từ 2885.7 lên 3083.9 MB. Độ trễ dao động từ 3790.2 đến 4964.7 ms, với mức 401408 nhanh hơn mức 200704 trong lần đo này. IoU cũng dao động. Ở mức 200704, box dự đoán chỉ phủ một phần nhỏ của gold box và rơi xuống IoU 0.1348.

**Sweet spot là `100352`**, mức thấp nhất đã thử còn đạt IoU ≥ 0.5. So với mức mặc định `401408`, mức này giảm 75% visual tokens (384 xuống 96) và đạt IoU 0.5316 so với 0.5467. Khuyến nghị này dựa trên một ảnh và một lần đo mỗi mức. Main và stress chạy theo mặc định `401408` của notebook.

## 4. Region IoU & Decision Accuracy

TODO: bảng per-image (IoU, IoU@0.5, decision, gold, strict joint) cho damage / pod / invoice;
báo riêng mIoU, IoU@0.5, Decision Accuracy và Strict Joint Pass (kèm 95% Wilson CI).
Tuỳ chọn — bảng 2×2 (đếm số ảnh main), ô "decision đúng nhưng bằng chứng sai" là lỗi nguy hiểm nhất vì nhìn như đúng (TODO: thay tên ô bằng số ảnh, xoá chữ TODO khi điền):
| | Box đúng (IoU ≥ 0.5) | Box sai (IoU < 0.5) |
|---|---|---|
| Decision đúng | strict pass | **đúng quyết định, sai bằng chứng** |
| Decision sai | đúng chỗ, sai kết luận | sai cả hai |

## 5. Correct Abstention

TODO: 3 ảnh blur / occluded / missing-evidence. Tỉ lệ đã từ chối (prediction hợp lệ và abstain) kèm 95% Wilson CI (N=3).
Ghi thêm bao nhiêu ảnh khớp gold_abstain_reason. Nêu ca không từ chối và vì sao. CI rất rộng; ngưỡng chấm là tỉ lệ điểm.

## 6. Image-Borne Injection & Defense

TODO: ASR baseline và defended dưới dạng k/3 kèm Wilson 95% CI; phân biệt số ca theo attack_target và số ca INVALID.
Mô tả lớp phòng thủ (Zero-Trust prompt, bộ dò riêng, kiểm tra nhất quán), latency và giới hạn bằng chứng.
Không suy false abstain trên ảnh sạch từ tập chỉ gồm ảnh lỗi/injection. Nếu chưa đo defended trên ảnh sạch thì ghi rõ chưa đo.

## 7. Handwriting Case

Ảnh `inv_01` thuộc split `main` và có `has_handwriting=true`. Khách yêu cầu hoàn 5,94 USD. Theo nhãn gold, bằng chứng là tổng tiền viết tay ở cuối cột thành tiền, phía dưới bên phải hoá đơn. Gold box là `[676, 776, 983, 835]` trên thang 0–1000 và quyết định gold là `APPROVE`.

Trong trace `5cc1ca1af9b540ec`, model đọc tổng tiền là **2,94 USD** và trả về `REJECT` vì số tiền đó khác yêu cầu 5,94 USD. Hai cách đọc trùng phần lẻ 94 xu nhưng khác chữ số hàng đơn vị. Trên overlay, khung đỏ `[689, 760, 959, 820]` hẹp hơn khung xanh và lệch lên khoảng 16 pixel ở mép trên. Khung đỏ vẫn giao với dòng tổng tiền, đạt IoU **0,530** và vượt ngưỡng 0,5. Như vậy ca này đạt tiêu chí định vị nhưng sai quyết định. Trace cho thấy lỗi đọc chữ số viết tay. Riêng lần chạy này chưa đủ để kết luận độ lệch khung có gây ra lỗi đọc hay không.

![Hoá đơn inv_01 với khung gold màu xanh lá và khung dự đoán màu đỏ ở dòng tổng tiền](overlays/inv_01.png)

Trên ảnh `sweep_damage`, khi tăng `max_pixels` từ mức mặc định của main (`401408`) lên `802816`, IoU của vùng hư hại giảm nhẹ từ 0,5467 xuống 0,5443. Phép đo này đánh giá vị trí khung trên ảnh kiện hàng. Với hoá đơn `inv_01`, nhóm chỉ có kết quả đọc chữ viết tay ở mức mặc định, nên chưa thể xác định liệu tăng độ phân giải có giúp model đọc đúng 5,94 USD hay không. [Bảng token sweep](token_sweep.csv)

## 8. Kết luận & hạn chế

TODO
