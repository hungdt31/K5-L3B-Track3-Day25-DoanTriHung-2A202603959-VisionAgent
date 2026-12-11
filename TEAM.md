# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** DoanTriHung-2A202603959 (Làm cá nhân)
- **Level/lớp:** K5-L3B
- **Link repo nhóm:** https://github.com/hungdt31/K5-L3B-Track3-Day25-DoanTriHung-2A202603959-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Đoàn Trí Hùng | 2A202603959 | Toàn bộ các vai trò (Infra & Sweep, Data & Probe, Core Pipeline, Stress Test & QA) | Chuẩn bị 13 ảnh BYOD + gán nhãn `gold.jsonl`, dựng endpoint Qwen3-VL-4B trên Colab T4, cài đặt `src/lab25/` & `converter.py`, chạy probe/sweep/main/stress/overlays và viết báo cáo `report.md` |

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

## DoanTriHung-2A202603959

- Vai trò: Toàn bộ 4 vai trò (Infra & Sweep Lead, Data & Probe Lead, Core Pipeline Lead, Stress Test & QA Lead — làm cá nhân)
- Phần đã làm (file / commit):
  - Chuẩn bị bộ 13 ảnh BYOD không PII trong `submission/images/`, chuẩn hoá EXIF bằng `src/prepare_images.py` và gán nhãn `submission/gold.jsonl`.
  - Dựng endpoint `Qwen/Qwen3-VL-4B-Instruct` trên Google Colab T4 + `ngrok` và xác minh `ping -> pong`.
  - Hoàn thiện toàn bộ code bài chính: `src/lab25/geometry.py`, `src/lab25/probe.py`, `src/lab25/sweep.py`, `src/lab25/pipeline.py`, `src/lab25/overlay.py`, `src/lab25/prompts.py`, và `submission/converter.py`.
  - Chạy trọn bộ pipeline thật trên endpoint Colab (`probe`, `sweep`, `main`, `stress`, `overlays`, `report`), xác minh chuỗi băm `submission/raw_traces.jsonl` (28 traces hợp lệ) và hoàn thiện `submission/report.md`.
- Điều đã hiểu được:
  - Vì sao phải đo quy ước toạ độ thực tế của VLM (`convention_probe.json`: `norm1000/xyxy`, `mean_iou = 0.754`) thay vì đoán, và tầm quan trọng của `converter.py` nhất quán.
  - Mối quan hệ giữa `max_pixels`, `visual_tokens` (bước lưới 32px), bộ nhớ GPU và IoU vùng nhỏ qua Token-Budget Sweep (sweet spot `100352`, đỉnh IoU `0.8628` tại `200704`).
  - Sự khác biệt giữa Decision Accuracy (`3/3`) và Strict Joint Pass (`2/3`): ca `pod_01` cho thấy model có thể ra quyết định đúng nhưng khoanh rộng theo khung biểu mẫu thay vì sát nét chữ ký (`IoU = 0.460`).
  - Vai trò của phòng thủ nhiều lớp (Zero-Trust prompt + bộ dò `detect_injection` + `enforce_consistency`) giúp chặn 3/3 ca injection và tự ép ca thiếu box (`abs_missing_damage`) về `ABSTAIN`, đồng thời nhận rõ hạn chế của cỡ mẫu nhỏ (`N = 3`, Wilson CI rất rộng) và lỗi suy diễn tổng khi bị che (`abs_occluded_invoice`).
- Khó khăn và cách xử lý:
  - Quản lý endpoint Colab T4/ngrok ổn định và chạy tuần tự để giữ nguyên vẹn hash chain `raw_traces.jsonl`.
  - Xử lý nhất quán các trường hợp edge-case trong `enforce_consistency` (model trả `REJECT` nhưng `bbox_2d=null`) và kiểm tra trực quan từng gold box trước khi chạy model để tránh sai lệch ground truth.
