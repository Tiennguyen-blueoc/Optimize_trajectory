# SO-101 Imitation Learning Trajectory Optimization & State Logging (`Robot_OpTr`)

Quy trình tối ưu quỹ đạo thời gian thực khi chạy inference mô hình Imitation Learning **ACT** (`https://huggingface.co/spectrecipher/so101-act-demo-20k`) cho robot **SO-101**, đồng thời ghi log đầy đủ quỹ đạo trạng thái (`obs_q`, `obs_dq`, `obs_ddq`, `obs_jerk`) và action (`raw_action` vs `opt_action`) trong suốt quá trình chạy.

## Kiến trúc quy trình

```
SO-101 Observation (obs_q + cameras)
        │
        ▼
ACT Policy (spectrecipher/so101-act-demo-20k) ──► Action Chunk (H x 6)
        │
        ▼
[Stage 1] Temporal Ensembling (trộn chồng lấp các action chunk theo trọng số mũ)
        │
        ▼
[Stage 2] Minimum-Jerk QP Optimizer (Cholesky-cached, neo mượt C0/C1 vào trạng thái hiện tại, tối ưu mượt mà + giữ gripper nhạy)
        │
        ▼
[Stage 3] Online Kinematic Safety Filter (giới hạn vị trí, vận tốc, gia tốc, chống nhảy đột ngột so với obs_q)
        │
        ├──► Gửi lệnh tới SO-101 Follower
        └──► StateTrajectoryLogger (streaming CSV + JSONL + NPZ + Summary JSON + Matplotlib Plots)
```

## Cấu trúc thư mục

- `configs/so101_act_optr.yaml`: Cấu hình model HuggingFace, cổng serial/camera SO-101, trọng số tối ưu quỹ đạo, giới hạn động học và thiết lập logging.
- `src/trajectory_optimizer.py`: `TemporalEnsembler`, `MinimumJerkQPOptimizer`, `KinematicSafetyFilter`, `TrajectoryOptimizerPipeline`.
- `src/state_logger.py`: `StateTrajectoryLogger` ghi log thời gian thực (có flush định kỳ chống mất dữ liệu khi nhấn `Ctrl+C`) và tính chỉ số chất lượng quỹ đạo.
- `src/policy_adapter.py`: `LeRobotACTPolicyAdapter` (tải trực tiếp `spectrecipher/so101-act-demo-20k` từ HuggingFace) và `MockACTPolicyAdapter` (mô phỏng offline).
- `src/robot_adapter.py`: `LeRobotSO101Adapter` (kết nối phần cứng SO-101 qua LeRobot) và `SimulatedSO101Adapter` (mô phỏng động lực học servo bậc 2).
- `src/run_inference.py`: Script chính chạy inference + tối ưu quỹ đạo + ghi log.
- `src/analyze_log.py`: Phân tích log sau khi chạy và vẽ biểu đồ so sánh `Raw ACT` vs `Optimized` vs `Measured State`.
- `tests/test_pipeline.py`: Bộ unit & integration tests.

## Hướng dẫn chạy

### 1. Chạy thử nghiệm mô phỏng (Dry-run) để kiểm tra tối ưu quỹ đạo & log
```powershell
python -m src.run_inference --mode sim --max-steps 240
```

So sánh A/B khi tắt tối ưu quỹ đạo (baseline raw ACT):
```powershell
python -m src.run_inference --mode sim --max-steps 240 --no-optimize
```

### 2. Chạy trên robot SO-101 thật với model `spectrecipher/so101-act-demo-20k`
Đảm bảo đã cài `lerobot` hỗ trợ Feetech trong môi trường Python của bạn:
```powershell
pip install "lerobot[feetech]" huggingface_hub
```
Cập nhật cổng COM (`port`) và camera (`index_or_path`, `width`, `height`) trong `configs/so101_act_optr.yaml`, sau đó chạy:
```powershell
python -m src.run_inference --mode real --port COM3 --model-repo spectrecipher/so101-act-demo-20k --max-steps 0
```
Nhấn `Ctrl+C` bất cứ lúc nào để dừng an toàn — hệ thống tự động ngắt kết nối robot, lưu toàn bộ file log trạng thái và xuất biểu đồ vào `logs/<run_id>/`.

### 3. Phân tích lại một phiên chạy đã lưu
```powershell
python -m src.analyze_log logs/<ten_thu_muc_run>
```

### 4. Chạy bộ kiểm thử
```powershell
python -m unittest discover -s tests -v
```
