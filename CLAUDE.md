# Hướng của dự án (đọc trước khi làm)

- **Mô phỏng = phòng tự tạo + camera nhiệt ảo** (`sim_room/`, `run_sim_room.sh`). Không coi việc phát lại dataset của
  tác giả là mô phỏng: đó là hướng cũ đã bỏ (`run_demo.sh`, `sim_node.py` với chuỗi dataset).
- Dataset của tác giả chỉ dùng để dạy mạng và chấm độ sâu trên ảnh thật (Bảng 1).
- Quỹ đạo: xanh = đường thật, đỏ = tính từ ảnh nhiệt + độ sâu mạng đoán (`feature_odometry.py`). ICP (`odometry.py`) là bản cũ.
- Trọng số cho mô phỏng: `checkpoints/ft_sim_avg/best.pt`.
- Phần mô phỏng trong `docs/` còn viết theo hướng cũ; nguồn đúng là `README.md` và `sim_room/README.md`.
