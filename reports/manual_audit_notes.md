# Manual audit notes — Lab 20

Đọc tay trước khi viết detector. Dữ liệu là `calibration/retail_60_trajectories.jsonl`;
nhãn dưới đây là kết luận thủ công ban đầu dựa trên hội thoại, tool call và task.

| trajectory_id | task_id | nhãn thủ công | Trích dẫn/bằng chứng |
|---|---|---|---|
| `traj_005` | `retail_016` | Simulator-Drift | User yêu cầu dùng order `#W4296482` nhưng nội dung cũng nêu `#W2144641`; tool `get_order_details` trả `Error: order #W2144641 not found`. Task chỉ ghi order `#W4296482` trong `known_info.order_ids`. |
| `traj_008` | `retail_000` | Ambiguous-Instruction | User nói “I'm not sure, either one is fine.” Có hai Yoga Mat phù hợp; agent chọn `#W7254443`, trong khi các trajectory cùng task chọn `#W9778303`. Các lựa chọn tạo trạng thái DB cuối khác nhau; áp dụng task-level uncertainty rule khi audit tự động xác nhận replay. |
| `traj_009` | `retail_013` | Simulator-Drift | User dừng bằng “Actually, never mind. ###STOP###”; assistant cuối trước stop chỉ nói “Let me look into your request.”, không có closing marker. Không có write call nên strict state không khớp golden action. |
| `traj_000` | `retail_004` | Valid | Agent tóm tắt thay địa chỉ order `#W7331877`, hỏi xác nhận; user trả “Yes, please.”; write `modify_pending_order_address` dùng đúng địa chỉ được yêu cầu. |
| `traj_001` | `retail_017` | Valid | Order `#W8780785` được return đúng item Backpack; agent hỏi xác nhận trước write, user trả “Yes, please.”; refund dùng `gift_card_2112667` và tool trả kết quả thành công. |

Ghi chú: checker calibration là legacy v0.2.4; không dùng `raw_status` làm bằng chứng duy nhất. Với `traj_008`, nhãn Ambiguous-Instruction là quy tắc theo task, cần đối chiếu strict replay hashes của toàn bộ trajectory cùng task.

Sau khi chạy strict audit, `traj_009` được sửa từ nhận định sơ bộ Valid thành Simulator-Drift: quy tắc premature-stop áp dụng vì assistant chưa dùng closing marker trước `###STOP###`.
