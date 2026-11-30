## Quy ước
- Bàn m×n lưu thành mảng 1 chiều np.int8; ô (r, c) ở chỉ số r*n + c;
  0 = trống, 1 = X, 2 = O
- Nước đi của trò chơi m,n,k là chỉ số ô (int); của cờ tướng là from*90 + to
- Tên nhánh: feat/<việc>, fix/<lỗi>; commit viết tiếng Việt hoặc tiếng Anh
  đều được, nhưng rõ nghĩa

## Agent
- Mọi agent kế thừa `uctlab.agents.base.Agent`, có `select_move(state)` và `reset()`
- `select_move` không được sửa `state` (Arena luôn đưa bản sao)
- `state.evaluate()`: điểm theo người đến lượt, trong [-1, 1]; ±1 = thắng/thua

## Arena (`uctlab.arena.play_match`)
- `make_game()` tạo bàn; `make_a(seed)`, `make_b(seed)` tạo agent
- Chạy song song (`workers > 1`): ba hàm trên phải là hàm cấp module hoặc
  `functools.partial`, không dùng `lambda`; script phải có `if __name__ == "__main__":`
- Ván chẵn A cầm X, ván lẻ A cầm O; ván 2i và 2i+1 cùng khai cuộc ngẫu nhiên
- Kết quả lưu ở `results/<name>.json`:

```
{"name", "n_games", "seed", "opening_plies",
 "a_wins", "draws", "a_losses", "a_score",      # a_score = (thắng + 0.5 hoà) / số ván
 "x_wins", "o_wins", "wall_time",
 "games": [{"game", "a_is_x", "opening", "winner_color", "a_result",
            "length", "time_a", "time_b"}, ...]}
```
