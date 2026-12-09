# UCT Lab — MCTS-UCT cho Tic-Tac-Toe, 5 quân và cờ tướng

Bài tập lớn giữa kỳ môn Trí tuệ nhân tạo (UET-VNU, 2026–2027).
Nhóm: Hoàng Gia (MCTS), Lê Tiến Thành (Minimax/Alpha-Beta, cờ tướng, web),
Thảo Hương (luật m,n,k, rollout, Bài 2, report). Phân công chi tiết: `docs/TEAM.md`.

- **Bài 1:** Minimax, Alpha-Beta (sắp xếp nước, bảng chuyển vị, quiescence),
  MCTS-UCT (Python và Numba) trên 3×3 và 9×9 (5 quân); bonus: 5 biến thể UCT,
  hàm giá trị thay rollout, cờ tướng.
- **Bài 2:** xếp lịch nồi lẩu trong bếp (ghép đơn cùng loại nước) bằng A*.
- **Report:** `report/main.pdf` (IEEE, LaTeX; CI tự biên dịch).

## Cài đặt (Windows)
1. Cài uv (một lần): `winget install --id=astral-sh.uv -e`
2. `git clone https://github.com/RoyalRuby2007/Tic-Tac-Toe.git`
3. Mở thư mục bằng VS Code -> bấm Allow khi được hỏi chạy task. Xong.
   (Hoặc tự chạy: `uv sync`, rồi `uv run pytest -q tests`)

## Demo web
```powershell
uv run python web/server.py          # cờ caro 3x3 / 9x9 và cờ tướng: http://localhost:8000
uv run python web/hotpot_server.py   # Bài 2, bếp lẩu: http://localhost:8001
```
Ở trang cờ có thể chọn agent cho từng bên (MCTS: số vòng, c, rollout,
cách chọn nước cuối; Alpha-Beta: độ sâu, quiescence).

## Chạy lại thí nghiệm
Mỗi script ghi số liệu thô vào `results/*.json` và bảng vào `report/tables/`.
Thêm `--workers 4` để chạy song song (kết quả không đổi).

| Thí nghiệm | Lệnh | Kết quả |
|---|---|---|
| E1 số nút | `uv run python -m experiments.e1_nodes` | `e1_nodes.json` |
| E2 MCTS không thua 3×3 | `uv run python -m experiments.e2_never_lose` | `e2_never_lose.json` |
| E3 hằng số c × số vòng | `uv run python -m experiments.e3_c_sweep` | `e3_c*_it*.json`, `figures/e3` |
| E3 tự đấu seed 1–4 | `uv run python -m experiments.e3_selfplay` | `e3_selfplay.json` |
| E4, E5 thống kê gốc, max N / max W/N | `uv run python -m experiments.e4_e5` | `e4_e5.json` |
| Chất lượng rollout | `uv run python -m experiments.rollout_quality` | `rollouts.json` |
| E6 rollout và hàm giá trị | `uv run python -m experiments.e6_value` | `e6_value.json` |
| E7 bảng W/D/L 9×9 | `uv run python -m experiments.e7_gomoku_wdl` | `e7_gomoku_wdl.json` |
| B1 bandit | `uv run python -m experiments.b1_bandit` | `b1_bandit.json`, `figures/b1_bandit` |
| B2 biến thể UCT | `uv run python -m experiments.b2_uct_variants` | `b2_uct_variants.json` |
| Cờ tướng | `uv run python -m experiments.xiangqi_match` | `xq_*.json` |
| Bài 2 bếp lẩu | `uv run python -m experiments.bai2_hotpot` | `bai2_hotpot.json` |

Sau khi sửa số liệu, kiểm tra số trong report khớp JSON:
```powershell
uv run python scripts/check_numbers.py
uv run python scripts/machine_info.py   # ghi cấu hình máy đo vào report/tables/machine.tex
```

## Cấu trúc
```
uctlab/games/       luật m,n,k (Python + kernel Numba), cờ tướng
uctlab/agents/      Random, Minimax/Alpha-Beta, MCTS, FastMCTS (Numba)
uctlab/value_fn.py  hàm giá trị thay rollout
uctlab/scheduling/  Bài 2: mô hình, chính sách FIFO/SPT, A*, mô phỏng bếp
uctlab/arena.py     đấu nhiều ván, đổi màu, seed cố định
experiments/        một script cho mỗi bảng/hình của report
results/            số liệu thô (JSON)
report/             LaTeX (IEEEtran)
web/                demo trên trình duyệt
tests/              pytest
```
