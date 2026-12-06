"""Arena: cho hai agent đấu nhiều ván công bằng, ghi kết quả ra JSON (issue #8).

TẠI SAO CẦN ARENA?
    Muốn biết "MCTS có mạnh hơn Alpha-Beta không" thì phải cho hai bên đấu
    NHIỀU ván rồi đếm. Nhưng đấu nhiều ván mà không cẩn thận thì số liệu sai.
    Arena xử lý 4 vấn đề:

    Vấn đề                                   Arena làm gì
    ---------------------------------------  -----------------------------------
    1. Người đi trước có lợi                 ĐỔI MÀU: ván chẵn A cầm X,
       (Random vs Random: X thắng ~58,5%)    ván lẻ A cầm O
    2. Agent tất định (Minimax, Alpha-Beta)  KHAI CUỘC NGẪU NHIÊN THEO CẶP:
       gặp nhau thì mọi ván giống hệt nhau   ván 2i và 2i+1 cùng mở đầu bằng vài
                                             nước ngẫu nhiên, mỗi bên cầm X 1 lần
    3. Chạy lại phải ra đúng kết quả cũ      SEED: cùng seed -> cùng kết quả
    4. Agent viết sai có thể phá bàn cờ      Đưa agent BẢN SAO của bàn; nước sai
       hoặc đánh vào ô đã có quân            thì state.play() báo lỗi ngay

CÁC HÀM CHÍNH (đọc theo thứ tự từ trên xuống):
    play_timed      đánh 1 ván, có đo thời gian       ("trọng tài" cho 1 ván)
    play_game       như play_timed nhưng chỉ trả người thắng
    random_opening  sinh vài nước khai cuộc ngẫu nhiên
    _run_one        chạy ván thứ i của một trận (lo đổi màu, seed, khai cuộc)
    play_match      cả trận n ván -> dict tổng kết (+ lưu JSON nếu có `name`)
    save_json       ghi dict ra file JSON

VÍ DỤ DÙNG:
    from functools import partial
    from uctlab.agents.random_agent import RandomAgent
    from uctlab.arena import play_match
    from uctlab.games.mnk import MNKState

    TTT = partial(MNKState, 3, 3, 3)            # "hàm tạo bàn 3x3"
    r = play_match(TTT, RandomAgent, RandomAgent, 1000, seed=1, name="thu_arena")
    print(r["a_wins"], r["draws"], r["a_losses"], r["a_score"])
"""
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .games.base import ONGOING, DRAW   # ONGOING = -1 (chưa xong), DRAW = 0 (hoà)


# ------------------------------------------------------------------ đánh 1 ván
def play_timed(agent_x, agent_o, state):
    """Đánh tiếp ván `state` tới hết (sửa state tại chỗ).
    Trả về (người thắng: 1, 2 hoặc 0 nếu hoà; thời gian nghĩ của từng màu; số nước).

    Đây là "trọng tài" cho 1 ván: hỏi agent của người đến lượt, bấm giờ lúc
    nó nghĩ, rồi đi nước đó lên bàn thật. Lặp tới khi hết ván.
    """
    agents = {1: agent_x, 2: agent_o}   # 1 = X (đi trước), 2 = O
    agent_x.reset()                     # báo "ván mới": agent xoá thứ nó nhớ từ
    agent_o.reset()                     # ván trước (vd Alpha-Beta xoá bảng chuyển vị)
    spent = {1: 0.0, 2: 0.0}            # tổng số giây mỗi màu đã dùng để nghĩ
    n_moves = 0
    while state.result() == ONGOING:
        p = state.player                # ai đang đến lượt (1 hoặc 2)
        t0 = time.perf_counter()        # đồng hồ chính xác nhất của Python
        # Agent chỉ nhận BẢN SAO: nếu agent viết sai và lỡ play() lên bàn
        # nó nhận được thì chỉ hỏng bản sao, bàn thật vẫn nguyên.
        mv = agents[p].select_move(state.clone())
        spent[p] += time.perf_counter() - t0
        # Nước không hợp lệ (ô đã có quân, ngoài bàn...) -> play() báo ValueError
        # (cần issue #1). Lỗi lộ ra ngay thay vì một ván "kỳ lạ" lọt vào số liệu.
        state.play(mv)
        n_moves += 1
    return state.result(), spent, n_moves


def play_game(agent_x, agent_o, state):
    """Như play_timed nhưng chỉ trả người thắng (1, 2 hoặc 0 = hoà)."""
    return play_timed(agent_x, agent_o, state)[0]


# ------------------------------------------------------- khai cuộc ngẫu nhiên
def random_opening(make_game, plies, rng):
    """Dãy `plies` nước ngẫu nhiên đầu ván mà sau đó ván VẪN CHƯA kết thúc.

    make_game: hàm không tham số, trả về bàn cờ mới (vd partial(MNKState, 3, 3, 3))
    plies    : số nước ngẫu nhiên ("ply" = nửa lượt, tức 1 nước của 1 bên)
    rng      : bộ sinh số ngẫu nhiên RIÊNG của trận (random.Random(seed)),
               nên cùng seed thì cùng dãy khai cuộc.

    Nếu ván lỡ kết thúc ngay trong khai cuộc (hiếm, nhưng có thể trên bàn nhỏ)
    thì làm lại từ đầu: khai cuộc đã xong ván thì hai agent không còn gì để đấu.
    """
    while True:                         # thử tới khi được khai cuộc dùng được
        s = make_game()
        moves = []
        for _ in range(plies):
            mv = rng.choice(s.legal_moves())
            s.play(mv)
            moves.append(mv)
            if s.result() != ONGOING:   # ván đã xong giữa chừng -> bỏ, thử lại
                break
        if s.result() == ONGOING:
            return moves

# ---------------------------------------------------- mô tả agent cho JSON
def describe(make_agent):
    """Ghi lại agent nào đã đấu, để file JSON tự giải thích được.
    AgentSpec (uctlab/agents/spec.py) -> dict đủ tham số, vd
        {"kind": "mcts", "iterations": 2000, "c": 1.0}
    hàm thường -> tên hàm, vd "mcts_2000";  partial -> chuỗi repr."""
    if hasattr(make_agent, "to_dict"):
        return make_agent.to_dict()
    return getattr(make_agent, "__name__", repr(make_agent))

# --------------------------------------------------------- 1 ván trong trận
def _run_one(spec):
    """Chạy ván thứ i của trận.

    Nhận MỘT tham số `spec` (tuple gói mọi thứ cần cho ván i) để dùng được với
    ex.map(...) ở play_match. Phải là hàm cấp module (không lồng trong hàm
    khác) thì tiến trình con mới gọi được khi chạy song song.

    Kết quả ghi theo cả hai góc nhìn:
      - winner_color: MÀU nào thắng (1 = X, 2 = O, 0 = hoà) -> kiểm tra lợi thế đi trước
      - a_result    : A "win" / "draw" / "loss"              -> dùng cho thí nghiệm
    """
    make_game, make_a, make_b, i, seed, opening = spec
    # Mỗi ván, mỗi agent một seed khác nhau. Nếu ván nào cũng cùng seed thì
    # MCTS sẽ đánh y hệt nhau mọi ván. Nhân với hai số nguyên tố lớn khác nhau
    # (100003 và 100019) để seed của A và B không bao giờ trùng nhau.
    a = make_a(seed * 100_003 + i)
    b = make_b(seed * 100_019 + i)
    a_is_x = (i % 2 == 0)                       # ĐỔI MÀU: ván chẵn A cầm X, ván lẻ A cầm O
    x, o = (a, b) if a_is_x else (b, a)
    s = make_game()
    for mv in opening:                          # đi trước các nước khai cuộc (nếu có)
        s.play(mv)
    winner, spent, n_moves = play_timed(x, o, s)
    a_color = 1 if a_is_x else 2                # màu A đang cầm trong ván này
    if winner == DRAW:
        a_result = "draw"
    elif winner == a_color:
        a_result = "win"
    else:
        a_result = "loss"
    # int(...) vì nước đi/kết quả có thể là kiểu numpy, json.dumps không ghi được.
    return {"game": i, "a_is_x": a_is_x, "opening": [int(m) for m in opening],
            "winner_color": int(winner), "a_result": a_result, "length": n_moves,
            "time_a": spent[a_color], "time_b": spent[3 - a_color]}


# ---------------------------------------------------------------- cả trận
def play_match(make_game, make_a, make_b, n_games, seed=0, opening_plies=0,
               workers=1, name=None, out_dir="results"):
    """Đấu n_games ván giữa A và B, trả về dict tổng kết (xem docs/CONVENTIONS.md).

    make_game(): tạo thế cờ ban đầu.  make_a(seed), make_b(seed): tạo agent.
    Nên dùng AgentSpec cho make_a/make_b: JSON sẽ ghi lại đủ tham số agent.
    Ván 2i và 2i+1 dùng CÙNG khai cuộc, đổi màu cho nhau.
    workers > 1: chạy song song; khi đó 3 hàm make_* phải là hàm cấp module
    hoặc functools.partial (không dùng lambda).

    Tham số:
      n_games       số ván (nên là số chẵn để mỗi bên cầm X/O bằng nhau)
      seed          cùng seed -> cùng khai cuộc, cùng seed agent -> cùng kết quả
      opening_plies số nước khai cuộc ngẫu nhiên (0 = bắt đầu từ bàn trống)
      workers       số tiến trình chạy song song (1 = chạy tuần tự)
      name          nếu có: lưu kết quả ra <out_dir>/<name>.json
    """
    rng = random.Random(seed)       # bộ ngẫu nhiên riêng của trận, chỉ dùng cho khai cuộc
    specs = []                      # "đơn đặt hàng" cho từng ván
    opening = []
    for i in range(n_games):
        # Khai cuộc chỉ sinh mới ở ván CHẴN. Ván lẻ dùng lại biến `opening`
        # của ván chẵn ngay trước -> mỗi cặp (2i, 2i+1) có cùng khai cuộc.
        if i % 2 == 0 and opening_plies > 0:
            opening = random_opening(make_game, opening_plies, rng)
        specs.append((make_game, make_a, make_b, i, seed, opening))
    t0 = time.perf_counter()
    if workers > 1:
        # Chạy nhiều ván trên nhiều nhân CPU cùng lúc. Mỗi ván có seed riêng
        # (tính từ seed và i), nên song song hay tuần tự đều ra ĐÚNG MỘT kết quả.
        # ex.map giữ đúng thứ tự ván như trong specs.
        with ProcessPoolExecutor(max_workers=workers) as ex:
            games = list(ex.map(_run_one, specs))
    else:
        games = [_run_one(sp) for sp in specs]
    wins = sum(g["a_result"] == "win" for g in games)     # True cộng như 1
    draws = sum(g["a_result"] == "draw" for g in games)
    losses = n_games - wins - draws
    summary = {
        "name": name, "n_games": n_games, "seed": seed, "opening_plies": opening_plies,
        "agent_a": describe(make_a), "agent_b": describe(make_b),
        "a_wins": wins, "draws": draws, "a_losses": losses,
        # Điểm kiểu cờ vua: thắng 1, hoà 0.5, thua 0. 0.5 nghĩa là ngang nhau.
        "a_score": (wins + 0.5 * draws) / n_games,
        "x_wins": sum(g["winner_color"] == 1 for g in games),
        "o_wins": sum(g["winner_color"] == 2 for g in games),
        "wall_time": time.perf_counter() - t0,             # thời gian thực cả trận (giây)
        "games": games,                                    # chi tiết từng ván
    }
    if name:
        save_json(summary, Path(out_dir) / f"{name}.json")
    return summary


def save_json(obj, path):
    """Ghi `obj` ra file JSON, tự tạo thư mục nếu chưa có."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)   # tạo results/ nếu chưa có
    # ensure_ascii=False giữ tiếng Việt đọc được trong file (không thành ệ...)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
