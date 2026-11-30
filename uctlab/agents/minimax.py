"""Minimax và Alpha-Beta (issue #2, #3).

Ý TƯỞNG CHUNG
    Thử MỌI nước đi, rồi mọi nước đáp trả, ... tới hết ván (hoặc tới độ sâu
    `depth`), giả sử CẢ HAI BÊN đều chơi tốt nhất. Mỗi thế cờ có một "điểm":
      - Tầng MAX (lượt của mình - `me`)  : chọn nước cho điểm LỚN NHẤT
      - Tầng MIN (lượt của đối thủ)      : chọn nước cho điểm NHỎ NHẤT
    Mọi điểm đều tính theo góc nhìn của `me` (người đang hỏi nước đi ở gốc).

THANG ĐIỂM
    Ván kết thúc:  me thắng  -> +(WIN - ply)     ply = số nước tính từ gốc
                   me thua   -> -(WIN - ply)
                   hoà       ->  0
    Trừ `ply` để: thắng thì chọn đường thắng NHANH nhất, thua thì chọn đường
    thua CHẬM nhất (cho đối thủ nhiều cơ hội đi sai nhất).
    Cắt ở độ sâu `depth` khi ván chưa xong -> dùng state.evaluate() trong [-1, 1].
    Vì WIN = 1000 nên |điểm| > 1 nghĩa là "đã thấy thắng/thua chắc chắn";
    ví dụ value = 997 -> thắng sau 3 nước (1000 - 997).

HAI AGENT TRONG FILE NÀY
    MinimaxAgent    Minimax thuần: duyệt hết mọi nhánh. Dễ hiểu, chậm.
    AlphaBetaAgent  Cùng kết quả (cùng điểm) nhưng bỏ qua những nhánh chắc chắn
                    không được chọn, cộng thêm 2 cải tiến:
                      - Sắp xếp nước (move ordering): thử nước "có vẻ tốt" trước
                        -> cắt tỉa được sớm hơn, nhiều hơn.
                      - Bảng chuyển vị (transposition table, TT): nhớ điểm của
                        các thế cờ đã tính; cùng một thế cờ có thể tới bằng
                        nhiều thứ tự nước khác nhau -> không tính lại.

DÙNG VỚI ARENA / WEB
    from functools import partial
    AB = partial(AlphaBetaAgent, depth=None)        # Arena gọi AB(seed)
    play_match(TTT, AB, RandomAgent, 100, seed=1)
    Bàn lớn (9x9, 15x15) không duyệt hết được -> phải cho depth (vd depth=2).

QUY ƯỚC (docs/CONVENTIONS.md)
    - select_move không được để lại thay đổi trên `state`: mọi play() đều có
      undo() tương ứng, nên state sau khi tìm y hệt lúc trước.
    - reset() được Arena gọi đầu mỗi ván: Alpha-Beta xoá bảng chuyển vị.
    - self.info sau mỗi lượt: {"time", "nodes", "value", "depth", ...}
"""
import math
import time

from ..games.base import ONGOING, DRAW
from .base import Agent

WIN = 1000          # điểm thắng gốc; thắng ở ply p được WIN - p
INF = math.inf

# 3 loại giá trị lưu trong bảng chuyển vị (xem AlphaBetaAgent._store)
EXACT, LOWER, UPPER = 0, 1, 2


def terminal_score(winner, me, ply):
    """Điểm của một ván ĐÃ KẾT THÚC, theo góc nhìn `me`.
    winner: DRAW (0), 1 hoặc 2.   ply: đã đi bao nhiêu nước kể từ gốc."""
    if winner == DRAW:
        return 0
    return WIN - ply if winner == me else -(WIN - ply)


# =========================================================================
#                               MINIMAX THUẦN
# =========================================================================
class MinimaxAgent(Agent):
    """Minimax thuần (issue #2).

    seed : chỉ để Arena gọi được make_a(seed); Minimax là TẤT ĐỊNH (cùng thế cờ
           luôn ra cùng nước) nên không dùng tới. Arena tạo sự đa dạng bằng
           khai cuộc ngẫu nhiên theo cặp.
    depth: None = duyệt tới hết ván (chỉ khả thi với 3x3);
           số nguyên = chỉ nhìn trước `depth` nước, sau đó dùng state.evaluate().
    """

    def __init__(self, seed=None, *, depth=None):
        super().__init__()
        self.depth = depth
        self.name = f"Minimax(d={depth if depth is not None else 'full'})"
        self.nodes = 0          # số thế cờ đã thăm trong lượt tìm gần nhất

    # ---------------------------------------------------------------- gốc
    def select_move(self, state):
        t0 = time.perf_counter()
        self.nodes = 0
        me = state.player                       # gốc luôn là tầng MAX của `me`
        limit = INF if self.depth is None else self.depth

        best_move, best_value = None, -INF
        root_scores = []                        # điểm CHÍNH XÁC của từng nước ở gốc
        for mv in state.legal_moves():
            state.play(mv)
            value = self._minimax(state, limit - 1, 1, me)
            state.undo()                        # trả bàn về như cũ
            root_scores.append((mv, value))
            if value > best_value:              # dấu ">" : hoà điểm thì giữ nước đầu tiên
                best_move, best_value = mv, value

        self.info = {"time": time.perf_counter() - t0, "nodes": self.nodes,
                     "value": best_value, "depth": self.depth,
                     "root_scores": root_scores}
        return best_move

    # --------------------------------------------------------- đệ quy
    def _minimax(self, state, depth, ply, me):
        """Điểm của `state` theo góc nhìn `me`, nhìn trước tối đa `depth` nước.
        ply: số nước đã đi kể từ gốc (để thắng sớm được điểm cao hơn)."""
        self.nodes += 1

        # 1) Ván đã xong -> điểm thật.
        winner = state.result()
        if winner != ONGOING:
            return terminal_score(winner, me, ply)
        # 2) Hết độ sâu cho phép -> ước lượng bằng hàm lượng giá.
        if depth <= 0:
            return heuristic(state, me)

        # 3) Còn đi tiếp: thử mọi nước, lấy max (lượt me) hoặc min (lượt đối thủ).
        maximizing = (state.player == me)
        best = -INF if maximizing else INF
        for mv in state.legal_moves():
            state.play(mv)
            value = self._minimax(state, depth - 1, ply + 1, me)
            state.undo()
            best = max(best, value) if maximizing else min(best, value)
        return best


def heuristic(state, me):
    """Điểm ước lượng khi bị cắt độ sâu, theo góc nhìn `me`, trong [-1, 1].

    state.evaluate() trả điểm theo NGƯỜI ĐẾN LƯỢT, nên phải đổi dấu nếu người
    đến lượt không phải `me`. Nếu trò chơi chưa có evaluate() (hàm lượng giá
    của m,n,k là việc của TV3) thì coi như 0: Alpha-Beta khi đó vẫn thấy được
    các thế thắng/thua trong tầm `depth`, chỉ không phân biệt được thế "đẹp/xấu".
    """
    try:
        e = state.evaluate()
    except NotImplementedError:
        return 0.0
    return e if state.player == me else -e


# =========================================================================
#                                ALPHA-BETA
# =========================================================================
class AlphaBetaAgent(MinimaxAgent):
    """Minimax + cắt tỉa Alpha-Beta + sắp xếp nước + bảng chuyển vị (issue #3).

    Kết quả (điểm của thế cờ) LUÔN giống Minimax thuần; chỉ nhanh hơn.
    Nước được chọn có thể khác Minimax nếu có nhiều nước cùng điểm cao nhất
    (vì thứ tự thử nước khác nhau), nhưng chúng tốt ngang nhau.

    ALPHA, BETA LÀ GÌ?
      alpha = điểm mà MAX CHẮC CHẮN đạt được tới giờ (sàn của MAX)
      beta  = điểm mà MIN CHẮC CHẮN ép xuống được tới giờ (trần của MAX)
      Khi alpha >= beta: phía trên sẽ không bao giờ để ván đi vào nhánh này
      -> bỏ các nước còn lại (CẮT TỈA).

    ordering: True = sắp xếp nước trước khi thử (tắt để so sánh trong thí nghiệm)
    use_tt  : True = dùng bảng chuyển vị
    """

    def __init__(self, seed=None, *, depth=None, ordering=True, use_tt=True):
        super().__init__(seed, depth=depth)
        self.ordering = ordering
        self.use_tt = use_tt
        self.name = f"AlphaBeta(d={depth if depth is not None else 'full'})"
        self.tt = {}            # bảng chuyển vị: khoá thế cờ -> (depth, value, flag, best_move)
        self.tt_hits = 0        # số lần tra bảng mà dùng được ngay (thống kê)

    def reset(self):
        """Đầu mỗi ván: xoá bảng chuyển vị (Arena gọi)."""
        self.tt.clear()

    # ---------------------------------------------------------------- gốc
    def select_move(self, state):
        t0 = time.perf_counter()
        self.nodes = 0
        self.tt_hits = 0
        me = state.player
        limit = INF if self.depth is None else self.depth

        best_move, best_value = None, -INF
        alpha, beta = -INF, INF
        for mv in self._ordered_moves(state, me):
            state.play(mv)
            value = self._alphabeta(state, limit - 1, 1, me, alpha, beta)
            state.undo()
            if value > best_value:
                best_move, best_value = mv, value
            alpha = max(alpha, best_value)      # gốc là tầng MAX: nâng sàn
            # (ở gốc beta = +vô cực nên không bao giờ cắt; vẫn phải thử hết nước)

        self.info = {"time": time.perf_counter() - t0, "nodes": self.nodes,
                     "value": best_value, "depth": self.depth,
                     "tt_hits": self.tt_hits, "tt_size": len(self.tt)}
        return best_move

    # --------------------------------------------------------- đệ quy
    def _alphabeta(self, state, depth, ply, me, alpha, beta):
        """Như _minimax nhưng có cửa sổ (alpha, beta).

        Hợp đồng "fail-soft": nếu điểm thật v nằm trong (alpha, beta) thì trả
        đúng v; nếu v <= alpha thì trả một số <= alpha; nếu v >= beta thì trả
        một số >= beta. Phía trên chỉ cần biết vậy là đủ để ra quyết định.
        """
        self.nodes += 1

        winner = state.result()
        if winner != ONGOING:
            return terminal_score(winner, me, ply)
        if depth <= 0:
            return heuristic(state, me)

        # ---- (a) Tra bảng chuyển vị ------------------------------------
        alpha0, beta0 = alpha, beta             # nhớ cửa sổ ban đầu để biết lưu loại gì
        key = tt_move = None
        if self.use_tt:
            key = (me, state_key(state))
            entry = self.tt.get(key)
            if entry is not None:
                e_depth, e_value, e_flag, tt_move = entry
                if e_depth >= depth:            # đã từng tính SÂU ít nhất bằng bây giờ
                    v = from_tt(e_value, ply)
                    if e_flag == EXACT:
                        self.tt_hits += 1
                        return v
                    if e_flag == LOWER:         # điểm thật >= v
                        alpha = max(alpha, v)
                    else:                       # UPPER: điểm thật <= v
                        beta = min(beta, v)
                    if alpha >= beta:
                        self.tt_hits += 1
                        return v

        # ---- (b) Duyệt các nước, có cắt tỉa -----------------------------
        maximizing = (state.player == me)
        best = -INF if maximizing else INF
        best_mv = None
        for mv in self._ordered_moves(state, me, tt_move):
            state.play(mv)
            value = self._alphabeta(state, depth - 1, ply + 1, me, alpha, beta)
            state.undo()
            if maximizing:
                if value > best:
                    best, best_mv = value, mv
                alpha = max(alpha, best)        # MAX nâng sàn
            else:
                if value < best:
                    best, best_mv = value, mv
                beta = min(beta, best)          # MIN hạ trần
            if alpha >= beta:
                # MAX: đã có nước >= beta, nhưng MIN ở tầng trên có lựa chọn
                #      khác chỉ cho tối đa beta -> MIN sẽ không đi vào đây.
                # MIN: đã có nước <= alpha, nhưng MAX ở tầng trên đã có lựa
                #      chọn đạt alpha -> MAX sẽ không đi vào đây.
                break                           # CẮT TỈA: bỏ các nước còn lại

        # ---- (c) Lưu vào bảng chuyển vị ---------------------------------
        if self.use_tt:
            self._store(key, depth, best, alpha0, beta0, best_mv, ply)
        return best

    # ------------------------------------------------- bảng chuyển vị
    def _store(self, key, depth, value, alpha0, beta0, best_mv, ply):
        """Lưu kết quả vừa tính. Vì có cắt tỉa nên `value` chưa chắc là điểm
        thật; dựa vào cửa sổ ban đầu (alpha0, beta0) để biết nó là gì:
          value <= alpha0  -> UPPER: điểm thật <= value (mọi nước đều tệ)
          value >= beta0   -> LOWER: điểm thật >= value (bị cắt sớm)
          còn lại          -> EXACT: đúng là điểm thật
        """
        if value <= alpha0:
            flag = UPPER
        elif value >= beta0:
            flag = LOWER
        else:
            flag = EXACT
        self.tt[key] = (depth, to_tt(value, ply), flag, best_mv)

    # ------------------------------------------------- sắp xếp nước
    def _ordered_moves(self, state, me, tt_move=None):
        """Trả danh sách nước, nước "có vẻ tốt" lên trước. Thứ tự ưu tiên:
          1. Nước tốt nhất lần trước (lấy từ bảng chuyển vị)
          2. Nước THẮNG NGAY
          3. Nước gần tâm bàn hơn (với bàn m x n: ô giữa nằm trên nhiều đường)
        Alpha-Beta cắt được nhiều nhất khi nước tốt nhất được thử ĐẦU TIÊN.
        """
        moves = state.legal_moves()
        if not self.ordering:
            return moves
        mover = state.player
        m, n = getattr(state, "m", None), getattr(state, "n", None)

        def priority(mv):                       # tuple nhỏ hơn = thử trước
            state.play(mv)
            wins_now = (state.result() == mover)
            state.undo()
            if m is not None and n is not None:
                r, c = divmod(mv, n)
                dist = abs(r - (m - 1) / 2) + abs(c - (n - 1) / 2)
            else:
                dist = 0
            return (mv != tt_move, not wins_now, dist)

        return sorted(moves, key=priority)


# ------------------------------------------------------------- tiện ích TT
def state_key(state):
    """Khoá nhận diện một thế cờ cho bảng chuyển vị.
    Bàn m,n,k: (người đến lượt, nội dung bàn) -> hai thứ tự nước khác nhau mà
    ra cùng bàn thì cùng khoá. Trò chơi khác (chưa có `board`): dùng lịch sử
    nước đi (đúng nhưng không gộp được các thứ tự khác nhau)."""
    board = getattr(state, "board", None)
    if board is not None:
        return (state.player, board.tobytes())
    return tuple(state.history)


def to_tt(value, ply):
    """Điểm thắng/thua phụ thuộc `ply` (khoảng cách tới GỐC), nhưng một thế cờ
    trong bảng có thể được gặp lại ở ply khác. Nên trước khi lưu, đổi sang
    khoảng cách tính từ CHÍNH thế cờ đó (cộng lại ply); khi đọc thì trừ ra."""
    if value > WIN // 2:
        return value + ply
    if value < -WIN // 2:
        return value - ply
    return value


def from_tt(value, ply):
    """Ngược lại của to_tt."""
    if value > WIN // 2:
        return value - ply
    if value < -WIN // 2:
        return value + ply
    return value
