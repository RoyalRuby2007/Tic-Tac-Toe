"""Cờ tướng (Xiangqi), luật đầy đủ, theo giao diện GameState (bonus B4).

BÀN CỜ
    10 hàng x 9 cột = 90 giao điểm, lưu mảng 1 chiều; ô (r, c) ở chỉ số r*9 + c.
    Hàng 0 ở TRÊN (phía Đen), hàng 9 ở DƯỚI (phía Đỏ). Sông nằm giữa hàng 4 và 5.
    Người chơi 1 = ĐỎ (đi trước), 2 = ĐEN.

MÃ QUÂN (1 byte mỗi ô)
    0 = trống.  Đỏ: 1..7.  Đen: 9..15 (= quân Đỏ + 8).
    Loại quân = mã & 7:  1 Tướng  2 Sĩ  3 Tượng  4 Mã  5 Xe  6 Pháo  7 Tốt
    Màu = 1 nếu mã < 8, ngược lại 2.

NƯỚC ĐI (docs/CONVENTIONS.md)
    move = from * 90 + to (int).  move_str(): ký hiệu ICCS, vd "h2e2"
    (cột a..i từ trái sang phải phía Đỏ, hàng 0..9 tính từ hàng cuối của Đỏ).

LUẬT ĐÃ CÀI
    - Tướng, Sĩ chỉ đi trong cung; Tượng không qua sông, bị "chặn mắt tượng".
    - Mã bị "cản chân"; Pháo ăn phải có đúng 1 ngòi; Tốt qua sông mới đi ngang.
    - Không được "lộ mặt tướng" (hai tướng cùng cột, giữa không có quân nào).
    - Không được đi nước để tướng mình bị chiếu.
    - Hết nước đi (bị chiếu bí HOẶC bị vây không còn nước) -> THUA.
    - Hoà (để ván luôn kết thúc, cần cho rollout của MCTS):
        * đã đi `max_plies` nước (mặc định 200);
        * `max_no_capture` nước liên tiếp không ăn quân (mặc định 120);
        * cả hai bên không còn quân tấn công được (Xe, Mã, Pháo, Tốt).
    - CHƯA cài luật cấm "chiếu mãi / đuổi mãi" (rất phức tạp); thay bằng các
      giới hạn hoà ở trên.

KIỂM TRA BẰNG PERFT (số thế cờ lá ở độ sâu d từ thế ban đầu):
    d = 1..4 -> 44; 1 920; 79 666; 3 290 240    (XiangqiState().perft(d))

TƯƠNG THÍCH VỚI CÁC AGENT CÓ SẴN
    - `board` có .tobytes() -> bảng chuyển vị của Alpha-Beta gộp được các thứ
      tự nước khác nhau ra cùng một thế cờ (xem minimax.state_key).
    - Cố ý KHÔNG có thuộc tính `m`, `n` (Alpha-Beta dùng chúng để sắp nước
      theo "gần tâm" của bàn m,n,k, không đúng với cờ tướng).
    - evaluate(): điểm vật chất theo người đến lượt, trong (-1, 1).
    - captures(), in_check(), is_capture(): dùng cho quiescence search.

=============================================================================
 HƯỚNG DẪN ĐỌC FILE (ghi chú chi tiết)
=============================================================================
SƠ ĐỒ CHỈ SỐ Ô (r*9 + c) VÀ THẾ CỜ BAN ĐẦU
          cột c:  0   1   2   3   4   5   6   7   8      tên ICCS
    hàng r=0     0   1   2   3   4   5   6   7   8       <- hàng "9"  (Đen)
          1      9  10  11  12  13  14  15  16  17       <- hàng "8"
          2     18  19  20  21  22  23  24  25  26       ...
          3     27  ..                          35
          4     36  ..                          44       <- hàng "5"
                ~~~~~~~~~~~~~~ SÔNG ~~~~~~~~~~~~~~~~
          5     45  ..                          53       <- hàng "4"
          6     54  ..                          62
          7     63  ..                          71
          8     72  ..                          80
          9     81  82  83  84  85  86  87  88  89       <- hàng "0"  (Đỏ)
                 a   b   c   d   e   f   g   h   i       <- tên cột ICCS
    CUNG (cung tướng): cột 3..5, hàng 0..2 (Đen) và hàng 7..9 (Đỏ).
    Thế ban đầu (print(XiangqiState())):
        9 r n b a k a b n r          r Xe  n Mã  b Tượng  a Sĩ  k Tướng
        8 . . . . . . . . .          c Pháo  p Tốt
        7 . c . . . . . c .          chữ thường = Đen, chữ HOA = Đỏ
        6 p . p . p . p . p
        5 . . . . . . . . .
          ~~~~~~~~~~~~~~~~~
        4 . . . . . . . . .
        3 P . P . P . P . P
        2 . C . . . . . C .
        1 . . . . . . . . .
        0 R N B A K A B N R
          a b c d e f g h i

VÍ DỤ MÃ HOÁ
    Mã quân: Xe Đỏ = 5 (0b0101), Xe Đen = 5 | 8 = 13 (0b1101).
             13 & 7 = 5 -> loại Xe;  13 >= 8 -> Đen.   Bit 8 chính là "bit màu".
    Nước đi: Pháo Đỏ h2 (ô 70) sang e2 (ô 67) -> move = 70*90 + 67 = 6367.
             divmod(6367, 90) = (70, 67) -> lấy lại được (từ, tới).

LUỒNG CHÍNH (từ trên xuống dưới trong file)
    1. Bảng tính sẵn: với MỖI ô, tính trước các ô mà từng loại quân có thể
       nhảy tới (không phụ thuộc thế cờ). Lúc chơi chỉ việc tra bảng -> nhanh.
    2. XiangqiState lưu thế cờ: board (90 byte), player, history...
    3. Sinh nước 2 bước:
         _pseudo_moves(): nước ĐÚNG CÁCH ĐI của từng quân (Mã cản chân, Pháo
                          cần ngòi...) nhưng CHƯA xét tướng mình có bị chiếu.
         _is_legal(mv)  : đi thử, kiểm tra tướng mình có bị tấn công không
                          (_attacked), rồi trả bàn lại.
       legal_moves() = các nước qua được cả 2 bước.
    4. result(): hết nước -> thua; quá giới hạn -> hoà; còn lại -> ONGOING.
    5. play()/undo(): đi và hoàn tác TẠI CHỖ (nhanh hơn clone mỗi nước), dùng
       ngăn xếp _stack để nhớ quân bị ăn.
    6. evaluate(): chấm điểm thế cờ cho Alpha-Beta khi cắt độ sâu.
    7. perft(): đếm số thế cờ để KIỂM TRA luật sinh nước có đúng không.
"""
import math
import random

from .base import GameState, ONGOING, DRAW

ROWS, COLS, SIZE = 10, 9, 90
EMPTY = 0
KING, ADVISOR, ELEPHANT, HORSE, ROOK, CANNON, PAWN = 1, 2, 3, 4, 5, 6, 7
BLACK_BIT = 8

START_FEN = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w"

# Ký tự FEN -> loại quân (chấp nhận cả biến thể e/h của tượng/mã)
FEN_PIECES = {"k": KING, "a": ADVISOR, "b": ELEPHANT, "e": ELEPHANT,
              "n": HORSE, "h": HORSE, "r": ROOK, "c": CANNON, "p": PAWN}
PIECE_CHARS = {KING: "k", ADVISOR: "a", ELEPHANT: "b", HORSE: "n",
               ROOK: "r", CANNON: "c", PAWN: "p"}

# START_FEN: thế cờ ban đầu dạng FEN. Mỗi hàng ngăn bằng "/", từ hàng 0 (Đen,
# trên) tới hàng 9 (Đỏ, dưới); chữ = quân, số = số ô trống liên tiếp;
# "w" cuối = Đỏ đi trước. Vd "1c5c1" = 1 trống, pháo, 5 trống, pháo, 1 trống.
#
# Giá trị vật chất cho evaluate() (đơn vị ~ 1 tốt chưa qua sông = 100)
# Tướng = 0 vì mất tướng là thua, không cần cộng điểm. Xe mạnh nhất (900).
# Pháo (450) nhỉnh hơn Mã (400) vì đầu ván bàn đông quân, pháo dễ có ngòi.
VALUES = {KING: 0, ADVISOR: 200, ELEPHANT: 200, HORSE: 400,
          ROOK: 900, CANNON: 450, PAWN: 100}
PAWN_CROSSED = 200          # tốt đã qua sông
PROXIMITY = 4               # điểm cho mỗi ô quân tấn công tiến gần tướng địch
EVAL_SCALE = 1500.0         # evaluate = tanh(chênh lệch / EVAL_SCALE)
ATTACKING = (HORSE, ROOK, CANNON, PAWN)   # quân qua sông chiếu tướng được


def color_of(piece):
    """Màu của một quân (khác 0): 1 = Đỏ (mã 1..7), 2 = Đen (mã 9..15)."""
    return 1 if piece < BLACK_BIT else 2


def make_piece(kind, color):
    """Ghép loại quân + màu thành mã quân. Vd make_piece(ROOK, 2) = 5 | 8 = 13.
    Phép | 8 bật "bit màu"; ngược lại `mã & 7` tắt nó đi để lấy loại quân."""
    return kind if color == 1 else kind | BLACK_BIT


# =========================================================================
#                 BẢNG TÍNH SẴN (chỉ chạy 1 lần khi import)
# =========================================================================
# Ý tưởng: "Mã ở ô 70 nhảy được tới đâu?" không phụ thuộc thế cờ (chỉ phụ
# thuộc vị trí). Nên tính trước cho cả 90 ô, lưu vào list. Lúc sinh nước chỉ
# cần tra bảng rồi kiểm tra ô đích/ô cản có quân không -> nhanh hơn nhiều so
# với tính lại toạ độ mỗi lần. Các biến bắt đầu bằng "_" chỉ là biến tạm của
# vòng lặp lúc import, không dùng ở chỗ khác.
def _on_board(r, c):
    """(r, c) có nằm trong bàn 10 x 9 không."""
    return 0 <= r < ROWS and 0 <= c < COLS


def _in_palace(color, r, c):
    """(r, c) có nằm trong CUNG của bên `color` không (ô 3x3: cột 3..5;
    Đỏ hàng 7..9, Đen hàng 0..2). Tướng và Sĩ chỉ được đứng trong cung."""
    return 3 <= c <= 5 and ((7 <= r <= 9) if color == 1 else (0 <= r <= 2))


def _own_side(color, r):
    """Hàng r có thuộc nửa sân CỦA MÌNH không (chưa qua sông).
    Đỏ: hàng 5..9; Đen: hàng 0..4. Dùng cho Tượng (không được qua sông)
    và Tốt (qua sông rồi mới được đi ngang)."""
    return r >= 5 if color == 1 else r <= 4


ORTHO = ((-1, 0), (1, 0), (0, -1), (0, 1))
DIAG = ((-1, -1), (-1, 1), (1, -1), (1, 1))

# RAYS[sq] = 4 danh sách ô theo 4 hướng (lên, xuống, trái, phải), gần -> xa
# Dùng cho quân đi THẲNG nhiều ô: Xe, Pháo (và kiểm tra "lộ mặt tướng").
# Ví dụ ô 40 (r=4, c=4):
#   RAYS[40][0] (lên)   = [31, 22, 13, 4]
#   RAYS[40][1] (xuống) = [49, 58, 67, 76, 85]
#   RAYS[40][2] (trái)  = [39, 38, 37, 36]
#   RAYS[40][3] (phải)  = [41, 42, 43, 44]
# Đi dọc một tia từ gần ra xa, gặp quân đầu tiên thì dừng (Xe) hoặc coi là
# "ngòi" rồi đi tiếp tìm quân thứ hai (Pháo).
RAYS = []
for _sq in range(SIZE):
    _r, _c = divmod(_sq, COLS)
    _dirs = []
    for _dr, _dc in ORTHO:
        _ray, _rr, _cc = [], _r + _dr, _c + _dc
        while _on_board(_rr, _cc):
            _ray.append(_rr * COLS + _cc)
            _rr += _dr; _cc += _dc
        _dirs.append(_ray)
    RAYS.append(_dirs)
VERTICAL = (0, 1)           # chỉ số hướng lên/xuống trong RAYS[sq]

# Các bảng dưới tách theo MÀU vì luật khác nhau giữa Đỏ và Đen:
#   Tướng, Sĩ: mỗi bên một cung riêng.   Tượng: mỗi bên một nửa sân.
#   Tốt: Đỏ tiến lên (r giảm), Đen tiến xuống (r tăng).
# Riêng Mã giống nhau cho cả hai màu nên chỉ cần một bảng.
#
#   Tượng (đi chéo 2 ô):            Mã (chữ L):
#       T . .                           . M .        M đi tới X phải qua ô
#       . e .   e = "mắt tượng"         . l .        l (chân mã). Có quân ở
#       . . X   có quân ở e -> chặn     . . X        l -> bị "cản chân".
KING_MOVES = {1: [], 2: []}       # [color][sq] -> các ô đích
ADVISOR_MOVES = {1: [], 2: []}
ELEPHANT_MOVES = {1: [], 2: []}   # [color][sq] -> [(đích, mắt tượng)]
PAWN_MOVES = {1: [], 2: []}
HORSE_MOVES = []                  # [sq] -> [(đích, chân mã)]
for _color in (1, 2):
    for _sq in range(SIZE):
        _r, _c = divmod(_sq, COLS)
        KING_MOVES[_color].append([(_r + dr) * COLS + _c + dc for dr, dc in ORTHO
                                   if _in_palace(_color, _r + dr, _c + dc)])
        ADVISOR_MOVES[_color].append([(_r + dr) * COLS + _c + dc for dr, dc in DIAG
                                      if _in_palace(_color, _r + dr, _c + dc)])
        ELEPHANT_MOVES[_color].append(
            [((_r + 2 * dr) * COLS + _c + 2 * dc, (_r + dr) * COLS + _c + dc)
             for dr, dc in DIAG
             if _on_board(_r + 2 * dr, _c + 2 * dc) and _own_side(_color, _r + 2 * dr)])
        _fwd = -1 if _color == 1 else 1           # Đỏ tiến lên (hàng giảm)
        _steps = [(_fwd, 0)]
        if not _own_side(_color, _r):              # đã qua sông -> được đi ngang
            _steps += [(0, -1), (0, 1)]
        PAWN_MOVES[_color].append([(_r + dr) * COLS + _c + dc for dr, dc in _steps
                                   if _on_board(_r + dr, _c + dc)])
for _sq in range(SIZE):
    _r, _c = divmod(_sq, COLS)
    _lst = []
    for _dr, _dc in ((-2, -1), (-2, 1), (2, -1), (2, 1), (-1, -2), (1, -2), (-1, 2), (1, 2)):
        if _on_board(_r + _dr, _c + _dc):
            # chân mã: ô kề theo phía "dài" của chữ L
            _leg = (_r + _dr // 2, _c) if abs(_dr) == 2 else (_r, _c + _dc // 2)
            _lst.append(((_r + _dr) * COLS + _c + _dc, _leg[0] * COLS + _leg[1]))
    HORSE_MOVES.append(_lst)

# Bảng ngược để kiểm tra "ô sq có bị chiếu không":
# HORSE_ATTACKERS[sq] = [(ô mã, chân mã)] mà mã ở đó đánh tới sq
# Vì sao cần "bảng NGƯỢC"? Để biết tướng ở ô K có bị chiếu không, cách chậm là
# sinh hết nước của đối thủ rồi xem có nước nào tới K. Cách nhanh: đứng TỪ K
# nhìn ra: "những ô nào mà NẾU có mã địch đứng đó thì đánh tới K?" -> tra
# HORSE_ATTACKERS[K], chỉ vài ô cần xem. Lưu ý chân mã ở đây là chân của con mã
# tấn công (tính từ ô mã đứng), không phải tính từ K: hai cái khác nhau.
HORSE_ATTACKERS = [[] for _ in range(SIZE)]
for _f in range(SIZE):
    for _t, _leg in HORSE_MOVES[_f]:
        HORSE_ATTACKERS[_t].append((_f, _leg))
# PAWN_ATTACKERS[color][sq] = các ô mà tốt màu `color` đứng đó đánh tới sq
# (cũng là bảng ngược, cùng ý tưởng; tách màu vì tốt hai bên đi ngược chiều)
PAWN_ATTACKERS = {1: [[] for _ in range(SIZE)], 2: [[] for _ in range(SIZE)]}
for _color in (1, 2):
    for _f in range(SIZE):
        for _t in PAWN_MOVES[_color][_f]:
            PAWN_ATTACKERS[_color][_t].append(_f)


class Board(bytearray):
    """bytearray (truy cập nhanh hơn numpy từng ô) + tobytes() như numpy,
    để minimax.state_key dùng được làm khoá bảng chuyển vị.

    Vì sao không dùng numpy như bàn m,n,k? Cờ tướng đọc/ghi TỪNG Ô rất nhiều
    lần (sinh nước, kiểm tra chiếu). Với numpy, mỗi b[i] phải tạo một đối
    tượng numpy nhỏ -> chậm. bytearray trả thẳng số int Python -> nhanh hơn.
    Mỗi ô 1 byte (0..15), 90 ô = 90 byte.
    """
    def tobytes(self):
        """bytes bất biến (hash được) -> dùng làm khoá dict cho bảng chuyển vị."""
        return bytes(self)

    def copy(self):
        """Bản sao vẫn là Board (bytearray thường không có tobytes())."""
        return Board(self)


# =========================================================================
#                               TRẠNG THÁI
# =========================================================================
class XiangqiState(GameState):
    """Một thế cờ tướng. Các thuộc tính:
      board        90 byte, mã quân từng ô (xem đầu file)
      kings        kings[1], kings[2] = ô của tướng Đỏ/Đen (kings[0] bỏ trống
                   để chỉ số trùng số người chơi) -> khỏi phải dò cả bàn tìm tướng
      attackers    số quân tấn công (Xe/Mã/Pháo/Tốt) còn lại của mỗi bên,
                   để xét luật hoà "không bên nào còn quân tấn công"
      player       1 = Đỏ, 2 = Đen đến lượt
      history      các nước đã đi (để undo và đếm số nước)
      _stack       với mỗi nước: (quân bị ăn, no_capture trước nước đó) -> undo
      no_capture   số nước liên tiếp không ăn quân (luật hoà)
      _moves       cache danh sách nước hợp lệ của thế hiện tại (None = chưa tính)
      _result      cache kết quả (None = chưa tính)
    Hai cache bị xoá (về None) mỗi khi play()/undo(), vì thế cờ đã đổi.
    """

    def __init__(self, fen=START_FEN, max_plies=200, max_no_capture=120):
        """fen: thế cờ xuất phát (mặc định thế ban đầu; truyền FEN khác để
        thử thế giữa ván, vd trong test). max_plies, max_no_capture: hai
        giới hạn hoà, giúp mọi ván đều kết thúc (cần cho rollout của MCTS).
        Phần còn lại do set_fen() điền."""
        self.max_plies = max_plies
        self.max_no_capture = max_no_capture
        self.board = Board(SIZE)
        self.kings = [None, None, None]         # kings[color] = ô của tướng
        self.attackers = [0, 0, 0]              # số Xe/Mã/Pháo/Tốt của mỗi bên
        self.player = 1
        self.history = []                       # các nước đã đi
        self._stack = []                        # (quân bị ăn, no_capture cũ) để undo
        self.no_capture = 0                     # số nước liên tiếp không ăn quân
        self._moves = None                      # cache legal moves của thế hiện tại
        self._result = None                     # cache result()
        self.set_fen(fen)

    # ------------------------------------------------------------ FEN
    def set_fen(self, fen):
        """Nạp thế cờ từ FEN (vd START_FEN). Chữ hoa = Đỏ, chữ thường = Đen;
        sau dấu cách: 'w'/'r' = Đỏ đi, 'b' = Đen đi."""
        parts = fen.split()
        rows = parts[0].split("/")
        if len(rows) != ROWS:
            raise ValueError(f"FEN cần {ROWS} hàng: {fen!r}")
        b = Board(SIZE)
        for r, row in enumerate(rows):
            c = 0
            for ch in row:
                if ch.isdigit():
                    c += int(ch)
                else:
                    kind = FEN_PIECES[ch.lower()]
                    b[r * COLS + c] = make_piece(kind, 1 if ch.isupper() else 2)
                    c += 1
            if c != COLS:
                raise ValueError(f"Hàng {r} của FEN không đủ {COLS} cột: {row!r}")
        self.board = b
        self.kings = [None, None, None]
        self.attackers = [0, 0, 0]
        for sq, p in enumerate(b):
            if p:
                col = color_of(p)
                if p & 7 == KING:
                    self.kings[col] = sq
                elif p & 7 in ATTACKING:
                    self.attackers[col] += 1
        if self.kings[1] is None or self.kings[2] is None:
            raise ValueError("FEN thiếu tướng")
        self.player = 2 if len(parts) > 1 and parts[1].lower() == "b" else 1
        self.history, self._stack, self.no_capture = [], [], 0
        self._moves = self._result = None

    def fen(self):
        """Thế cờ hiện tại -> chuỗi FEN (ngược của set_fen). Đếm ô trống liên
        tiếp thành một chữ số. Test kiểm tra set_fen(fen()) ra lại đúng thế."""
        rows = []
        for r in range(ROWS):
            s, empty = "", 0
            for c in range(COLS):
                p = self.board[r * COLS + c]
                if not p:
                    empty += 1
                    continue
                if empty:
                    s += str(empty); empty = 0
                ch = PIECE_CHARS[p & 7]
                s += ch.upper() if color_of(p) == 1 else ch
            rows.append(s + (str(empty) if empty else ""))
        return "/".join(rows) + (" w" if self.player == 1 else " b")

    # --------------------------------------------------------- chiếu tướng
    def _attacked(self, sq, by):
        """Ô `sq` có bị bên `by` tấn công không (kể cả "lộ mặt tướng").

        Cách làm: đứng TẠI `sq` nhìn ra ngoài (bảng ngược), không sinh nước
        của đối thủ. Kiểm tra lần lượt:
          1. 4 tia thẳng (RAYS):
             - quân ĐẦU TIÊN gặp là Xe địch -> bị tấn công
             - quân đầu tiên là Tướng địch VÀ tia dọc -> "lộ mặt tướng": hai
               tướng nhìn thẳng nhau, coi như tướng địch "ăn" được -> cấm
             - quân đầu tiên (bất kỳ màu) là NGÒI; quân THỨ HAI là Pháo địch
               -> pháo bắn qua ngòi -> bị tấn công. Gặp quân thứ hai thì dừng.
          2. Mã địch: tra HORSE_ATTACKERS, mã không bị cản chân -> bị tấn công
          3. Tốt địch: tra PAWN_ATTACKERS
        (Sĩ, Tượng không bao giờ qua sông/ra khỏi cung để chiếu tướng đối
        phương nên không cần kiểm tra; Tướng đã xử lý ở bước "lộ mặt".)
        """
        b = self.board
        rook, cannon = make_piece(ROOK, by), make_piece(CANNON, by)
        king = make_piece(KING, by)
        for d, ray in enumerate(RAYS[sq]):
            screen = False
            for t in ray:
                p = b[t]
                if not p:
                    continue
                if not screen:
                    if p == rook or (p == king and d in VERTICAL):
                        return True
                    screen = True               # quân đầu tiên làm ngòi
                else:
                    if p == cannon:
                        return True
                    break
        horse = make_piece(HORSE, by)
        for f, leg in HORSE_ATTACKERS[sq]:
            if b[f] == horse and not b[leg]:
                return True
        pawn = make_piece(PAWN, by)
        for f in PAWN_ATTACKERS[by][sq]:
            if b[f] == pawn:
                return True
        return False

    def in_check(self, color=None):
        """Tướng của `color` (mặc định: người đến lượt) có đang bị chiếu không."""
        color = self.player if color is None else color
        return self._attacked(self.kings[color], 3 - color)

    # --------------------------------------------------------- sinh nước
    def _pseudo_moves(self):
        """Mọi nước đúng cách đi của từng quân, CHƯA loại nước tự để bị chiếu.

        Duyệt 90 ô, gặp quân của người đến lượt thì sinh nước theo loại quân.
        `base = f * SIZE` để nước = base + ô_đích = from*90 + to.
          Xe   : đi dọc tia tới khi gặp quân; quân địch thì ăn được, rồi dừng.
          Pháo : khi CHƯA có ngòi đi như Xe nhưng KHÔNG ăn; gặp quân đầu tiên
                 -> thành ngòi (screen = True); sau ngòi gặp quân địch -> ăn.
          Mã, Tượng: tra bảng, bỏ nếu chân mã / mắt tượng có quân.
          Tướng, Sĩ, Tốt: tra bảng, ô đích trống hoặc có quân địch là được.
        Mọi loại: không được ăn quân CÙNG màu.
        """
        b, me = self.board, self.player
        out = []
        for f in range(SIZE):
            p = b[f]
            if not p or color_of(p) != me:
                continue
            kind, base = p & 7, f * SIZE
            if kind == ROOK or kind == CANNON:
                for ray in RAYS[f]:
                    screen = False
                    for t in ray:
                        q = b[t]
                        if not screen:
                            if not q:
                                out.append(base + t)
                                continue
                            if kind == ROOK:
                                if color_of(q) != me:
                                    out.append(base + t)
                                break
                            screen = True       # pháo gặp ngòi
                        elif q:
                            if color_of(q) != me:
                                out.append(base + t)
                            break
            elif kind == HORSE:
                for t, leg in HORSE_MOVES[f]:
                    q = b[t]
                    if not b[leg] and (not q or color_of(q) != me):
                        out.append(base + t)
            elif kind == ELEPHANT:
                for t, eye in ELEPHANT_MOVES[me][f]:
                    q = b[t]
                    if not b[eye] and (not q or color_of(q) != me):
                        out.append(base + t)
            else:
                table = (KING_MOVES if kind == KING else
                         ADVISOR_MOVES if kind == ADVISOR else PAWN_MOVES)
                for t in table[me][f]:
                    q = b[t]
                    if not q or color_of(q) != me:
                        out.append(base + t)
        return out

    def _is_legal(self, mv):
        """Đi thử nước giả-hợp-lệ `mv` rồi xem tướng mình có bị chiếu không.

        Kỹ thuật "đi thử - kiểm tra - trả lại" (make/unmake) chỉ trên 2 ô:
        không gọi play()/undo() đầy đủ cho nhanh. Nếu quân đi là TƯỚNG thì ô
        cần kiểm tra là ô mới `t`, không phải self.kings[me] (chưa cập nhật).
        Một hàm này bắt được cả 3 lỗi: tự để bị chiếu, không thoát chiếu,
        và tự gây "lộ mặt tướng" (vì _attacked có xét lộ mặt).
        """
        b, me = self.board, self.player
        f, t = divmod(mv, SIZE)
        p, q = b[f], b[t]
        b[t], b[f] = p, 0
        ksq = t if p & 7 == KING else self.kings[me]
        bad = self._attacked(ksq, 3 - me)
        b[f], b[t] = p, q
        return not bad

    def _all_legal(self):
        """Mọi nước hợp lệ của thế hiện tại, KHÔNG xét luật hoà; tính một lần
        rồi cache vào _moves (result() và legal_moves() đều cần, khỏi tính 2 lần)."""
        if self._moves is None:
            self._moves = [mv for mv in self._pseudo_moves() if self._is_legal(mv)]
        return self._moves

    # ----------------------------------------------------- giao diện chung
    def legal_moves(self):
        """Giao diện chung (GameState): ván đã xong (kể cả hoà vì giới hạn)
        thì trả [], còn lại trả các nước hợp lệ."""
        return [] if self.result() != ONGOING else self._all_legal()

    def result(self):
        """ONGOING / DRAW / 1 / 2, theo đúng thứ tự ưu tiên:
          1. Người đến lượt hết nước -> THUA (luật cờ tướng: bị vây cũng thua,
             khác cờ vua là hoà)
          2. Quá max_plies, quá max_no_capture, hoặc không bên nào còn quân
             tấn công -> HOÀ
          3. Còn lại -> ONGOING
        Kết quả được cache trong _result cho tới nước đi tiếp theo."""
        if self._result is None:
            if not self._all_legal():
                self._result = 3 - self.player   # hết nước (bí/vây) -> thua
            elif (len(self.history) >= self.max_plies
                  or self.no_capture >= self.max_no_capture
                  or (self.attackers[1] == 0 and self.attackers[2] == 0)):
                self._result = DRAW
            else:
                self._result = ONGOING
        return self._result

    def play(self, mv):
        """Đi nước mv TẠI CHỖ. Không kiểm tra hợp lệ (người gọi phải lấy mv
        từ legal_moves()). Cập nhật: bàn, ô tướng, số quân tấn công, đẩy
        (quân bị ăn, no_capture cũ) vào _stack để undo() trả lại được."""
        b = self.board
        f, t = divmod(mv, SIZE)
        p, q = b[f], b[t]
        b[t], b[f] = p, 0
        if p & 7 == KING:
            self.kings[self.player] = t
        if q:
            if q & 7 in ATTACKING:
                self.attackers[3 - self.player] -= 1
        self._stack.append((q, self.no_capture))
        self.no_capture = 0 if q else self.no_capture + 1
        self.history.append(mv)
        self.player = 3 - self.player
        self._moves = self._result = None

    def undo(self):
        """Hoàn tác nước cuối: làm ngược lại play() theo đúng thứ tự.
        Quân bị ăn lấy từ _stack (bàn không nhớ được nó đã ăn gì).
        Alpha-Beta và perft gọi play/undo hàng triệu lần nên phải rẻ."""
        mv = self.history.pop()
        q, self.no_capture = self._stack.pop()
        self.player = 3 - self.player
        b = self.board
        f, t = divmod(mv, SIZE)
        p = b[t]
        b[f], b[t] = p, q
        if p & 7 == KING:
            self.kings[self.player] = f
        if q and q & 7 in ATTACKING:
            self.attackers[3 - self.player] += 1
        self._moves = self._result = None

    def clone(self):
        """Bản sao độc lập. Dùng __new__ để bỏ qua __init__ (không phải đọc
        lại FEN). Mọi list được sao chép, riêng _moves dùng chung được vì
        không ai sửa list đó tại chỗ: play()/undo() chỉ gán _moves = None."""
        s = XiangqiState.__new__(XiangqiState)
        s.max_plies, s.max_no_capture = self.max_plies, self.max_no_capture
        s.board = self.board.copy()
        s.kings, s.attackers = list(self.kings), list(self.attackers)
        s.player, s.no_capture = self.player, self.no_capture
        s.history, s._stack = list(self.history), list(self._stack)
        s._moves, s._result = self._moves, self._result   # list không bị sửa tại chỗ
        return s

    def evaluate(self):
        """Điểm theo góc nhìn người đến lượt, trong (-1, 1).
        = vật chất + điểm nhỏ cho quân tấn công (Xe, Mã, Pháo, Tốt) càng gần
        tướng địch càng cao. Phần thứ hai giúp Alpha-Beta độ sâu thấp biết dồn
        quân về phía tướng để chiếu bí, thay vì ăn hết quân rồi đi loanh quanh.

        Cách tính:
          score = tổng (giá trị quân Đỏ) - tổng (giá trị quân Đen)
            giá trị = VALUES[loại]  (tốt đã qua sông: PAWN_CROSSED = 200)
                    + với quân tấn công: PROXIMITY * (19 - khoảng cách Manhattan
                      tới tướng địch)    (19 = ROWS + COLS; càng gần càng nhiều)
          Đổi dấu nếu Đen đến lượt (điểm theo người đến lượt).
          tanh(score / 1500) ép về (-1, 1): hơn 1 Xe (~900) -> ~0.54,
          hơn 2 Xe -> ~0.83; không bao giờ chạm ±1 (±1 dành cho thắng/thua).
        Thế ban đầu đối xứng nên điểm = 0.
        """
        score = 0
        kings = self.kings
        for sq, p in enumerate(self.board):
            if not p:
                continue
            kind = p & 7
            v = VALUES[kind]
            col = color_of(p)
            r = sq // COLS
            if kind == PAWN and not _own_side(col, r):
                v = PAWN_CROSSED
            if kind in ATTACKING:
                kr, kc = divmod(kings[3 - col], COLS)
                v += PROXIMITY * (ROWS + COLS - abs(r - kr) - abs(sq % COLS - kc))
            score += v if col == 1 else -v
        if self.player == 2:
            score = -score
        return math.tanh(score / EVAL_SCALE)

    def rollout(self, policy="random", rng=None):
        """Chơi ngẫu nhiên tới hết ván trên bản sao, trả người thắng."""
        rng = rng or random
        s = self.clone()
        while s.result() == ONGOING:
            s.play(rng.choice(s._all_legal()))
        return s.result()

    # ---------------------------------------------- tiện ích cho quiescence
    # Quiescence search: khi Alpha-Beta hết độ sâu giữa lúc đang đổi quân
    # (vd vừa ăn Xe, bên kia sắp ăn lại), evaluate() ngay sẽ sai lệch lớn.
    # Nên đi tiếp RIÊNG các nước ăn quân tới khi thế cờ "yên" rồi mới chấm.
    def is_capture(self, mv):
        """Nước mv có ăn quân không: ô đích (mv % 90) có quân thì là ăn."""
        return self.board[mv % SIZE] != EMPTY

    def captures(self):
        """Các nước hợp lệ ĂN QUÂN, quân bị ăn giá trị cao trước (MVV-LVA).

        MVV-LVA = "Most Valuable Victim - Least Valuable Attacker": ưu tiên
        ăn quân ĐẮT nhất, và nếu cùng nạn nhân thì dùng quân RẺ nhất để ăn
        (vd Tốt ăn Xe trước Xe ăn Xe). Thứ tự tốt giúp Alpha-Beta cắt sớm.
        Khoá sắp xếp: (-giá trị quân bị ăn, giá trị quân đi ăn).
        mv % 90 = ô đích (nạn nhân), mv // 90 = ô xuất phát (kẻ ăn).
        """
        b = self.board
        caps = [mv for mv in self.legal_moves() if b[mv % SIZE]]
        caps.sort(key=lambda mv: (-VALUES[b[mv % SIZE] & 7], VALUES[b[mv // SIZE] & 7]))
        return caps

    # ------------------------------------------------------------ perft
    def perft(self, depth):
        """Số thế cờ lá sau đúng `depth` nước (chỉ theo luật đi, bỏ qua luật hoà).

        PERFT ("performance test") là cách chuẩn để kiểm tra bộ sinh nước:
        đếm mọi chuỗi nước dài `depth` rồi so với con số đã biết của cộng đồng
        cờ tướng (44; 1 920; 79 666; 3 290 240 từ thế ban đầu). Sai một luật
        nhỏ (vd quên cản chân mã) là con số lệch ngay. tests/test_xiangqi.py
        kiểm tra cả thế ban đầu lẫn 4 thế giữa ván.
        Tối ưu: ở depth == 1 chỉ cần ĐẾM số nước, không phải đi từng nước.
        Gọi thẳng _pseudo_moves/_is_legal (không qua legal_moves) để bỏ qua
        luật hoà, đúng định nghĩa perft.
        """
        if depth == 0:
            return 1
        moves = [mv for mv in self._pseudo_moves() if self._is_legal(mv)]
        if depth == 1:
            return len(moves)
        total = 0
        for mv in moves:
            self.play(mv)
            total += self.perft(depth - 1)
            self.undo()
        return total

    # ------------------------------------------------------------ hiển thị
    def move_str(self, move):
        """from*90+to -> ICCS, vd nước pháo đầu của Đỏ: 'h2e2'."""
        f, t = divmod(move, SIZE)
        return _sq_str(f) + _sq_str(t)

    def parse_move(self, s):
        """ICCS -> from*90+to (ngược của move_str). Chấp nhận 'h2-e2'."""
        s = s.replace("-", "").strip().lower()
        return _parse_sq(s[:2]) * SIZE + _parse_sq(s[2:4])

    def __str__(self):
        """Vẽ bàn cờ bằng chữ cho print(): chữ HOA = Đỏ, thường = Đen,
        "." = trống, "~~~" = sông; số hàng và tên cột theo ICCS."""
        lines = []
        for r in range(ROWS):
            row = []
            for c in range(COLS):
                p = self.board[r * COLS + c]
                if not p:
                    row.append(".")
                else:
                    ch = PIECE_CHARS[p & 7]
                    row.append(ch.upper() if color_of(p) == 1 else ch)
            lines.append(f"{ROWS - 1 - r} " + " ".join(row))
            if r == 4:
                lines.append("  " + "~" * (2 * COLS - 1))   # sông
        lines.append("  " + " ".join("abcdefghi"))
        lines.append("Đỏ (chữ hoa) đi" if self.player == 1 else "Đen (chữ thường) đi")
        return "\n".join(lines)


# Đổi ô <-> tên ICCS. Hàng ICCS đếm TỪ DƯỚI (phía Đỏ) lên, còn r đếm từ trên
# xuống, nên hàng ICCS = 9 - r. Ví dụ ô 70 (r=7, c=7) -> "h2".
def _sq_str(sq):
    """Chỉ số ô -> tên ICCS, vd 70 -> "h2", 0 -> "a9"."""
    r, c = divmod(sq, COLS)
    return f"{chr(ord('a') + c)}{ROWS - 1 - r}"


def _parse_sq(s):
    """Tên ICCS -> chỉ số ô (ngược của _sq_str), vd "e2" -> 67.
    Báo ValueError nếu ô nằm ngoài bàn."""
    c = ord(s[0]) - ord("a")
    r = ROWS - 1 - int(s[1])
    if not _on_board(r, c):
        raise ValueError(f"Ô không hợp lệ: {s!r}")
    return r * COLS + c
