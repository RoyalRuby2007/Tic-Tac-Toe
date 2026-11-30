"""Mô tả agent bằng DỮ LIỆU để đưa cho Arena (issue #7).

VẤN ĐỀ
    Arena cần một "hàm tạo agent" make_a(seed). Trước đây phải tự viết hàm
    cấp module cho từng cấu hình (vd mcts_2000(seed)), vì:
      - lambda thì không chạy song song được (workers > 1);
      - partial(MCTSAgent, 2000) thì Arena gọi make_a(seed) sẽ đặt seed vào
        tham số THỨ HAI (c), không phải seed.
    Và file JSON kết quả không ghi lại agent nào, tham số gì đã đấu.

GIẢI PHÁP: AgentSpec = loại agent + tham số
    spec = AgentSpec("mcts", iterations=2000, c=1.0)
    agent = spec(seed=7)        # == MCTSAgent(iterations=2000, c=1.0, seed=7)
    play_match(TTT, spec, AgentSpec("minimax"), 100, seed=1, name="e2")
      - seed luôn truyền bằng TÊN -> không còn bẫy partial
      - là lớp cấp module, chỉ chứa chuỗi/số -> chạy song song được
      - Arena ghi spec.to_dict() vào JSON ("agent_a", "agent_b")
      - gõ sai tên loại hoặc tham số -> báo lỗi NGAY khi tạo spec

Tên loại trùng với tên trong web demo: random, minimax, alphabeta, mcts, fast_mcts.
"""
from .fast_mcts import FastMCTSAgent
from .mcts import MCTSAgent
from .minimax import AlphaBetaAgent, MinimaxAgent
from .random_agent import RandomAgent

AGENTS = {
    "random": RandomAgent,
    "minimax": MinimaxAgent,
    "alphabeta": AlphaBetaAgent,
    "mcts": MCTSAgent,
    "fast_mcts": FastMCTSAgent,
}


class AgentSpec:
    def __init__(self, kind, **params):
        if kind not in AGENTS:
            raise ValueError(f"kind={kind!r} không hợp lệ, chọn một trong {list(AGENTS)}")
        self.kind = kind
        self.params = params
        self(seed=0)        # tạo thử một lần: sai tham số thì lỗi ngay ở đây

    def __call__(self, seed=None):
        """Tạo một agent MỚI. Arena gọi spec(seed) đầu mỗi ván."""
        return AGENTS[self.kind](seed=seed, **self.params)

    def to_dict(self):
        """Dạng ghi được vào JSON, vd {"kind": "mcts", "iterations": 2000}."""
        return {"kind": self.kind, **self.params}

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        return cls(d.pop("kind"), **d)

    def __repr__(self):
        args = "".join(f", {k}={v!r}" for k, v in self.params.items())
        return f"AgentSpec({self.kind!r}{args})"