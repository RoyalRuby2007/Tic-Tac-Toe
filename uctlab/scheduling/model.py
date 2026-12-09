from dataclasses import dataclass


# Thời gian nấu một mẻ, tính bằng phút.
MENU = {"Tom Yum": 4, "Nam": 2, "Thao moc": 3}


@dataclass(frozen=True)
class Order:
    id: str
    arrival: int
    broth: str

    @property
    def duration(self):
        return MENU[self.broth]


@dataclass(frozen=True)
class Batch:
    start: int
    end: int
    ids: tuple[str, ...]