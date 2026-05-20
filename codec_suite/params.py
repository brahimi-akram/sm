from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    gop: int = 8
    quality: int = 50
    block: int = 8
    macroblock: int = 16
    search: int = 8
    subsample: bool = True


DEFAULT_PARAMS = Params()

