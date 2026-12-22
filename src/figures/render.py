"""Produce editable 180-mm PDF figures, with no external document inputs."""


def run():
    from .application import s7, s8, s9
    from .associations import extra, second, supp10, third
    from .first import first
    from .fourth import fourth
    from .supp_figs import s1, s4, s5, s6

    for draw in (
        first,
        second,
        third,
        fourth,
        s1,
        lambda: extra(2),
        lambda: extra(3),
        s4,
        s5,
        s6,
        s7,
        s8,
        s9,
        supp10,
    ):
        path = draw()
        print(path.name, flush=True)
