"""A small PAL program unrelated to every benchmark, for ``bench.py --pal-warmup unrelated``.

Compiling and calling it warms up Python, NumPy or JAX, and PAL's compiler, and leaves
nothing of the measured model compiled or parsed: the measured model is then compiled from
its own source, as Dice compiles its program. It takes the command line's PAL options, so
it runs on the same backend as the measured model.
"""

from pal import Fin, pal, parse_command_line_arguments

Seven = Fin(7)


@pal(**parse_command_line_arguments())
def unrelated_warmup():
    a: Seven = sample([0.1, 0.2, 0.1, 0.2, 0.1, 0.2, 0.1])
    b: Seven = sample(0.4 if b == a else 0.1)  # noqa: F821
    c: Seven = sample(0.4 if c == b else 0.1)  # noqa: F821
    return c
