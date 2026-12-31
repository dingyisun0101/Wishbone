"""Generate independent FP8 rounding tables with mpmath's Python backend."""
from bisect import bisect_left
import os
from pathlib import Path

os.environ["MPMATH_NOGMPY"] = "1"
import mpmath as mp

INVALID, OVERFLOW = 0xff, 0x7f


def table(f, bias, maximum):
    def decode(i):
        e, m = divmod(i, 1 << f)
        return mp.ldexp(mp.mpf(m + ((1 << f) if e else 0)), max(e, 1) - bias - f)

    positive = [decode(i) for i in range(maximum+2)]
    mid = [(x+y)/2 for x, y in zip(positive, positive[1:])]

    def nearest(x, minus=False):
        v = abs(x)
        i = bisect_left(mid, v)
        if i <= maximum and i % 2 and v == mid[i]:
            i += 1
        if i > maximum and f == 3:
            return OVERFLOW
        return i | (128 if x < 0 or minus else 0)

    values = [(i | sign, -x if sign else x)
              for sign in (0, 128) for i, x in enumerate(positive[:-1])]
    data = bytearray()
    for i, x in values:
        data.extend([nearest(mp.exp(x)),
                     nearest(mp.log(x)) if x > 0 else INVALID,
                     nearest(mp.sin(x), i == 128), nearest(mp.cos(x)),
                     nearest(mp.sqrt(x), i == 128) if x >= 0 else INVALID,
                     nearest(abs(x)), nearest(x*x)])
        for j, y in values:
            if (x == 0 and y <= 0) or (x < 0 and not mp.isint(y)):
                power = INVALID
            elif x == 0:
                power = 128 if i == 128 and mp.isint(y) and int(y) % 2 else 0
            else:
                power = nearest(mp.power(x, y))
            s = x*x + y*y
            r = mp.sqrt(s)
            data.extend([power, nearest(r), nearest(s), nearest(mp.sqrt((r+x)/2)),
                         nearest(mp.sqrt((r-x)/2), j >= 128)])
    return data


for name, args in [("e4m3fn", (3, 7, 126)), ("e5m2", (2, 15, 123))]:
    with mp.workprec(192):
        data = table(*args)
    with mp.workprec(384):
        assert data == table(*args)
    print(name, len(data))
    Path(__file__).with_name(name + ".u8").write_bytes(data)
