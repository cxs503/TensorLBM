from collections import Counter

from tensorlbm.quadtree_amr2d import acoustic_schedule


def test_eight_levels():
    events = list(acoustic_schedule(7))
    counts = Counter(l for phase, l, a, b in events if phase == "predict")
    assert counts == {l: 2**l for l in range(8)}
    stack = []
    for phase, l, a, b in events:
        assert b - a == 2 ** (7 - l)
        if phase == "predict":
            if l:
                parent, pa, pb = stack[-1]
                assert parent == l - 1 and pa <= a < b <= pb
            if l < 7:
                stack.append((l, a, b))
        else:
            assert stack.pop() == (l, a, b)
    assert not stack
    for l in range(8):
        intervals = [(a, b) for phase, k, a, b in events if phase == "predict" and k == l]
        assert intervals[0][0] == 0 and intervals[-1][1] == 128
        assert all(x[1] == y[0] for x, y in zip(intervals, intervals[1:]))
