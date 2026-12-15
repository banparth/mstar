"""An ordinary unit test of the page arena: one order of steps, picked by hand.
It passes on the real code AND on the code with the planted bug, which is
what check_arena.py finds in 3 steps.

Run from the repo root: python examples/formal_methods/unit_test_example.py
"""
from check_arena import BuggyArena

from mstar.engine.resources.kv.arena import PythonPageArena


def ordinary_test(arena_class):
    arena = arena_class(3)
    a = arena.acquire(1)  # A gets a page
    b = arena.acquire(1)  # B gets another page
    assert a != b
    arena.release(a)  # A finishes
    assert arena.num_free == 2
    arena.release(b)  # B finishes
    assert arena.num_free == 3


if __name__ == "__main__":
    for cls in (PythonPageArena, BuggyArena):
        ordinary_test(cls)
        print(f"ordinary test passed on {cls.__name__}")
