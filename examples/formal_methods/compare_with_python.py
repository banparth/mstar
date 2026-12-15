"""Check that page_arena.dfy (the Dafny copy) behaves like arena.py (the real
code), step for step.

Dafny turns page_arena.dfy into Python. This script runs that Python and the
real PythonPageArena side by side on every sequence of acquire / share /
release steps that check_arena.py explores, and after every step compares the
owner counts and the free list (in order). Any difference is printed with the
steps that led to it.

Run from the repo root (CPU only):
  python examples/formal_methods/compare_with_python.py --dafny /path/to/dafny
  python examples/formal_methods/compare_with_python.py --dafny /path/to/dafny --wrong-copy

--wrong-copy changes one line of the Dafny copy first: release puts a freed
page at the FRONT of the free list instead of the back. The proof still passes
(the three rules don't care about order), and this comparison is what catches it.
"""
import argparse
import importlib
import pathlib
import subprocess
import sys
import tempfile
from collections import deque

from check_arena import do_step, possible_steps, replay, state_key

from mstar.engine.resources.kv.arena import PythonPageArena

HERE = pathlib.Path(__file__).resolve().parent
REAL_LINE = "var free := if owners[p] == 0 then a.free + [p] else a.free;"
WRONG_LINE = "var free := if owners[p] == 0 then [p] + a.free else a.free;"


def build_dafny_copy(dafny, wrong_copy, workdir):
    """Verify page_arena.dfy (or the wrong copy), turn it into Python, import it."""
    source = (HERE / "page_arena.dfy").read_text()
    if wrong_copy:
        assert REAL_LINE in source
        source = source.replace(REAL_LINE, WRONG_LINE)
    dfy = workdir / "page_arena.dfy"
    dfy.write_text(source)
    verify = subprocess.run([dafny, "verify", str(dfy)], capture_output=True, text=True, check=False)
    print(f"dafny verify: {verify.stdout.strip().splitlines()[-1]}")
    subprocess.run([dafny, "build", "--target", "py", "--no-verify", str(dfy),
                    "--output", str(workdir / "page_arena")], check=True, capture_output=True)
    sys.path.insert(0, str(workdir / "page_arena-py"))
    return importlib.import_module("module_")


class DafnyCopy:
    """The Dafny copy, driven with the same steps as the real arena."""

    def __init__(self, mod, pages):
        self.mod, self.f = mod, mod.default__
        self.a = self.f.NewArena(pages)

    def step(self, step):
        kind, r, page = step
        name = self.mod._dafny.Seq(r)
        if kind == "acquire":
            self.a = self.f.Acquire(self.a, name)
        elif kind == "share":
            self.a = self.f.Share(self.a, name, page)
        else:
            self.a = self.f.Release(self.a, name, page)

    def owners(self):
        return [int(x) for x in self.a.owners]

    def free(self):
        return [int(x) for x in self.a.free]


def compare(mod, pages, requests):
    """Breadth-first over every reachable state, as check_arena.py does; at
    each step compare the real arena with the Dafny copy."""
    arena, holders = replay(PythonPageArena, pages, [])
    seen = {state_key(arena, holders)}
    todo = deque([[]])
    steps_compared = 0
    while todo:
        path = todo.popleft()
        arena, holders = replay(PythonPageArena, pages, path)
        for step in possible_steps(arena, holders, requests):
            arena, holders = replay(PythonPageArena, pages, path)
            page = do_step(arena, holders, step)
            new_path = path + [(step[0], step[1], page)]
            copy = DafnyCopy(mod, pages)
            for s in new_path:
                copy.step(s)
            steps_compared += 1
            real = (list(arena.num_owners), arena.free_pages())
            model = (copy.owners(), copy.free())
            if real != model:
                return steps_compared, new_path, real, model
            key = state_key(arena, holders)
            if key not in seen:
                seen.add(key)
                todo.append(new_path)
    return steps_compared, None, None, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dafny", default="dafny", help="the dafny executable")
    p.add_argument("--wrong-copy", action="store_true")
    p.add_argument("--pages", type=int, default=3)
    p.add_argument("--requests", type=int, default=2)
    args = p.parse_args()
    requests = [chr(ord("A") + i) for i in range(args.requests)]
    label = "a WRONG Dafny copy" if args.wrong_copy else "page_arena.dfy"
    print(f"comparing {label} with arena.py: {args.pages} pages, requests {', '.join(requests)}")
    with tempfile.TemporaryDirectory() as tmp:
        mod = build_dafny_copy(args.dafny, args.wrong_copy, pathlib.Path(tmp))
        n, path, real, model = compare(mod, args.pages, requests)
    if path is None:
        print(f"same owner counts and free list after every step ({n} steps compared)")
        return
    print(f"they differ after these steps ({n} steps compared):")
    for i, (kind, r, page) in enumerate(path, 1):
        print(f"  {i}. {r} {kind} page {page}")
    print(f"  arena.py:  owners {real[0]}, free list {real[1]}")
    print(f"  Dafny copy: owners {model[0]}, free list {model[1]}")


if __name__ == "__main__":
    main()
