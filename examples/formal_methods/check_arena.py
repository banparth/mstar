"""Model-check M*'s real page arena (mstar/engine/resources/kv/arena.py).

Tries every order of acquire / share / release, for a few requests on a small
pool, and checks the arena's rules after every step. Prints the shortest list
of steps that breaks a rule, or how many states it checked if none does.

Run from the repo root (CPU only, no GPU):
  python examples/formal_methods/check_arena.py              # the real code
  python examples/formal_methods/check_arena.py --bug        # one planted bug
  python examples/formal_methods/check_arena.py --pages 4 --requests 3
"""
import argparse
from collections import deque

from mstar.engine.resources.kv.arena import PythonPageArena


class BuggyArena(PythonPageArena):
    """The real arena with one planted bug in release(): it frees a page when
    the owner count drops to 1 instead of 0."""

    def release(self, pages):
        freed = []
        for page in pages:
            self.num_owners[page] -= 1
            if self.num_owners[page] <= 1:  # the real code says == 0
                freed.append(page)
        self.allocator.free(freed)


# ---- the rules: checked after every step ------------------------------------

def broken_rule(arena, holders):
    """None if every rule holds, else what is wrong."""
    free = arena.free_pages()
    if len(free) != len(set(free)):
        return f"a page is on the free list twice: {free}"
    for page in range(arena.max_num_pages):
        if (page in free) != (len(holders[page]) == 0):
            who = ", ".join(holders[page])
            return f"page {page} is on the free list but {who} still holds it"
        if arena.owners(page) != len(holders[page]):
            return (f"page {page} has owner count {arena.owners(page)} "
                    f"but {len(holders[page])} requests hold it")
    return None


# ---- the steps a request can take -------------------------------------------

def possible_steps(arena, holders, requests):
    steps = []
    for r in requests:
        if arena.num_free > 0:
            steps.append(("acquire", r, None))
        for page, who in enumerate(holders):
            if r in who:
                steps.append(("release", r, page))
            elif who:  # someone else holds it: r reuses it (a prefix cache hit)
                steps.append(("share", r, page))
    return steps


def do_step(arena, holders, step):
    kind, r, page = step
    if kind == "acquire":
        page = arena.acquire(1)[0]
        holders[page].append(r)
    elif kind == "share":
        arena.retain([page])
        holders[page].append(r)
    else:
        arena.release([page])
        holders[page].remove(r)
    return page


def replay(arena_class, pages, path):
    """A fresh arena with ``path`` applied: the state at the end of the path."""
    arena = arena_class(pages)
    holders = [[] for _ in range(pages)]
    for step in path:
        do_step(arena, holders, step)
    return arena, holders


def state_key(arena, holders):
    return (tuple(arena.num_owners), tuple(arena.free_pages()),
            tuple(tuple(sorted(who)) for who in holders))


# ---- the checker: breadth-first over every reachable state ------------------

def check(arena_class, pages, requests):
    arena, holders = replay(arena_class, pages, [])
    seen = {state_key(arena, holders)}
    todo = deque([[]])  # each entry is the list of steps that reaches a state
    while todo:
        path = todo.popleft()
        arena, holders = replay(arena_class, pages, path)
        for step in possible_steps(arena, holders, requests):
            arena, holders = replay(arena_class, pages, path)
            page = do_step(arena, holders, step)
            new_path = path + [(step[0], step[1], page)]
            problem = broken_rule(arena, holders)
            if problem:
                return len(seen), new_path, problem
            key = state_key(arena, holders)
            if key not in seen:
                seen.add(key)
                todo.append(new_path)
    return len(seen), None, None


def describe(step):
    kind, r, page = step
    if kind == "acquire":
        return f"{r} acquires a page and gets page {page}"
    if kind == "share":
        return f"{r} shares page {page} (prefix cache hit)"
    return f"{r} releases page {page}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bug", action="store_true")
    p.add_argument("--pages", type=int, default=3)
    p.add_argument("--requests", type=int, default=2)
    args = p.parse_args()
    arena_class = BuggyArena if args.bug else PythonPageArena
    requests = [chr(ord("A") + i) for i in range(args.requests)]
    label = "with the planted bug" if args.bug else "as on main"
    print(f"arena {label}: {args.pages} pages, requests {', '.join(requests)}")
    n, path, problem = check(arena_class, args.pages, requests)
    if path is None:
        print(f"checked all {n} reachable states: every rule held in each")
        return
    print(f"rule broken after {len(path)} steps ({n} states checked before it):")
    for i, step in enumerate(path, 1):
        print(f"  {i}. {describe(step)}")
    print(f"  broken: {problem}")


if __name__ == "__main__":
    main()
