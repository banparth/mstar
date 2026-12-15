# Model checking and proof on M*'s page arena

A small worked example of model checking and proof, on real M* code:
`PythonPageArena` in `mstar/engine/resources/kv/arena.py`, the bookkeeping
that hands out KV cache pages and tracks how many requests hold each page.

## The rules being checked

From the arena's own docstring ("a page goes back to the allocator when its
last owner releases it, not its first"), written as three rules that must hold
after every step:

1. No page is on the free list twice.
2. A page is on the free list exactly when no request holds it.
3. A page's owner count equals the number of requests that hold it.

If rule 2 breaks, the next `acquire` can hand a page to a new request while
another request still reads it, and that request's KV cache is overwritten.

## What the files do

- `unit_test_example.py`: an ordinary unit test. It tries one order of steps,
  picked by hand.
- `check_arena.py`: the model checker. Each request can, at any point, acquire
  a page, share a page another request holds (a prefix cache hit, `retain`) or
  release a page it holds. The checker tries every order of these steps,
  breadth first, skips states it has already seen, and checks the three rules
  after every step. Each state is rebuilt by replaying its steps on a fresh
  arena, so the code under check is the real one, not a copy.
- `BuggyArena` in `check_arena.py`: the real arena with one planted bug.
  `release` frees a page when its owner count drops to 1 instead of 0.

## Run it

CPU only, from the repo root, with M* installed in the venv:

```
python examples/formal_methods/unit_test_example.py
python examples/formal_methods/check_arena.py
python examples/formal_methods/check_arena.py --bug
python examples/formal_methods/check_arena.py --pages 4 --requests 3
```

Output on main at 62b23c6946:

```
ordinary test passed on PythonPageArena
ordinary test passed on BuggyArena

arena as on main: 3 pages, requests A, B
checked all 78 reachable states: every rule held in each

arena with the planted bug: 3 pages, requests A, B
rule broken after 3 steps (19 states checked before it):
  1. A acquires a page and gets page 0
  2. B shares page 0 (prefix cache hit)
  3. A releases page 0
  broken: page 0 is on the free list but B still holds it

arena as on main: 4 pages, requests A, B, C
checked all 4553 reachable states: every rule held in each
```

The unit test passes on the buggy arena because it never shares a page. The
checker finds the bug because it tries the order the test's author didn't
think of.

## The same rules, proved for every size (Dafny)

The checker's "every rule held" covers only the sizes it searched. A proof
covers every pool size and every number of requests. It does not visit
states. It shows two things: the rules hold for a new arena, and each step
keeps them true from any state where they held. Dafny checks both claims.

- `page_arena.dfy`: the arena's state and its three steps written in Dafny,
  copied by hand from `arena.py`, plus the rules and one lemma per step.
- `page_arena_bug.dfy`: the same planted bug in `release`. Dafny must refuse it.

With Dafny 4.11.0 (`dafny verify <file>`), this is the output on main at 62b23c6946:

```
$ dafny verify examples/formal_methods/page_arena.dfy
Dafny program verifier finished with 12 verified, 0 errors

$ dafny verify examples/formal_methods/page_arena_bug.dfy
page_arena_bug.dfy(19,0): Error: a postcondition could not be proved on this return path
page_arena_bug.dfy(18,15): Related location: this is the postcondition that could not be proved
   |   ensures Rules(BuggyRelease(a, r, p))
page_arena.dfy(29,6): Related location: this proposition could not be proved
   |   && (forall p :: 0 <= p < |a.owners| ==> (p in a.free <==> a.holders[p] == {}))
Dafny program verifier finished with 2 verified, 1 error
```

Line 29 is rule 2, the rule the model checker found broken.

## What this does and doesn't show

- The checker runs the real Python. Its "every rule held" covers only the
  sizes it searched.
- The proof covers every size, but it proves the Dafny copy, not `arena.py`.
  If `arena.py` changes, the copy must be changed by hand to match. Proving
  the shipped code itself needs code written in a language with a prover
  (Dafny, or Verus for Rust).
- Both check only the three rules above, and only the three steps modelled.
  `give_back`, `seal` and streams are left out.
- The same search, done on a separate model written in TLA+ instead of on the
  code, is the usual way to check a protocol such as KV admission and
  preemption (`mstar/engine/resources/kv/manager.py`), whose stalls
  (#1581, #1582, #1584) were found by random sweeps.
