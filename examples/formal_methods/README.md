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
- `page_arena.dfy`, `page_arena_bug.dfy`: the proof, below.
- `compare_with_python.py`: checks the proof's Dafny copy against `arena.py`.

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

## Does the Dafny copy match arena.py?

The proof is about the Dafny copy. Nothing in Dafny ties it to `arena.py`:
the copy was written by hand from that code, so it must be checked against it.
`compare_with_python.py` does that check:

1. Dafny turns `page_arena.dfy` into Python (`dafny build --target py`).
2. The script runs that Python and the real `PythonPageArena` on every step
   sequence `check_arena.py` explores.
3. After every step it compares the owner counts and the free list, in order.

`--wrong-copy` first changes one line of the copy: release puts a freed page
at the front of the free list instead of the back. Output on main at 62b23c6946:

```
comparing page_arena.dfy with arena.py: 3 pages, requests A, B
dafny verify: Dafny program verifier finished with 12 verified, 0 errors
same owner counts and free list after every step (408 steps compared)

comparing a WRONG Dafny copy with arena.py: 3 pages, requests A, B
dafny verify: Dafny program verifier finished with 12 verified, 0 errors
they differ after these steps (4 steps compared):
  1. A acquire page 0
  2. A release page 0
  arena.py:  owners [0, 0, 0], free list [1, 2, 0]
  Dafny copy: owners [0, 0, 0], free list [0, 1, 2]

comparing page_arena.dfy with arena.py: 4 pages, requests A, B, C
dafny verify: Dafny program verifier finished with 12 verified, 0 errors
same owner counts and free list after every step (51648 steps compared)
```

The wrong copy still passes the proof, because the three rules don't depend
on the order of the free list. Only the comparison with the real code catches it.

## What this does and doesn't show

- The checker runs the real Python. Its "every rule held" covers only the
  sizes it searched.
- The proof covers every size, but only for the Dafny copy. The comparison
  shows the copy and `arena.py` agree at small sizes. Run it again whenever
  `arena.py` changes. Proving the shipped code itself, with no copy, needs code
  written in a language with a prover (Dafny, or Verus for Rust).
- M* uses the Rust arena (`rust/src/page_arena.rs`) when the extension is
  built. None of these files check it.
- All three check only the three rules above, and only the three steps
  modelled. `give_back`, `seal`, streams, `acquire(n)` for n > 1 and releasing
  several pages in one call are left out.
- The same search, done on a separate model written in TLA+ instead of on the
  code, is the usual way to check a protocol such as KV admission and
  preemption (`mstar/engine/resources/kv/manager.py`), whose stalls
  (#1581, #1582, #1584) were found by random sweeps.
