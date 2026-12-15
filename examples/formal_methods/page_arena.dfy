// A proof that M*'s page arena (mstar/engine/resources/kv/arena.py) keeps the
// three rules that check_arena.py checks, for ANY pool size and ANY number of
// requests, not only the small sizes the model checker searches.
//
// Run: dafny verify examples/formal_methods/page_arena.dfy
//
// How the proof works: the rules hold for a new arena, and every step
// (acquire, share, release) keeps them true when they held before it. So they
// hold after any sequence of steps. Dafny checks each of these claims itself;
// a lemma with an empty body {} means Dafny needed no help.

type Req = string  // a request, by name: there are infinitely many names, so any number of requests

// The arena's state, as PythonPageArena keeps it, plus `holders`: which
// requests hold each page. `holders` exists only in the proof, to state the rules.
datatype Arena = Arena(
  owners: seq<int>,       // PythonPageArena.num_owners
  free: seq<int>,         // the allocator's free list, in hand-out order
  holders: seq<set<Req>>  // holders[p]: the requests holding page p
)

predicate Rules(a: Arena)
{
  |a.holders| == |a.owners|
  && (forall i :: 0 <= i < |a.free| ==> 0 <= a.free[i] < |a.owners|)
  // rule 1: no page is on the free list twice
  && (forall i, j :: 0 <= i < j < |a.free| ==> a.free[i] != a.free[j])
  // rule 2: a page is on the free list exactly when no request holds it
  && (forall p :: 0 <= p < |a.owners| ==> (p in a.free <==> a.holders[p] == {}))
  // rule 3: a page's owner count equals the number of requests holding it
  && (forall p :: 0 <= p < |a.owners| ==> a.owners[p] == |a.holders[p]|)
}

// ---- a new arena: PythonPageArena(n) ----------------------------------------

function NewArena(n: nat): Arena
{
  Arena(seq(n, _ => 0), seq(n, i => i), seq(n, _ => {}))
}

lemma NewArenaFollowsRules(n: nat)
  ensures Rules(NewArena(n))
{
  var a := NewArena(n);
  forall p | 0 <= p < n
    ensures p in a.free
  {
    assert a.free[p] == p;
  }
}

// ---- acquire(1): the first free page, its owner count set to 1 --------------

function Acquire(a: Arena, r: Req): Arena
  requires Rules(a) && |a.free| > 0
{
  var p := a.free[0];
  Arena(a.owners[p := 1], a.free[1..], a.holders[p := {r}])
}

lemma AcquireKeepsRules(a: Arena, r: Req)
  requires Rules(a) && |a.free| > 0
  ensures Rules(Acquire(a, r))
{
  var p := a.free[0];
  assert p !in a.free[1..] by {
    forall i | 0 <= i < |a.free| - 1
      ensures a.free[1..][i] != p
    {
      assert a.free[i + 1] != a.free[0];
    }
  }
}

// ---- retain: request r shares page p, which another request holds ----------

function Share(a: Arena, r: Req, p: int): Arena
  requires Rules(a) && 0 <= p < |a.owners| && a.holders[p] != {} && r !in a.holders[p]
{
  Arena(a.owners[p := a.owners[p] + 1], a.free, a.holders[p := a.holders[p] + {r}])
}

lemma ShareKeepsRules(a: Arena, r: Req, p: int)
  requires Rules(a) && 0 <= p < |a.owners| && a.holders[p] != {} && r !in a.holders[p]
  ensures Rules(Share(a, r, p))
{}

// ---- release: request r lets go of page p; the page is freed at 0 owners ----

function Release(a: Arena, r: Req, p: int): Arena
  requires Rules(a) && 0 <= p < |a.owners| && r in a.holders[p]
{
  var owners := a.owners[p := a.owners[p] - 1];
  var free := if owners[p] == 0 then a.free + [p] else a.free;  // arena.py: == 0
  Arena(owners, free, a.holders[p := a.holders[p] - {r}])
}

lemma ReleaseKeepsRules(a: Arena, r: Req, p: int)
  requires Rules(a) && 0 <= p < |a.owners| && r in a.holders[p]
  ensures Rules(Release(a, r, p))
{
  assert |a.holders[p] - {r}| == |a.holders[p]| - 1;
}
