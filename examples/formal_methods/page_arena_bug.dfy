// The planted bug from check_arena.py (release frees a page at 1 owner
// instead of 0), given to Dafny. Dafny must refuse this proof.
//
// Run: dafny verify examples/formal_methods/page_arena_bug.dfy   (fails)

include "page_arena.dfy"

function BuggyRelease(a: Arena, r: Req, p: int): Arena
  requires Rules(a) && 0 <= p < |a.owners| && r in a.holders[p]
{
  var owners := a.owners[p := a.owners[p] - 1];
  var free := if owners[p] <= 1 then a.free + [p] else a.free;  // the bug: <= 1
  Arena(owners, free, a.holders[p := a.holders[p] - {r}])
}

lemma BuggyReleaseKeepsRules(a: Arena, r: Req, p: int)
  requires Rules(a) && 0 <= p < |a.owners| && r in a.holders[p]
  ensures Rules(BuggyRelease(a, r, p))
{
  assert |a.holders[p] - {r}| == |a.holders[p]| - 1;
}
