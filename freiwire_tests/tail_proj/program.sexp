; Printed by Freigen a4b0665: freiwire/Freiwire/Circuit/Examples/Int.lean, liftedTailProj
(program
  (main constraint (v0 (prod (wint 8) (wint 8))) (wint 8)
    (let v1 (wint 8) (fst v0))
    (let v2 (wint 8) (snd v0))
    (let v3 (prod (wint 8) (wint 8)) (pair v1 v2))
    (let v4 (wint 8) (op (bvXor 8) v3))
    (ret v4)))
