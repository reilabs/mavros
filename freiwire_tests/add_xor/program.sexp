; Printed by Freigen a4b0665: freiwire/Freiwire/Circuit/Examples/Int.lean, liftedAddXor
(program
  (main constraint (v0 (prod (wint 32) (wint 32))) (wint 32)
    (let v1 (wint 32) (fst v0))
    (let v2 (wint 33) (op (bvCast 32 33) v1))
    (let v3 (wint 32) (snd v0))
    (let v4 (wint 33) (op (bvCast 32 33) v3))
    (let v5 (prod (wint 33) (wint 33)) (pair v2 v4))
    (let v6 (wint 33) (op (uAdd 33) v5))
    (let v7 (wint 32) (op (bvCast 33 32) v6))
    (let v8 (wint 32) (fst v0))
    (let v9 (prod (wint 32) (wint 32)) (pair v8 v7))
    (let v10 (wint 32) (op (bvXor 32) v9))
    (ret v10)))
