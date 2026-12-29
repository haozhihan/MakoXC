# Design notes: what differs from the paper

**Cells**

- *Pack first, then align.* The paper cuts tiles from the global orbital order. Here every 128 neighbouring grid points collect their significant orbitals, and the packed result is cut into 128×32 cells. For (H₂O)₆₀ with def2-TZVP, global 32×32 tiles do 11–41 times the necessary multiplications, packed cells about 1.2 times.
- *128 points per row.* Rows of 256 points reach more orbitals. They were 1–4% slower with def2-SVP and def2-TZVP, and between 3% slower and 1% faster with def2-QZVP.
- *Orbitals sorted by magnitude* within a row, so that whole cells can be skipped. This saves a factor of 1.5–2.2 in matrix multiplication.
- *No sparse cells.* After packing, almost no cell is nearly empty.

**Screening**

- The test for a shell pair is a strict upper bound, max<sub>x</sub> E<sub>a</sub>(x)·E<sub>b</sub>(R−x) with monotonic envelopes E. A host program can pass its own list of pairs instead.

**Kernels**

- Matrix products use the FP64 Tensor Cores (`mma.sync.m8n8k4.f64`).
- *GGAs are not folded.* One full product Φ₀D, followed by dot products with Φ₀ and ∇Φ, takes half the work of folding. LDA and the τ term are folded.
- *GGAs do not store ∇Φ.* It is rebuilt on the chip from Φ and the radial parts, in double precision. Orbital evaluation is 2.5–3 times faster and the buffer a third of the size. Meta-GGAs store ∇Φ.
- *No bank conflicts.* Rows in shared memory are staggered so that a Tensor Core tile is read in 2 cycles instead of 4.
- *Potential:* two neighbouring rows are written back together, and results are rearranged so that each atomic instruction fills a whole 32-byte sector.
- *Density:* the density matrix is stored as one square array if at least half of its tiles are active, otherwise as a list of tiles. Threads wait for each other only where they need a result.

**Functionals that couple grid points (Skala)**

- The density of the whole grid is computed first, passed to the functional once in the order of the host program, and the potential is built afterwards.
- Points of zero weight are kept (`keep_all_points = 1`), because the network was trained with them.
- The derivatives returned by the functional already contain the quadrature weights.
