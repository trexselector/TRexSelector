# Test data

The unit tests find this folder through the compile definition `TREX_TEST_DATA_DIR`, which
`cpp/tests/CMakeLists.txt` sets for every test. The files stay byte for byte as written, because they stand
for files that users already hold.

## enet_quartet

Archives of the terminating elastic net (T-ENET) solver `TSolverENET`, saved at $T = 2$ with the library of
commit `2dcd4745`. The harness test `WriteLegacyFixture` of `test_tsolvers/ad/test_tsolvers_enet_quartet.cpp` wrote
them and came into the repository later. The archives are frozen, and that test does not regenerate them. Commit
`2dcd4745` and the released versions store the $\lambda$ path of T-ENET with $k + 1$ values, the $k$ knots followed by
the current $\lambda_1$. The solver keeps this layout on file and splits it after a load. The test
`LegacyTENETArchives` loads each archive, checks its knots and $\alpha$ against `expected_values.txt` and saves it
back to the same bytes. It then continues the archive to $T = 4$ and compares the result with the values that commit
`2dcd4745` reached. The comparison is to the bit on a platform whose products $X^\top y$ and $D^\top y$ agree with
those of the machine that wrote the archives, an Apple silicon Mac with Accelerate.

A file holds the state of the tie breaker as text in the form of the C++ standard library that wrote it. libstdc++
(GNU compilers: Linux, and R on Windows) writes the 624 words of the state and its position, while libc++ (Clang:
macOS) and the library of Microsoft Visual C++ (Python on Windows) write the 624 words alone. A file of the other
form is refused on load, so R and Python on Windows cannot exchange a file. libc++ wrote these archives. The tests
therefore load a copy whose text has the form of the local standard library. Under libstdc++ the copy appends the
position 624 to the 624 numbers of libc++, which gives the same state. The byte comparison leaves this text out and
covers it only under libc++.

The same run wrote eight archives of the solvers by row augmentation, `TSolverENETAug` for the elastic net and
`TSolverIENETAug` for the informed elastic net, in cases A and B at $\lambda_2$ of 0 and 0.1. They hold the released
layout, which has no format marker and no statistics of the standardization. At $\lambda_2 = 0$ the inner solver
holds the column statistics, because it preprocessed the copies of the data in place. At $\lambda_2 > 0$ the wrapper
added the intercept to the degrees of freedom (DoF) of its inner solver. Three more archives of this layout on the
high-dimensional data of the harness come from the library before the change of the route. That library also
continued the eight archives of the run and the high-dimensional one of `TSolverENETAug` to $T = 4$, and the values
of these continuations are recorded. A load migrates such a file. At $\lambda_2 = 0$ the
statistics and the centered response move to the wrapper. At $\lambda_2 > 0$ the inner solver counts the intercept
itself, which gives `TSolverIENETAug` the row bound $n - 1 + M$ with $M$ groups, while the bound of `TSolverENETAug`
stays $p + L$. The test `LegacyWrapperArchives` of `test_tsolvers/ad/test_tsolvers_enet_quartet.cpp` checks
the getters at the save and the continuation. The wrappers report the residual sum of squares (RSS) and $R^2$ of
the data rows and keep neither in the file, so at $\lambda_2 > 0$ the test expects the recorded RSS of the inner
solver less the penalty rows of the coefficients at the save. The tests of
`test_tsolvers/ad/test_tsolvers_serialization.cpp` load the two archives of case B at $\lambda_2 = 0$ into a solver
that was built and has run.

* `TENET_<case>_L2_<y>_l2_<lambda2>_T2.bin` holds case A (pre-normalized data, the flags of the selectors) or
  case B (raw data, the default flags), with y centered (`c`) or uncentered (`u`) and $\lambda_2$ of 0 or 0.1.
* `TENETAug_<case>_L2_<y>_l2_<lambda2>_T2.bin` and `TIENETAug_<case>_L2_<y>_l2_<lambda2>_T2.bin` hold the two
  solvers by row augmentation in the same cases.
* `TENETAug_A_hd_L2_c_l2_0.1_T2.bin`, `TIENETAug_A_hd_L2_c_l2_0.1_T2.bin` and `TIENETAug_B_hd_L2_u_l2_0.1_T2.bin`
  hold them on the data with $n = 30$, $p = 20$ and $L = 40$, where the active set reaches the row bound.
* `expected_values.txt` lists the getters of each archive at the save, the recorded continuations to $T = 4$, and
  the products $X^\top y$ and $D^\top y$ of each case, with doubles to 17 significant digits.
