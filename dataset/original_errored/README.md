# Corrected small-size benchmark instances

Three workbooks in `dataset/20 lot_2 machine` of the original benchmark (Nguyen and Sheen, 2023) contained values that violate the problem assumptions and the instance settings in Table 7 of the manuscript. They were corrected, and all methods (MIP, DH, ALNS-RW and DRL-ALNS) were rerun on the corrected files with the original experimental settings. No other instance was changed and no policy was retrained.

The original workbooks are kept in this folder. The corrected workbooks replace them in `dataset/20 lot_2 machine` under the same file names.

| Instance | Problem in the original file | Correction |
|---|---|---|
| r1R1s2-8 | 13 of 20 lots (recipes 0 and 1) had processing time 0 and remaining lifetime 0 | Processing time set to 3 (recipe 0) and 5 (recipe 1); remaining lifetime set to R_i = 5 p_i (instance code R1) |
| r1R2s2-4 | One lot had size 0; three other lots had sizes below the s2 range U[15,50] | Lot sizes of the four lots set within U[15,50] |
| r1R2s2-7 | 7 of 20 lots (recipe 2) had processing time 0 and remaining lifetime 0 | Recipe 2 processing time set to 4; recipe 0 processing time revised from 1 to 6; remaining lifetime set to R_i = 10 p_i (instance code R2) |

After correction, every lot satisfies the Table 7 settings for its instance code, and each instance uses a single lifetime factor (alpha = 5 for R1, alpha = 10 for R2), as in all other small instances.

SHA-256 checksums:

| Instance | Original | Corrected |
|---|---|---|
| r1R1s2-8 | abb0b08198bfc389d537ae576f974c1d1fec524564d44b07fa3deb5d7b2d2407 | 91aa3853095856e765580e4a96c422266493bc75d3ba0dcddef1e3639ff2483e |
| r1R2s2-4 | 9342ce89aee0b30e2dd09a494f0115d2a3a876c41213ef0026d15f59c58a5c70 | 5c13198c09504b589d10a5f3296076ae3b5eec8ee0d62b1731da1992855b5be1 |
| r1R2s2-7 | 0dedf846a85773af12614b0096006887f46ae5466b19b4be07a6afce406fb32f | 4433458bf52d471a1bc7100574b26b128f25c96603784bb3f7b5679811e117e5 |

Results on the corrected instances (makespan):

| Instance | MIP (optimal) | DH | ALNS-RW | DRL-ALNS |
|---|---|---|---|---|
| r1R1s2-8 | 35 | 35 | 35 | 35 |
| r1R2s2-4 | 34 | 34 | 34 | 34 |
| r1R2s2-7 | 31 | 33 | 31 | 31 |

ALNS-RW and DRL-ALNS were rerun over the full `20 lot_2 machine` folder with the same checkpoint, seed and iteration budget as the reported experiments, so each instance keeps its original per-instance seed; the other 77 instances reproduced their earlier results exactly. The MIP uses the B = N formulation with valid inequalities (S1)-(S7); all three instances were solved to proven optimality.
