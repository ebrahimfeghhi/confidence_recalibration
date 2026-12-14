# Why 29 SAbDab2 interfaces lost most native contacts in the 768-token crop

All 29 interfaces changed **one antigen chain** between the fixed reference-to-input mapping used to choose the crop and the saved, pose-specific chain assignment used for DockQ. The same 768-token crop contained **all** representable native contacts for each interface in the original antigen slots. When those contacts were projected into the sequence-equivalent antigen copy assigned to the pose, the crop contained **less than half** for every supervised pose. The canonical-slot calculation changes where we look for the contacts while keeping the crop and contact list fixed. The saved OpenStructure assignments remain the supervision labels.

## Size and placement

The 29 interfaces belong to **15 references and 10 distinct model inputs**. Those inputs were larger than the other cropped inputs at the median, with **1,362 vs 1,010 tokens**. Each affected input lost **394–882 tokens** at the 768-token cap. The smallest affected input had 1,162 tokens.

| Cropped model inputs | Count | Minimum tokens | Median tokens | Maximum tokens |
| --- | ---: | ---: | ---: | ---: |
| At least one affected interface | 10 | 1,162 | 1,362 | 1,650 |
| Other cropped inputs | 319 | 769 | 1,010 | 1,783 |

| Full input tokens | Inputs with an affected interface | All cropped inputs |
| --- | ---: | ---: |
| 769–1,000 | 0 | 152 |
| 1,001–1,200 | 2 | 72 |
| 1,201–1,400 | 7 | 53 |
| 1,401–1,600 | 0 | 32 |
| 1,601–2,000 | 1 | 20 |

The selected crop anchors shared **neither** saved model chain in 15 interfaces, **one** chain in 13, and **both** in one. Across the 29 interfaces, the median interface-level distance from the crop anchors’ midpoint to the native contact midpoints was **13.0 Å**. The physical contact location and the model slots can give different pictures. For example, the `3ejz` B–F crop was close to the native contacts in the reference, with a median distance of **2.5 Å**. It kept **6/6** contacts in the original model slots D–B and **1/6** in the saved slots C–B.

## Can an alternate center rescue the interface at 768 tokens?

- **16 of 29** reached at least 90% retention with an alternate center permitted by the original crop rule. Fourteen reached 100%. For example, `8yvl` C–F kept **4/26** contacts with the original center and **26/26** with a different permitted center at the same cap.
- **13 of 29** retained zero contacts at 768 tokens under every permitted center. Eleven came from `5t5n` and two from `9o4n`, representing two distinct model inputs. Even with the best permitted center, these interfaces required **882–1,243 tokens** to retain at least half of their contacts. For example, `5t5n` A–G retained **0/26** at 768 with every permitted center and needed **1,181 tokens** to recover half under the best one.
- Keeping the original center and varying the cap, the median minimum cap was **982 tokens** for half the contacts and **996 tokens** for 90%. The affected interfaces involved **2–44 distinct contact endpoint tokens** each. The larger required caps come from the rule’s spatial ranking, which also admits surrounding tokens.
- For **9 of 15 references**, one permitted center kept at least 90% of the contacts for **every affected interface on that reference** at once. The per-interface best centers in the table below are chosen separately.

## Per-interface evidence

The crop anchor lists the two model tokens selected in the original epoch-1 crop. Chain pairs are shown in reference, canonical-model, and saved-model order. Percentages use native contacts representable in the uncropped input.

| Reference | Ref. pair | Canonical → saved model pair | Full tokens (removed) | Original crop anchor | Retained | Best at 768 | Min. cap for half, original / best center |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| `pdb_00008yvl_L_F` | C–F | C–B → D–B | 1,162 (394) | `B:30 + C:340` | 4/26 | 26/26 | 899 / 491 |
| `pdb_00008yvl_L_F` | C–L | C–A → D–A | 1,162 (394) | `B:30 + C:340` | 5/44 | 44/44 | 866 / 308 |
| `pdb_00009o4n_G_K` | J–K | D–A → C–A | 1,193 (425) | `A:109 + D:255` | 8/50 | 48/50 | 865 / 456 |
| `pdb_00009o4n_G_K` | J–L | D–B → C–B | 1,193 (425) | `A:109 + D:255` | 0/8 | 0/8 | 988 / 882 |
| `pdb_00009o4n_H_L` | A–B | C–A → D–A | 1,193 (425) | `A:28 + C:350` | 5/50 | 48/50 | 874 / 456 |
| `pdb_00009o4n_H_L` | A–C | C–B → D–B | 1,193 (425) | `A:28 + C:350` | 0/8 | 0/8 | 982 / 882 |
| `pdb_00002hlf_E_F` | B–F | D–B → C–B | 1,320 (552) | `A:101 + D:232` | 1/6 | 6/6 | 891 / 549 |
| `pdb_00001ott_E_F` | B–F | D–B → C–B | 1,362 (594) | `A:58 + D:380` | 1/6 | 6/6 | 858 / 546 |
| `pdb_00001otu_E_F` | B–F | D–B → C–B | 1,362 (594) | `A:58 + D:380` | 1/6 | 6/6 | 853 / 535 |
| `pdb_00002fed_E_F` | B–F | D–B → C–B | 1,362 (594) | `A:101 + C:235` | 3/7 | 7/7 | 776 / 560 |
| `pdb_00002h2s_E_F` | B–F | D–B → C–B | 1,362 (594) | `A:56 + D:385` | 1/7 | 7/7 | 776 / 583 |
| `pdb_00002exw_C_D` | A–D | C–B → D–B | 1,378 (610) | `A:104 + C:381` | 1/6 | 6/6 | 920 / 597 |
| `pdb_00002htk_C_D` | A–C | C–A → D–A | 1,378 (610) | `A:102 + C:249` | 11/25 | 25/25 | 785 / 403 |
| `pdb_00002htk_C_D` | A–D | C–B → D–B | 1,378 (610) | `A:102 + C:249` | 0/6 | 6/6 | 944 / 584 |
| `pdb_00003ejz_E_F` | B–F | D–B → C–B | 1,378 (610) | `B:93 + D:381` | 1/6 | 6/6 | 881 / 587 |
| `pdb_00005t5n_G_F` | A–F | C–B → D–B | 1,650 (882) | `B:91 + E:348` | 0/2 | 0/2 | 1154 / 1009 |
| `pdb_00005t5n_G_F` | A–G | C–A → D–A | 1,650 (882) | `B:91 + E:348` | 0/26 | 0/26 | 1284 / 1181 |
| `pdb_00005t5n_G_F` | D–G | D–A → C–A | 1,650 (882) | `B:91 + E:348` | 0/3 | 0/3 | 1151 / 974 |
| `pdb_00005t5n_K_J` | A–K | C–A → E–A | 1,650 (882) | `A:35 + D:348` | 0/6 | 0/6 | 1154 / 977 |
| `pdb_00005t5n_K_J` | C–J | E–B → C–B | 1,650 (882) | `A:35 + D:348` | 0/1 | 0/1 | 1295 / 1241 |
| `pdb_00005t5n_K_J` | C–K | E–A → C–A | 1,650 (882) | `A:35 + D:348` | 0/27 | 0/27 | 1284 / 1236 |
| `pdb_00005t5n_M_L` | B–M | C–A → D–A | 1,650 (882) | `A:75 + C:366` | 0/6 | 6/6 | 868 / 261 |
| `pdb_00005t5n_M_L` | C–L | D–B → E–B | 1,650 (882) | `A:75 + C:366` | 0/17 | 17/17 | 1221 / 584 |
| `pdb_00005t5n_M_L` | C–M | D–A → E–A | 1,650 (882) | `A:75 + C:366` | 0/11 | 11/11 | 1185 / 553 |
| `pdb_00005t5n_M_L` | D–L | E–B → C–B | 1,650 (882) | `A:75 + C:366` | 0/1 | 0/1 | 1262 / 1243 |
| `pdb_00005t5n_M_L` | D–M | E–A → C–A | 1,650 (882) | `A:75 + C:366` | 0/28 | 0/28 | 1260 / 1236 |
| `pdb_00005t5n_O_N` | C–O | C–A → E–A | 1,650 (882) | `B:92 + D:351` | 0/6 | 0/6 | 1078 / 977 |
| `pdb_00005t5n_O_N` | E–N | E–B → C–B | 1,650 (882) | `B:92 + D:351` | 0/1 | 0/1 | 1294 / 1184 |
| `pdb_00005t5n_O_N` | E–O | E–A → C–A | 1,650 (882) | `B:92 + D:351` | 0/27 | 0/27 | 1285 / 1182 |

## Method and data

1. Select the 29 epoch-1 Train reference interfaces whose supervised poses all retained less than 50% of their representable native contacts after cropping. Each of the 29 had a single saved chain assignment across its supervised poses.
2. Use OpenStructure’s cleaned references and interchain heavy-atom contacts within 5 Å. Align native contact endpoints to uncropped model tokens and use the frozen score files’ pose-specific assignments. Count a contact when both endpoint tokens survive. [OpenStructure DockQ](https://openstructure.org/docs/2.12/mol/alg/dockq/)
3. Replay the epoch-1 crop using the original reference coordinates and seed. The crop picks a resolved antibody token among those within 10 Å of an antigen token, pairs it with its closest antigen token, and keeps the 768 tokens closest to either anchor. Verify the exact crop token set and recovered contact counts against the original audit. The midpoint distance uses native residue Cα positions, with the residue atom centroid when Cα is absent.
4. Enumerate every antibody token eligible under that same 10 Å rule with its nearest antigen partner. Replay the same distance ordering for each candidate, keeping the saved pose chain assignment fixed. The counterfactuals measure geometric contact coverage for these references.
5. Count distinct model inputs in the size comparison. An input can supply several references and interfaces.

- [Interface details CSV](interface-details.csv) includes both model assignments, original and best anchors, contact distances, residue counts, and minimum crop caps for 50% and 90% retention.
- [Cropped input sizes CSV](cropped-input-sizes.csv) includes all 329 distinct cropped inputs and flags those contributing affected interfaces.
