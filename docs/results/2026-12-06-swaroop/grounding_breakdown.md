# E7 grounding breakdown (aggregates only)

What every ungrounded value (an extracted value not found in the note) actually is. Produced by Celine's
`scripts/grounding_analysis.py` / `src/medext/eval/grounding_analysis.py` (code at commit `bae0d90`), run by Swaroop on
2026-12-06 over the **81 final test runs**: E1 + E2 (6 local models, Q4_K_M, zero/few-shot x single/two-stage), E3 (rules),
E5 (GPT-6 Luna). Excluded: superseded default-tag Llama 3.2 3B runs (D25), `__limit3` runs, dev runs. Ungrounded rates
match `make_tables.py` (`docs/results/2026-12-05-sebastian/`, `docs/results/2026-12-06-swaroop/`).

Aggregate counts only (D22). The per-value list is written to `data/processed/grounding/ungrounded_values.csv`
(gitignored) and is never committed.

## Categories
- `reworded`: same meaning as a gold value under relaxed matching (harmless; scored correct).
- `near_miss`: present in the note, but not on word boundaries (harmless).
- `placeholder`: text such as "not stated" instead of an empty list.
- `wrong_field`: a value that belongs to another field.
- `schema_example`: an exact copy of an example value from the schema's field descriptions.
- `unsupported_route_frequency`: a route or frequency the note does not state.
- `unsupported_dose_drug`: a dose or drug name the note does not support.
- `gold_quirk`: the gold value itself is not in the note.
- `borrowed` (separate count): grounded-but-wrong attribute values that belong to another drug in the same note.

## Headline setting: few-shot single-stage (rules: its only setting), share of each system's ungrounded values

| System | n ungrounded | reworded | near_miss | placeholder | wrong_field | schema_example | unsupported_route_frequency | unsupported_dose_drug | gold_quirk |
|---|---|---|---|---|---|---|---|---|---|
| Rules | 12 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% |
| Llama 3.2 1B | 554 | 5.8% | 3.6% | 0.2% | 0.5% | 2.5% | 71.1% | 16.2% | 0.0% |
| Qwen2.5 1.5B | 452 | 5.5% | 1.8% | 4.2% | 7.1% | 16.6% | 57.5% | 7.3% | 0.0% |
| Qwen2.5 3B | 23 | 4.3% | 13.0% | 0.0% | 17.4% | 0.0% | 30.4% | 34.8% | 0.0% |
| Llama 3.2 3B | 118 | 14.4% | 3.4% | 5.1% | 1.7% | 5.9% | 47.5% | 22.0% | 0.0% |
| Phi-3.5-mini | 551 | 2.7% | 2.2% | 10.3% | 3.3% | 10.0% | 63.5% | 8.0% | 0.0% |
| Llama 3.1 8B | 39 | 17.9% | 10.3% | 0.0% | 5.1% | 2.6% | 41.0% | 23.1% | 0.0% |
| GPT-6 Luna | 5 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 80.0% | 20.0% | 0.0% |

## Two-stage runs: placeholders ("not stated" etc.)

| Model | two-stage ungrounded | placeholders |
|---|---|---|
| Llama 3.2 1B | 3780 | 710 (18.8%) |
| Qwen2.5 1.5B | 1157 | 394 (34.1%) |
| Qwen2.5 3B | 1094 | 95 (8.7%) |
| Llama 3.2 3B | 1073 | 609 (56.8%) |
| Phi-3.5-mini | 1728 | 75 (4.3%) |
| Llama 3.1 8B | 323 | 14 (4.3%) |

## Most frequent schema-example copies (all runs)

| Value | count |
|---|---|
| `iv` | 390 |
| `p.o.` | 272 |
| `b.i.d.` | 117 |
| `po` | 84 |
| `every 6 hours p.r.n.` | 62 |
| `500 mg` | 48 |
| `i.v.` | 44 |
| `300 mg 2 tablets` | 14 |

## Key findings
1. Only ~7% of ungrounded values are harmless (rewordings 4.6-5.7%, near misses ~2%), so the ungrounded rate is a fair
   measure of hallucination for most models (exceptions: Llama 3.1 8B and Llama 3.2 3B have 14-18% rewordings).
2. Unstated routes/frequencies are the largest category (51% single-stage, 49% two-stage).
3. Small models copy example values from the schema field descriptions (19% of single-stage ungrounded values).
4. Two-stage raises ungrounded output mainly through placeholders copied from the free-text step (21% vs 6%).
5. Rules on MTSamples: 49 of 71 grounded-but-wrong attribute values belong to another drug in the same note.

## Full script output (all 81 runs)

```
run                                                  values halluc  quirk reword   near placeh wrongf schema uns_rf uns_dd  borrowed
E1__llama3.1-8b-instruct-q4_K_M__zero_shot__single_s    683   3.7%      0      1      0     15      0      5      3      1    6/80  
E1__llama3.1-8b-instruct-q4_K_M__zero_shot__single_s    607   3.5%      0      0      1     13      0      2      3      2    0/0   
E1__llama3.1-8b-instruct-q4_K_M__zero_shot__single_s    981   7.6%      0      2      0     52      4      0     13      4   10/129 
E1__llama3.1-8b-instruct-q4_K_M__zero_shot__two_stag    647   4.2%      0      3      0      2      2      0     14      6    1/60  
E1__llama3.1-8b-instruct-q4_K_M__zero_shot__two_stag    630   8.6%      0      0      2      2     14      0     19     17    0/0   
E1__llama3.1-8b-instruct-q4_K_M__zero_shot__two_stag    981   9.3%      0      8      3      7     12      0     44     17    7/171 
E1__llama3.2-1b-instruct-q4_K_M__zero_shot__single_s    913  17.3%      0     10      3      1     17     30     79     18    9/214 
E1__llama3.2-1b-instruct-q4_K_M__zero_shot__single_s    758  20.1%      1      0      5      4     29     34     58     21    0/0   
E1__llama3.2-1b-instruct-q4_K_M__zero_shot__single_s    967  24.3%      0     17      6     17     38     47     70     40   11/133 
E1__llama3.2-1b-instruct-q4_K_M__zero_shot__two_stag   1157  52.5%      0     59      3     72     43     16    291    124   10/116 
E1__llama3.2-1b-instruct-q4_K_M__zero_shot__two_stag   1222  58.8%      0      0      6     65     60     43    415    130    0/0   
E1__llama3.2-1b-instruct-q4_K_M__zero_shot__two_stag   1739  56.9%      0     44     32    181     73     47    408    205   29/168 
E1__llama3.2-3b-instruct-q4_K_M__zero_shot__single_s    745   9.0%      0      3      0      3      3     16     34      8   10/119 
E1__llama3.2-3b-instruct-q4_K_M__zero_shot__single_s    717  13.5%      0      0      2      3      2     40     39     11    0/0   
E1__llama3.2-3b-instruct-q4_K_M__zero_shot__single_s   1075  15.5%      1      4      6      9      6     21    112      8   23/223 
E1__llama3.2-3b-instruct-q4_K_M__zero_shot__two_stag    732  19.1%      0     11      1     86      5      3     22     12   12/86  
E1__llama3.2-3b-instruct-q4_K_M__zero_shot__two_stag    737  22.8%      0      0      1     78     13     10     36     30    0/0   
E1__llama3.2-3b-instruct-q4_K_M__zero_shot__two_stag   1071  26.0%      0     13      2    155     17      5     67     19   24/200 
E1__phi3.5-3.8b-mini-instruct-q4_K_M__zero_shot__sin    685   6.1%      0      3      0      6      1     11     17      4    4/93  
E1__phi3.5-3.8b-mini-instruct-q4_K_M__zero_shot__sin    641  11.7%      0      0      1      5      6     12     45      6    0/0   
E1__phi3.5-3.8b-mini-instruct-q4_K_M__zero_shot__sin    828  11.0%      0      1      2      3      9     21     39     16   10/91  
E1__phi3.5-3.8b-mini-instruct-q4_K_M__zero_shot__two    759  25.2%      0     11      2      0     15      0    143     20    5/87  
E1__phi3.5-3.8b-mini-instruct-q4_K_M__zero_shot__two    822  44.0%      0      0      2      8     36      9    246     61    0/0   
E1__phi3.5-3.8b-mini-instruct-q4_K_M__zero_shot__two    995  40.5%      0     44     10      5     20      4    263     57   10/71  
E1__qwen2.5-1.5b-instruct-q4_K_M__zero_shot__single_    670  16.3%      0      2      0      0      0     76     24      7   21/140 
E1__qwen2.5-1.5b-instruct-q4_K_M__zero_shot__single_    593  21.9%      0      0      0      0      4     89     25     12    0/0   
E1__qwen2.5-1.5b-instruct-q4_K_M__zero_shot__single_    853  25.0%      0     14      0      0     15    108     62     14   25/155 
E1__qwen2.5-1.5b-instruct-q4_K_M__zero_shot__two_sta    619  39.1%      0     44      3     65     11      7    108      4    5/70  
E1__qwen2.5-1.5b-instruct-q4_K_M__zero_shot__two_sta    520  40.4%      0      0      1     79     16      2    108      4    0/0   
E1__qwen2.5-1.5b-instruct-q4_K_M__zero_shot__two_sta    572  38.1%      0     19      6     50     10      3    129      1   11/88  
E1__qwen2.5-3b-instruct-q4_K_M__zero_shot__single_st    650   8.9%      0      2      0      0      0      8     40      8    4/86  
E1__qwen2.5-3b-instruct-q4_K_M__zero_shot__single_st    656  20.3%      0      0      3      8     10     14     84     14    0/0   
E1__qwen2.5-3b-instruct-q4_K_M__zero_shot__single_st    750  12.5%      0     13      1      0      3      9     56     12    8/93  
E1__qwen2.5-3b-instruct-q4_K_M__zero_shot__two_stage    719  26.4%      0     12      0     12      3      9    146      8    4/56  
E1__qwen2.5-3b-instruct-q4_K_M__zero_shot__two_stage    764  36.3%      0      0      3      7     13     36    202     16    0/0   
E1__qwen2.5-3b-instruct-q4_K_M__zero_shot__two_stage    979  36.3%      0     37     14     24      5     49    204     22   10/88  
E2__llama3.1-8b-instruct-q4_K_M__few_shot__single_st    631   0.8%      0      1      0      0      0      1      2      1    9/51  
E2__llama3.1-8b-instruct-q4_K_M__few_shot__single_st    561   2.7%      0      0      2      0      0      0     10      3    0/0   
E2__llama3.1-8b-instruct-q4_K_M__few_shot__single_st    847   2.2%      0      6      2      0      2      0      4      5   11/64  
E2__llama3.1-8b-instruct-q4_K_M__few_shot__two_stage    655   6.0%      0      6      1      1      3      3     16      9    7/53  
E2__llama3.1-8b-instruct-q4_K_M__few_shot__two_stage    589   5.3%      0      0      3      0      0      3     11     14    0/0   
E2__llama3.1-8b-instruct-q4_K_M__few_shot__two_stage    914   8.9%      1     10      6      2      3      0     33     26   14/94  
E2__llama3.2-1b-instruct-q4_K_M__few_shot__single_st    691  19.4%      0     21      4      0      1      6     88     14   12/92  
E2__llama3.2-1b-instruct-q4_K_M__few_shot__single_st    661  24.5%      0      0      1      0      1      5    134     21    0/0   
E2__llama3.2-1b-instruct-q4_K_M__few_shot__single_st    941  27.4%      0     11     15      1      1      3    172     55   16/103 
E2__llama3.2-1b-instruct-q4_K_M__few_shot__two_stage   1005  37.2%      0     23      0    128      9     13    158     43   18/135 
E2__llama3.2-1b-instruct-q4_K_M__few_shot__two_stage   1047  44.5%      0      0      4    110     11     20    265     56    0/0   
E2__llama3.2-1b-instruct-q4_K_M__few_shot__two_stage   1407  44.3%      0     33     26    154      9     14    313     74   47/212 
E2__llama3.2-3b-instruct-q4_K_M__few_shot__single_st    670   5.2%      0      9      1      2      0      4     15      4    9/59  
E2__llama3.2-3b-instruct-q4_K_M__few_shot__single_st    612   7.2%      0      0      2      0      0      3     24     15    0/0   
E2__llama3.2-3b-instruct-q4_K_M__few_shot__single_st    773   5.0%      0      8      1      4      2      0     17      7    6/117 
E2__llama3.2-3b-instruct-q4_K_M__few_shot__two_stage    743  20.5%      0     22      2     91      2      1      9     25   13/64  
E2__llama3.2-3b-instruct-q4_K_M__few_shot__two_stage    646  19.2%      0      0      0     57     14     11     24     18    0/0   
E2__llama3.2-3b-instruct-q4_K_M__few_shot__two_stage    872  24.2%      0     13      3    142      3      1     34     15   11/82  
E2__phi3.5-3.8b-mini-instruct-q4_K_M__few_shot__sing    755  19.3%      0      5      0     19      4     16     93      9    6/84  
E2__phi3.5-3.8b-mini-instruct-q4_K_M__few_shot__sing    791  27.9%      0      0      1     24      7     32    143     14    0/0   
E2__phi3.5-3.8b-mini-instruct-q4_K_M__few_shot__sing    890  20.7%      0     10     11     14      7      7    114     21   18/114 
E2__phi3.5-3.8b-mini-instruct-q4_K_M__few_shot__two_    752  21.9%      0      9      2     11      1      2    117     23    5/74  
E2__phi3.5-3.8b-mini-instruct-q4_K_M__few_shot__two_    777  34.2%      0      0      2     21      9      3    191     40    0/0   
E2__phi3.5-3.8b-mini-instruct-q4_K_M__few_shot__two_    968  35.2%      0     30     16     30      3      9    212     41   16/108 
E2__qwen2.5-1.5b-instruct-q4_K_M__few_shot__single_s    660  16.5%      0      9      2      0     10     23     64      1    6/99  
E2__qwen2.5-1.5b-instruct-q4_K_M__few_shot__single_s    670  23.0%      0      0      3     19     11     32     81      8    0/0   
E2__qwen2.5-1.5b-instruct-q4_K_M__few_shot__single_s    729  25.9%      0     16      3      0     11     20    115     24   19/160 
E2__qwen2.5-1.5b-instruct-q4_K_M__few_shot__two_stag    662  16.3%      0     10      3     46      4      2     39      4    8/75  
E2__qwen2.5-1.5b-instruct-q4_K_M__few_shot__two_stag    589  17.0%      0      0      1     58      4      0     32      5    0/0   
E2__qwen2.5-1.5b-instruct-q4_K_M__few_shot__two_stag    748  37.3%      0     24      5     96      1      0     84     69   10/93  
E2__qwen2.5-3b-instruct-q4_K_M__few_shot__single_sta    554   0.7%      0      0      0      0      0      0      1      3    0/61  
E2__qwen2.5-3b-instruct-q4_K_M__few_shot__single_sta    510   2.5%      0      0      3      0      3      0      4      3    0/0   
E2__qwen2.5-3b-instruct-q4_K_M__few_shot__single_sta    628   1.0%      0      1      0      0      1      0      2      2    1/86  
E2__qwen2.5-3b-instruct-q4_K_M__few_shot__two_stage_    565  10.6%      0     21      1      1      3      2     29      3    3/56  
E2__qwen2.5-3b-instruct-q4_K_M__few_shot__two_stage_    500  18.4%      0      0      2     18     12      7     41     12    0/0   
E2__qwen2.5-3b-instruct-q4_K_M__few_shot__two_stage_    664  18.1%      0     13      7     33      9     12     45      1    4/85  
E3__rules__na__na__casi_attr__test                      413   2.4%      0      0      0      0      0      0     10      0    3/16  
E3__rules__na__na__casi_status__test                    402   0.5%      0      0      0      0      0      0      2      0    0/0   
E3__rules__na__na__mtsamples__test                      681   0.0%      0      0      0      0      0      0      0      0   49/71  
E5__gpt-6-luna__few_shot__single_stage__casi_attr__t    632   0.0%      0      0      0      0      0      0      0      0    1/31  
E5__gpt-6-luna__few_shot__single_stage__casi_status_    593   0.2%      0      0      0      0      0      0      1      0    0/0   
E5__gpt-6-luna__few_shot__single_stage__mtsamples__t    985   0.4%      0      0      0      0      0      0      3      1    2/69  
E5__gpt-6-luna__zero_shot__single_stage__casi_attr__    639   0.0%      0      0      0      0      0      0      0      0    0/30  
E5__gpt-6-luna__zero_shot__single_stage__casi_status    600   0.0%      0      0      0      0      0      0      0      0    0/0   
E5__gpt-6-luna__zero_shot__single_stage__mtsamples__    990   0.1%      1      0      0      0      0      0      0      0    2/61  

Share of ungrounded values by category, per stage:
category                                        single_stage      two_stage
gold_quirk                          0 ( 0.0%)      3 ( 0.1%)      1 ( 0.0%)
reworded                            0 ( 0.0%)    169 ( 4.6%)    519 ( 5.7%)
near_miss                           0 ( 0.0%)     81 ( 2.2%)    175 ( 1.9%)
placeholder                         0 ( 0.0%)    222 ( 6.0%)   1897 (20.7%)
wrong_field                         0 ( 0.0%)    208 ( 5.6%)    468 ( 5.1%)
schema_example                      0 ( 0.0%)    695 (18.9%)    346 ( 3.8%)
unsupported_route_frequency       12 (100.0%)   1890 (51.3%)   4518 (49.4%)
unsupported_dose_drug               0 ( 0.0%)    417 (11.3%)   1231 (13.4%)
total ungrounded                           12           3685           9155

halluc = ungrounded / all values. Column codes: quirk=gold_quirk, reword=reworded, near=near_miss, placeh=placeholder, wrongf=wrong_field, schema=schema_example, uns_rf=unsupported_route_frequency, uns_dd=unsupported_dose_drug.
borrowed = grounded-but-wrong values that belong to another drug in the same note, out of all
grounded-but-wrong attribute values. Schema examples found: 7

```
