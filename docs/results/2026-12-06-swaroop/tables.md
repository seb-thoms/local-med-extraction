# Results

- generated_at: `2026-12-06T19:54:33+00:00`
- tables_git_commit: `a78789d8c3c8f75191d86789210efecf43c94f73`
- tables_git_dirty: `False`
- split: `test`
- experiments: `E3`
- datasets: `all`
- n_runs: `3`

Cells: F1 [95% bootstrap CI] (1000 resamples of examples, seed 6120). valid = valid-output rate; halluc. = ungrounded values / all extracted values (raw output); s/note = mean seconds per example without model load time. Drug F1 is the same in both modes (D15).

## Headline: relaxed match, grounding off

### casi_attr (test, n=100)

| Exp | System | Setting | drug F1 | dose F1 | route F1 | frequency F1 | micro F1 | valid | halluc. | s/note |
|---|---|---|---|---|---|---|---|---|---|---|
| E3 | rules (rules-v1) | — | 0.626 [0.561, 0.681] | 0.614 [0.507, 0.693] | 0.547 [0.403, 0.667] | 0.536 [0.437, 0.631] | 0.593 [0.530, 0.654] | 100.0% | 2.4% | 0.00 |

### casi_status (test, n=100)

| Exp | System | Setting | drug F1 | status F1 | micro F1 | valid | halluc. | s/note |
|---|---|---|---|---|---|---|---|---|
| E3 | rules (rules-v1) | — | 0.775 [0.736, 0.809] | 0.515 [0.463, 0.568] | 0.645 [0.606, 0.683] | 100.0% | 0.5% | 0.01 |

### mtsamples (test, n=96)

| Exp | System | Setting | drug F1 | dose F1 | route F1 | frequency F1 | status F1 | micro F1 | valid | halluc. | s/note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E3 | rules (rules-v1) | — | 0.688 [0.644, 0.723] | 0.534 [0.427, 0.616] | 0.372 [0.225, 0.489] | 0.712 [0.637, 0.780] | 0.613 [0.562, 0.664] | 0.623 [0.573, 0.661] | 100.0% | 0.0% | 0.02 |

## Exact match, grounding off

### casi_attr (test, n=100)

| Exp | System | Setting | drug F1 | dose F1 | route F1 | frequency F1 | micro F1 | valid | halluc. | s/note |
|---|---|---|---|---|---|---|---|---|---|---|
| E3 | rules (rules-v1) | — | 0.626 [0.561, 0.681] | 0.614 [0.507, 0.693] | 0.543 [0.400, 0.662] | 0.536 [0.437, 0.631] | 0.592 [0.529, 0.653] | 100.0% | 2.4% | 0.00 |

### casi_status (test, n=100)

| Exp | System | Setting | drug F1 | status F1 | micro F1 | valid | halluc. | s/note |
|---|---|---|---|---|---|---|---|---|
| E3 | rules (rules-v1) | — | 0.775 [0.736, 0.809] | 0.515 [0.463, 0.568] | 0.645 [0.606, 0.683] | 100.0% | 0.5% | 0.01 |

### mtsamples (test, n=96)

| Exp | System | Setting | drug F1 | dose F1 | route F1 | frequency F1 | status F1 | micro F1 | valid | halluc. | s/note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E3 | rules (rules-v1) | — | 0.688 [0.644, 0.723] | 0.534 [0.427, 0.616] | 0.372 [0.225, 0.489] | 0.707 [0.637, 0.769] | 0.613 [0.562, 0.664] | 0.622 [0.573, 0.659] | 100.0% | 0.0% | 0.02 |

## Relaxed match, grounding on (ungrounded values removed)

### casi_attr (test, n=100)

| Exp | System | Setting | drug F1 | dose F1 | route F1 | frequency F1 | micro F1 | valid | halluc. | s/note |
|---|---|---|---|---|---|---|---|---|---|---|
| E3 | rules (rules-v1) | — | 0.626 [0.561, 0.681] | 0.614 [0.507, 0.693] | 0.547 [0.403, 0.667] | 0.562 [0.466, 0.651] | 0.599 [0.534, 0.661] | 100.0% | 2.4% | 0.00 |

### casi_status (test, n=100)

| Exp | System | Setting | drug F1 | status F1 | micro F1 | valid | halluc. | s/note |
|---|---|---|---|---|---|---|---|---|
| E3 | rules (rules-v1) | — | 0.775 [0.736, 0.809] | 0.515 [0.463, 0.568] | 0.645 [0.606, 0.683] | 100.0% | 0.5% | 0.01 |

### mtsamples (test, n=96)

| Exp | System | Setting | drug F1 | dose F1 | route F1 | frequency F1 | status F1 | micro F1 | valid | halluc. | s/note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E3 | rules (rules-v1) | — | 0.688 [0.644, 0.723] | 0.534 [0.427, 0.616] | 0.372 [0.225, 0.489] | 0.712 [0.637, 0.780] | 0.613 [0.562, 0.664] | 0.623 [0.573, 0.661] | 100.0% | 0.0% | 0.02 |

## Exact match, grounding on (ungrounded values removed)

### casi_attr (test, n=100)

| Exp | System | Setting | drug F1 | dose F1 | route F1 | frequency F1 | micro F1 | valid | halluc. | s/note |
|---|---|---|---|---|---|---|---|---|---|---|
| E3 | rules (rules-v1) | — | 0.626 [0.561, 0.681] | 0.614 [0.507, 0.693] | 0.543 [0.400, 0.662] | 0.562 [0.466, 0.651] | 0.598 [0.533, 0.659] | 100.0% | 2.4% | 0.00 |

### casi_status (test, n=100)

| Exp | System | Setting | drug F1 | status F1 | micro F1 | valid | halluc. | s/note |
|---|---|---|---|---|---|---|---|---|
| E3 | rules (rules-v1) | — | 0.775 [0.736, 0.809] | 0.515 [0.463, 0.568] | 0.645 [0.606, 0.683] | 100.0% | 0.5% | 0.01 |

### mtsamples (test, n=96)

| Exp | System | Setting | drug F1 | dose F1 | route F1 | frequency F1 | status F1 | micro F1 | valid | halluc. | s/note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E3 | rules (rules-v1) | — | 0.688 [0.644, 0.723] | 0.534 [0.427, 0.616] | 0.372 [0.225, 0.489] | 0.707 [0.637, 0.769] | 0.613 [0.562, 0.664] | 0.622 [0.573, 0.659] | 100.0% | 0.0% | 0.02 |
