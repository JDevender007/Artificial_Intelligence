| variant | F1 | 95% CI | F1 - rag | 95% CI of diff |
|---|---|---|---|---|
| base | 0.0309 | [0.0263, 0.0359] | -0.2262 | [-0.2523, -0.1988] |
| prompted | 0.3020 | [0.2749, 0.3310] | +0.0448 | [+0.0055, +0.0832] |
| ft_closed | 0.4647 | [0.4349, 0.4934] | +0.2075 | [+0.1648, +0.2506] |
| rag | 0.2571 | [0.2298, 0.2829] | — | — |
| rag_nf4 | 0.1781 | [0.1557, 0.2032] | -0.0790 | [-0.1018, -0.0578] |
| rag_ft | 0.7355 | [0.7108, 0.7603] | +0.4783 | [+0.4450, +0.5116] |

Fine-tuned variants use per-question F1 averaged over seeds. Paired bootstrap resamples questions (1000 resamples); a CI that excludes 0 means the difference is unlikely to be resampling noise.
