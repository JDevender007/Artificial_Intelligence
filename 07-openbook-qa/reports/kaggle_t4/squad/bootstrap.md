| variant | F1 | 95% CI | F1 - rag | 95% CI of diff |
|---|---|---|---|---|
| base | 0.0309 | [0.0263, 0.0359] | -0.2262 | [-0.2523, -0.1988] |
| prompted | 0.3020 | [0.2749, 0.3310] | +0.0448 | [+0.0055, +0.0832] |
| ft_closed | 0.4753 | [0.4471, 0.5041] | +0.2181 | [+0.1737, +0.2625] |
| rag | 0.2571 | [0.2298, 0.2829] | — | — |
| rag_nf4 | 0.1830 | [0.1603, 0.2087] | -0.0742 | [-0.0968, -0.0522] |
| rag_ft | 0.7194 | [0.6944, 0.7438] | +0.4622 | [+0.4293, +0.4937] |

Fine-tuned variants use per-question F1 averaged over seeds. Paired bootstrap resamples questions (1000 resamples); a CI that excludes 0 means the difference is unlikely to be resampling noise.
