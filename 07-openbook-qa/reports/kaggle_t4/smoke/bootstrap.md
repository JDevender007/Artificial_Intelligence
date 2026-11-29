| variant | F1 | 95% CI | F1 - rag | 95% CI of diff |
|---|---|---|---|---|
| base | 0.0310 | [0.0180, 0.0459] | -0.2265 | [-0.3331, -0.1237] |
| prompted | 0.1248 | [0.0620, 0.1997] | -0.1328 | [-0.2699, -0.0046] |
| ft_closed | 0.2671 | [0.1794, 0.3617] | +0.0095 | [-0.1177, +0.1643] |
| rag | 0.2575 | [0.1575, 0.3577] | — | — |
| rag_nf4 | 0.3134 | [0.2215, 0.4202] | +0.0558 | [-0.0838, +0.1915] |
| rag_ft | 0.3270 | [0.1915, 0.4087] | +0.0694 | [-0.0953, +0.1921] |

Fine-tuned variants use per-question F1 averaged over seeds. Paired bootstrap resamples questions (200 resamples); a CI that excludes 0 means the difference is unlikely to be resampling noise.
