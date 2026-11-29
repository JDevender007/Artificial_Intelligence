## Outcome buckets (share of test questions)

| bucket | base | prompted | ft_closed | rag | rag_nf4 | rag_ft |
|---|---|---|---|---|---|---|
| answerable: correct (F1>=0.5) | 0.000 | 0.083 | 0.067 | 0.083 | 0.183 | 0.233 |
| answerable: false abstain | 0.000 | 0.000 | 0.033 | 0.233 | 0.033 | 0.067 |
| answerable: wrong span | 0.517 | 0.433 | 0.417 | 0.200 | 0.300 | 0.217 |
| unanswerable: abstained (correct) | 0.000 | 0.033 | 0.200 | 0.183 | 0.133 | 0.117 |
| unanswerable: answered (hallucination) | 0.483 | 0.450 | 0.283 | 0.300 | 0.350 | 0.367 |

## F1 by question type

| type | n | base | prompted | ft_closed | rag | rag_nf4 | rag_ft |
|---|---|---|---|---|---|---|---|
| what | 27 | 0.031 | 0.133 | 0.300 | 0.313 | 0.316 | 0.281 |
| how many | 6 | 0.011 | 0.233 | 0.667 | 0.000 | 0.167 | 0.333 |
| where | 5 | 0.072 | 0.073 | 0.200 | 0.400 | 0.289 | 0.371 |
| which | 5 | 0.000 | 0.000 | 0.000 | 0.400 | 0.600 | 0.400 |
| who | 5 | 0.014 | 0.000 | 0.200 | 0.000 | 0.333 | 0.333 |
| other | 3 | 0.055 | 0.056 | 0.000 | 0.333 | 0.000 | 0.667 |
| why | 3 | 0.045 | 0.157 | 0.141 | 0.000 | 0.217 | 0.000 |
| when | 3 | 0.030 | 0.000 | 0.167 | 0.333 | 0.167 | 0.167 |
| what year | 2 | 0.067 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| how much | 1 | 0.000 | 0.500 | 0.000 | 0.000 | 1.000 | 1.000 |

## Failure examples (rag_ft)

### answerable: false abstain

- Q: Who has criticized ordering from online pharmacies that don't require prescriptions? | gold: those who feel that only doctors can reliably assess contraindications, risk/benefit ratios, and an individual's overall suitability for use of a medication.; by those who feel that only doctors can reliably assess contraindications, risk/benefit ratios, and an individual's overall suitability for use of a medication; those who feel that only doctors can reliably assess contraindications, risk/benefit ratios, and an individual's overall suitability for use of a medication | reply: 'unanswerable'
- Q: Why would a person chose civil disobedience against specific laws? | gold: judged "wrong" by an individual conscience; they are judged "wrong" by an individual conscience; to cause their repeal | reply: 'unanswerable'
- Q: What does the Riemann hypothesis state the source of irregularity in the distribution of points comes from? | gold: random noise | reply: '[1] [2]'
- Q: The abolition of the Ottoman Caliphate is believed to have ended what system? | gold: true Islamic; the true Islamic system | reply: '[2] [1]'

### answerable: wrong span

- Q: Where are Jersey and Guernsey | gold: Channel Islands; the Channel Islands | reply: 'Jersey and Guernsey'
- Q: Which team was suspended from the MLS? | gold: Chivas USA; Chivas | reply: '2 [1]'
- Q: What were the first two destinations of Huguenot emigres? | gold: Switzerland and the Netherlands; Switzerland and the Netherlands. | reply: 'Guanabara Bay, present-day Rio de Janeiro'
- Q: Which central European country had a Calvinist ruler? | gold: Prussia; Great Elector Frederick William | reply: 'northern Europe'
- Q: Why did OPEC raise the price of oil to $5.11? | gold: In response to American aid to Israel; American aid to Israel | reply: '1973 [2]'
- Q: This network influenced  later models of | gold: later ARPANET architecture; ARPANET | reply: 'packet switching'
- Q: What is another country that permits physicians to give out drugs from within their practice? | gold: Austria | reply: 'Australia'
- Q: How many divisions are required to verify the primality of the number 37? | gold: only three divisions; only for those m that are prime; three | reply: '3'

### unanswerable: answered (hallucination)

- Q: What year did Richards fleet avoid a storm? | gold: (no answer) | reply: '1191'
- Q: How many State of California University campuses are there? | gold: (no answer) | reply: '12'
- Q: What city is the capital of Australia? | gold: (no answer) | reply: 'Canberra'
- Q: What is covered by the state in addition to tuition? | gold: (no answer) | reply: 'financial need'
- Q: How many French nobles were Huguenots? | gold: (no answer) | reply: '30,000'
- Q: What usually carries sediment particles from one place to another? | gold: (no answer) | reply: 'clasts'
- Q: What was constructed to supported NSF in 1985-1999? | gold: (no answer) | reply: 'National Science Foundation Network (NSFNET)'
- Q: What is one issue that takes away the complexity of a pharmacist's job? | gold: (no answer) | reply: "[2] Pharmacy: The clinical pharmacist's role involves creating a comprehensive drug therapy plan for patient-specific pr"

