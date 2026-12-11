## Outcome buckets (share of test questions)

| bucket | base | prompted | ft_closed | rag | rag_nf4 | rag_ft |
|---|---|---|---|---|---|---|
| answerable: correct (F1>=0.5) | 0.002 | 0.079 | 0.059 | 0.208 | 0.159 | 0.264 |
| answerable: false abstain | 0.001 | 0.157 | 0.301 | 0.008 | 0.002 | 0.168 |
| answerable: retrieval miss | 0.000 | 0.000 | 0.000 | 0.018 | 0.019 | 0.019 |
| answerable: wrong span | 0.467 | 0.234 | 0.110 | 0.236 | 0.290 | 0.019 |
| unanswerable: abstained (correct) | 0.001 | 0.229 | 0.419 | 0.058 | 0.028 | 0.476 |
| unanswerable: answered (hallucination) | 0.529 | 0.301 | 0.111 | 0.472 | 0.502 | 0.054 |

## F1 by question type

| type | n | base | prompted | ft_closed | rag | rag_nf4 | rag_ft |
|---|---|---|---|---|---|---|---|
| what | 575 | 0.032 | 0.279 | 0.511 | 0.273 | 0.172 | 0.737 |
| who | 84 | 0.026 | 0.337 | 0.543 | 0.216 | 0.152 | 0.736 |
| when | 82 | 0.032 | 0.304 | 0.395 | 0.143 | 0.147 | 0.754 |
| how many | 54 | 0.029 | 0.364 | 0.332 | 0.324 | 0.271 | 0.796 |
| which | 43 | 0.041 | 0.331 | 0.528 | 0.467 | 0.328 | 0.795 |
| how | 42 | 0.023 | 0.405 | 0.464 | 0.107 | 0.087 | 0.602 |
| where | 39 | 0.026 | 0.291 | 0.410 | 0.220 | 0.143 | 0.660 |
| what year | 30 | 0.027 | 0.100 | 0.100 | 0.400 | 0.400 | 0.800 |
| other | 20 | 0.038 | 0.292 | 0.400 | 0.200 | 0.150 | 0.500 |
| why | 16 | 0.048 | 0.562 | 0.562 | 0.125 | 0.000 | 0.777 |
| how much | 15 | 0.015 | 0.567 | 0.467 | 0.111 | 0.100 | 0.987 |

## Failure examples (rag_ft)

### answerable: false abstain

- Q: The two AAA clubs divided the state into a northern and southern California as opposed to what point of view? | gold: three-region; the three-region point of view | reply: 'unanswerable'
- Q: Outside of its use of automobiles, what else is southern California famous for using? | gold: highways | reply: 'unanswerable'
- Q: How frequent is snow in the Southwest of the state? | gold: very rare | reply: 'unanswerable'
- Q: What is the name associated with the eight areas that make up a part of southern California? | gold: Metropolitan Statistical Areas | reply: 'unanswerable'
- Q: What is the metric they use to determine how busy airports are? | gold: passenger volume | reply: 'unanswerable'
- Q: WHat allows customers to get Sky+ functions if they do not subscribe to BSkyB's channels? | gold: monthly fee; a monthly fee; SkyHD box | reply: 'unanswerable'
- Q: What company agreed to terminate high court proceedings with Virgin Media? | gold: BSkyB | reply: 'unanswerable'
- Q: At what rank does GPS per capita set Victoria? | gold: fourth | reply: 'unanswerable'

### answerable: retrieval miss

- Q: In which year did the newspaper define southern California? | gold: 1900 | reply: 'unanswerable'
- Q: In what direction does the mountain system extend? | gold: east-west | reply: 'unanswerable'
- Q: What modern city is located on the original Huguenot colony? | gold: Cape Town | reply: 'unanswerable'
- Q: With what European country did the Huguenots feel kinship for emigration to? | gold: Dutch Republic | reply: 'unanswerable'
- Q: How big can ctenophora grow? | gold: 1.5 m (4 ft 11 in); a few millimeters to 1.5 m | reply: 'up to 1.5 meters [3]'
- Q: This type of system is known as | gold: a plug-n-play system; plug-n-play | reply: 'unanswerable'
- Q: By 199 how many universities were connected | gold: By 1998, the vBNS had grown to connect more than 100 universities and research and engineering institutions via 12 national points of presence with DS-3; more than 100 universities; 100 | reply: 'unanswerable'
- Q: What types of preparation do pharmacists have? | gold: specialised education and training | reply: 'unanswerable'

### answerable: wrong span

- Q: Who is the UK's largest digital subscription television company? | gold: BSkyB | reply: 'Sky [1]'
- Q: From what French King did the Huguenot name possibly descend? | gold: Hugues Capet | reply: 'Charles III [5]'
- Q: Which authority figure is designated to schedule and set the work of the EU? | gold: The Commission's President; The Commission's President ( | reply: 'Commissioner [3]'
- Q: What percentage of the land cleared in the Amazon is used for growing livestock? | gold: 91%; 91 | reply: '70% [1]'
- Q: How long may the Amazon rainforest be threatened, according to some computer models? | gold: though the 21st century | reply: '2100 [2]'
- Q: Ctenophores and cnidarians are classified as what? | gold: diploblastic; ctenophores | reply: 'phyla [3]'
- Q: What are colloblasts? | gold: specialized mushroom-shaped cells in the outer layer of the epidermis | reply: 'sticky and adhere to prey [4]'
- Q: What was the percentage of a female householder with no husband present? | gold: 19.3% | reply: '23.9% [2]'

### unanswerable: answered (hallucination)

- Q: What was passed in 1895? | gold: (no answer) | reply: 'first commercially viable process for producing liquid oxygen [5]'
- Q: What are the second and third most populated megalopolis after Southern California? | gold: (no answer) | reply: 'Great Lakes Megalopolis and the Northeastern megalopolis [1]'
- Q: What year were farmlands turned into suburbs? | gold: (no answer) | reply: '1927 [4]'
- Q: What major commercial airports are located in Los Angeles? | gold: (no answer) | reply: 'Orange County, Bakersfield, Ontario, Burbank and Long Beach [2]'
- Q: How many Victorians are Muslim? | gold: (no answer) | reply: '152,775 [1]'
- Q: What is the snowiest peak in Victoria? | gold: (no answer) | reply: 'Mount Bogong [1]'
- Q: What operator transports cargo in Melbourne? | gold: (no answer) | reply: 'Pacific National [3]'
- Q: In what year was Prince Louis de Conde born? | gold: (no answer) | reply: '1604 [4]'

