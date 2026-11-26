# One muse per chapter: original chalk-style SVG art + a story from myth, philosophy, literature or art history.
def svg(label, body):
    return f'<svg viewBox="0 0 320 210" class="art" role="img" aria-label="{label}">{body}</svg>'

def T(x, y, s, c="w", size=17, anchor="start"):
    return f'<text x="{x}" y="{y}" class="t{c}" font-size="{size}" text-anchor="{anchor}">{s}</text>'

MUSES = {
"pipeline": ("Heraclitus and the river", svg("A river flowing past two frozen, dated snapshot frames",
 '<path class="c" d="M0 128 C40 108 80 148 120 128 S200 108 240 128 S300 148 320 128"/>'
 '<path class="c" d="M0 158 C40 138 80 178 120 158 S200 138 240 158 S300 178 320 158" opacity=".6"/>'
 '<path class="w" d="M0 98 C50 84 90 112 140 98" opacity=".35"/>'
 '<rect class="a" x="44" y="96" width="74" height="74" rx="4"/><rect class="m" x="196" y="96" width="74" height="74" rx="4"/>'
 + T(81, 88, "v 01-Oct", "a", 16, "middle") + T(233, 88, "v 01-Nov", "m", 16, "middle")
 + T(81, 194, "#a3f9…", "a", 15, "middle") + T(233, 194, "#7c01…", "m", 15, "middle")
 + T(160, 40, "you can't step in the same", "w", 18, "middle") + T(160, 62, "table twice", "w", 18, "middle")),
 "Heraclitus taught that everything flows: you can't step into the same river twice, because new water is always arriving. A table called <code>claims_latest</code> is that river. Every night new water arrives, and yesterday's experiment can never be stepped into again.",
 "Don't fight the flow. Freeze it. A versioned snapshot is a photograph of the river at one instant, with a hash as its signature. Reproducibility means always naming which photograph you trained on."),

"bias": ("Procrustes' bed and Funes the Memorious", svg("Left: a figure cut to fit a fixed bed. Right: a jagged line threading every single point",
 '<rect class="a" x="18" y="104" width="112" height="34" rx="4"/><line class="a" x1="22" y1="138" x2="22" y2="160"/><line class="a" x1="126" y1="138" x2="126" y2="160"/>'
 '<circle class="w" cx="34" cy="96" r="9"/><line class="w" x1="43" y1="98" x2="150" y2="98"/><line class="m" x1="130" y1="82" x2="130" y2="114" stroke-dasharray="4 4"/>'
 + T(74, 186, "too rigid: bias", "a", 17, "middle") + T(74, 60, "Procrustes", "w", 19, "middle")
 + ''.join(f'<circle class="dot" cx="{x}" cy="{y}" r="3"/>' for x, y in [(180,120),(194,90),(206,132),(220,80),(232,118),(246,98),(258,140),(270,84),(284,126),(298,104)])
 + '<polyline class="c" points="180,120 194,90 206,132 220,80 232,118 246,98 258,140 270,84 284,126 298,104"/>'
 '<path class="w" d="M176 110 Q240 96 302 112" stroke-dasharray="5 5" opacity=".6"/>'
 + T(240, 186, "too faithful: variance", "c", 17, "middle") + T(240, 60, "Funes", "w", 19, "middle")),
 "Two characters, two failures. In Greek myth, Procrustes forced every traveller to fit his iron bed, stretching the short and cutting the tall: one shape imposed on everything, which is <b>bias</b>. In a Borges story, Ireneo Funes remembers every leaf of every tree, exactly as it was each time he saw it, and so can never think about \"a tree\" at all. He has perfect recall and no abstraction, which is <b>variance</b>.",
 "The model you want sits between them. It forgets the noise, the leaf-by-leaf detail, but doesn't hack the data to fit a prejudice. Regularisation is the deliberate act of forgetting."),

"loss": ("Icarus and the price of confidence", svg("A sun, a winged figure, and the curve minus log p rising steeply as confidence in the truth falls",
 '<circle class="a" cx="40" cy="40" r="18"/>' + ''.join(f'<line class="a" x1="{40+26*c}" y1="{40+26*s}" x2="{40+36*c}" y2="{40+36*s}"/>' for c, s in [(1,0),(0.7,0.7),(0,1),(-0.7,0.7),(-1,0),(-0.7,-0.7),(0,-1),(0.7,-0.7)])
 + '<line class="w" x1="30" y1="182" x2="304" y2="182"/>'
 '<path class="c" d="M44 70 C52 140 90 166 140 174 S250 180 300 181"/>'
 '<line class="m" x1="44" y1="150" x2="300" y2="150" stroke-dasharray="6 5"/>'
 '<path class="w" d="M76 64 l-16 -12 l20 4 z M76 64 l16 -14 l-6 18 z"/><circle class="w" cx="77" cy="66" r="4"/>'
 + T(150, 118, "−log p: no ceiling on the fall", "c", 17) + T(178, 145, "MSE: capped at 1", "m", 16)
 + T(300, 202, "confidence in the truth →", "w", 14, "end")),
 "Icarus flew on wings of feather and wax, ignored his father's warning, climbed towards the sun, and fell into the sea. The higher he climbed, the further he fell. That's cross-entropy's whole personality. Be confidently wrong, with p near 0 for the truth, and −log p sends you plunging, with no bottom to the drop.",
 "MSE puts a net under Icarus: the worst penalty is 1, so a confidently wrong model barely feels the fall and learns little from it. Cross-entropy lets the fall be as long as the arrogance deserves, and that steep slope is the gradient that teaches."),

"trees": ("Galton's ox and Michelangelo's marble", svg("Left: crowd guesses clustering around an ox's true weight. Right: a marble block being chipped into a figure",
 '<ellipse class="w" cx="78" cy="132" rx="48" ry="24"/>' + ''.join(f'<line class="w" x1="{x}" y1="150" x2="{x}" y2="176"/>' for x in (46, 62, 94, 110))
 + '<circle class="w" cx="132" cy="118" r="12"/><path class="w" d="M126 106 q-6 -12 -14 -10 M138 106 q6 -12 14 -10"/>'
 + ''.join(f'<circle class="dot2" cx="{x}" cy="{y}" r="2.6"/>' for x, y in [(40,70),(52,58),(60,80),(66,64),(72,52),(76,74),(80,60),(84,84),(88,66),(94,56),(100,76),(106,62),(116,72),(58,92),(98,92)])
 + '<line class="a" x1="78" y1="40" x2="78" y2="104"/>' + T(78, 32, "the crowd ≈ the truth", "a", 16, "middle")
 + T(78, 202, "bagging", "w", 17, "middle")
 + '<path class="w" d="M200 176 L200 70 L290 70 L290 176 Z" opacity=".4"/>'
 '<path class="c" d="M224 176 C226 140 214 130 230 112 C240 98 232 84 246 80 C262 78 262 98 256 110 C270 126 262 150 268 176"/>'
 + ''.join(f'<path class="m" d="M{x} {y} l7 -5 l3 7 z"/>' for x, y in [(206,90),(282,104),(210,140),(284,150),(276,82)])
 + T(245, 202, "boosting", "w", 17, "middle") + T(245, 58, "chip the residual", "c", 16, "middle")),
 "In 1906, at a country fair in Plymouth, Francis Galton collected 787 guesses of an ox's dressed weight. No single farmer was reliable, but the crowd's middle guess landed within about 1% of the true 1,198 lb. That's a <b>random forest</b>: many noisy, independent judges whose errors cancel out. Michelangelo described sculpture as freeing the figure already inside the stone, one chip at a time. That's <b>boosting</b>: each new tree removes a little of what is still wrong.",
 "Bagging needs <em>independent</em> judges, which is why random forests decorrelate their trees. Boosting needs a <em>careful</em> sculptor, which is why it uses a small learning rate. Chip too greedily and you crack the marble, which is overfitting."),

"imbalance": ("The boy who cried wolf", svg("A field of forty sheep, one wolf, and rings marking which animals the boy cried about",
 ''.join(f'<circle class="dot" cx="{30+28*(i%10)}" cy="{70+30*(i//10)}" r="6"/>' for i in range(40) if i != 23)
 + '<path class="m" d="M114 128 l-8 -10 l8 3 l8 -3 z"/><circle class="m" cx="114" cy="132" r="6"/>'
 + ''.join(f'<circle class="a" cx="{30+28*(i%10)}" cy="{70+30*(i//10)}" r="11"/>' for i in (4, 15, 23, 31, 38))
 + T(160, 36, "five cries, one wolf: precision 1/5", "a", 17, "middle")
 + T(160, 200, "every wolf got a cry: recall 1/1", "c", 17, "middle")),
 "Aesop's shepherd boy cried \"Wolf!\" so often for nothing that when the wolf really came, nobody listened. His problem wasn't recall: he never missed a wolf. His problem was <b>precision</b>. Each false alarm spent the village's trust, until the alarm was worthless.",
 "Accuracy can't see this, because thirty-nine quiet sheep make anyone look right. A fraud model is a shepherd talking to investigators: precision is whether they still come running, recall is whether wolves get past. The threshold sets how often to shout."),

"experiments": ("The lady tasting tea", svg("Eight teacups, four marked milk-first and four tea-first, with the odds of guessing all eight",
 ''.join(f'<path class="{"c" if i in (0,3,4,6) else "a"}" d="M{20+37*i} 92 h26 v20 q0 14 -13 14 q-13 0 -13 -14 z M{46+37*i} 98 q8 0 8 7 q0 7 -8 6"/>' for i in range(8))
 + ''.join(f'<path class="w" d="M{28+37*i} 82 q4 -8 0 -14 M{36+37*i} 82 q4 -8 0 -14" opacity=".5"/>' for i in range(8))
 + T(160, 40, "milk first or tea first?", "w", 19, "middle")
 + T(160, 162, "C(8, 4) = 70 ways to guess", "a", 18, "middle")
 + T(160, 190, "all eight right by luck: 1 in 70 ≈ 1.4%", "c", 17, "middle")),
 "At Rothamsted in the 1920s, the statistician Ronald Fisher met a colleague, Muriel Bristol, who said she could taste whether milk had been poured before the tea. Rather than argue, he designed a test: eight cups, four of each, served in random order. If she were only guessing, the chance of sorting all eight correctly is 1 in 70. The story is said to end with her getting them right.",
 "Every model comparison is this tea party. Decide the test before pouring, randomise, pair the conditions, and ask how surprising the result would be if there were no real difference. A 0.004 gain on one split is a lady guessing one cup."),

"transformers": ("Narcissus at the pool", svg("A figure leaning over a pool and its reflection, beside an attention matrix whose diagonal glows",
 '<ellipse class="c" cx="82" cy="150" rx="66" ry="18"/>'
 '<circle class="w" cx="82" cy="62" r="12"/><path class="w" d="M82 74 L82 112 M82 86 L60 104 M82 86 L104 100"/>'
 '<circle class="c" cx="82" cy="150" r="7" opacity=".7" stroke-dasharray="3 3"/>'
 '<path class="m" d="M82 76 Q92 112 82 142" stroke-dasharray="4 5"/>'
 + ''.join(f'<rect x="{192+26*j}" y="{52+26*i}" width="22" height="22" rx="3" class="{"cellhot" if i == j else "cell"}"/>' for i in range(4) for j in range(4))
 + T(244, 186, "softmax(XWWᵀXᵀ)", "a", 16, "middle") + T(82, 200, "q = k: it attends to itself", "m", 16, "middle")),
 "In Ovid's <em>Metamorphoses</em>, Narcissus looks into a still pool, falls in love with his own reflection, and can't look away. Tie W_Q = W_K and every token becomes Narcissus. Its query is its key, so its best match is its own reflection (Cauchy–Schwarz guarantees the mirror flatters), and attention collapses onto the diagonal.",
 "Separate projections are what let a token look <em>outward</em>. The question it asks (Q) differs from the face it shows (K), so \"their\" can go looking for \"insured\" instead of gazing at itself. Attention is meant to be curiosity, not vanity."),

"bert": ("Sherlock Holmes and Scheherazade", svg("Left: a magnifying glass over a blank, with clues arriving from both sides. Right: a story unrolling word by word",
 '<rect class="w" x="14" y="96" width="34" height="22" rx="3" opacity=".6"/><rect class="m" x="56" y="96" width="38" height="22" rx="3" stroke-dasharray="4 3"/><rect class="w" x="102" y="96" width="40" height="22" rx="3" opacity=".6"/>'
 '<circle class="a" cx="75" cy="78" r="20"/><line class="a" x1="89" y1="64" x2="104" y2="48"/>'
 '<path class="c" d="M31 130 Q50 152 70 126 M122 130 Q100 152 80 126"/>' + T(75, 176, "both sides: BERT", "c", 17, "middle") + T(75, 40, "the ___", "m", 18, "middle")
 + '<path class="w" d="M180 70 h124 M180 70 q-10 0 -10 12 v54 q0 12 10 12 h124" opacity=".5"/>'
 + ''.join(f'<rect class="{"a" if i < 4 else "w"}" x="{186+28*i}" y="98" width="22" height="18" rx="3" opacity="{1 if i < 4 else .3}"/>' for i in range(4 + 0))
 + '<path class="a" d="M186 132 H290 l-8 -6 M290 132 l-8 6"/>'
 + T(242, 176, "one word after another: GPT", "a", 16, "middle") + T(242, 54, "1,001 nights", "w", 18, "middle")),
 "Sherlock Holmes reconstructs the missing fact from clues on <em>every</em> side of it: before the crime and after it. That's BERT, filling in a masked word using the whole sentence, and it's why it's so good at understanding. Scheherazade, in the <em>Thousand and One Nights</em>, survives by telling a story that can only go forward, one word, one night at a time, never revealing the ending. That's a decoder-only LLM.",
 "The detective understands but doesn't narrate. The storyteller narrates but only ever sees the past. The same split decides when to fine-tune a small encoder (classify, extract, rank) and when to prompt a large decoder (write, explain, converse)."),

"rag": ("Borges' Library of Babel", svg("Three hexagonal library rooms with shelves; a lamp lights one book on one shelf",
 ''.join(f'<polygon class="w" points="{cx-40},{cy} {cx-20},{cy-34} {cx+20},{cy-34} {cx+40},{cy} {cx+20},{cy+34} {cx-20},{cy+34}" opacity="{op}"/>' for cx, cy, op in [(70,110,.5),(160,92,1),(250,110,.5)])
 + ''.join(f'<line class="w" x1="132" y1="{y}" x2="188" y2="{y}" opacity=".45"/>' for y in (78, 92, 106))
 + '<rect class="m" x="166" y="96" width="7" height="10"/>'
 '<path class="a" d="M150 30 v14 M140 44 h20 l-4 10 h-12 z"/><path class="a" d="M146 56 L162 96 M154 56 L174 96" opacity=".55"/>'
 + T(160, 168, "the answer exists somewhere…", "w", 17, "middle") + T(160, 194, "retrieval is the lamp", "a", 18, "middle")),
 "Borges imagined a library of endless hexagonal rooms holding every possible book. Somewhere on its shelves is the true answer to every question, buried among countless near-copies and nonsense. Its librarians despair. The problem was never that the answer didn't exist. It was <em>finding</em> it.",
 "An LLM alone is a librarian reciting from memory. RAG hands them a lamp and a catalogue. Chunking writes the catalogue cards, embeddings and BM25 decide where the lamp points, and the reranker reads the spines up close. If the lamp misses the shelf, the eloquence of the reader can't help."),

"pdfs": ("The Archimedes Palimpsest", svg("A manuscript page of prayer lines with a hidden geometric diagram revealed beneath by a beam of light",
 '<rect class="w" x="40" y="26" width="160" height="164" rx="4"/>'
 + ''.join(f'<line class="w" x1="54" y1="{y}" x2="186" y2="{y}" opacity=".45"/>' for y in range(44, 182, 12))
 + '<circle class="c" cx="120" cy="112" r="40" opacity=".9"/><polygon class="c" points="84,130 156,130 120,72" opacity=".9"/>'
 '<path class="m" d="M300 30 L200 92 M300 50 L200 132" opacity=".7"/><circle class="m" cx="300" cy="40" r="10"/>'
 + T(250, 160, "parse what's", "c", 17, "middle") + T(250, 182, "underneath", "c", 17, "middle")),
 "In the 13th century a scribe needed parchment, so he scraped a book clean and wrote a prayer book over it. The erased book held works by Archimedes, including <em>The Method</em>, found nowhere else. Around the turn of the 21st century, conservators used multispectral imaging and X-rays to read the geometry still lying beneath the prayers.",
 "Every messy PDF is a palimpsest. The meaning (tables, reading order, which header belongs to which row) lies under a surface of glyphs at coordinates. Parsing is the imaging: layout analysis, OCR and table detection reveal the structure the surface hides. Read only the surface and you index the prayers, not Archimedes."),

"chunking": ("The Bayeux Tapestry", svg("A long embroidered strip divided into overlapping scenes, each with its own caption band",
 '<rect class="w" x="8" y="60" width="304" height="96" rx="4" opacity=".5"/>'
 + ''.join(f'<rect class="{c}" x="{x}" y="66" width="86" height="84" rx="3"/><rect class="{c}" x="{x}" y="66" width="86" height="16" rx="3" opacity=".6"/>' for x, c in [(14,"a"),(84,"c"),(154,"m"),(224,"a")])
 + ''.join(f'<rect class="overlap" x="{x}" y="66" width="16" height="84"/>' for x in (84, 154, 224))
 + '<path class="w" d="M26 136 q20 -18 46 0 z M44 128 v-22 l12 10 z"/>'
 '<path class="w" d="M108 136 l10 -22 l10 22 M118 114 v-10 M130 136 q12 -20 26 -6"/>'
 '<circle class="w" cx="196" cy="114" r="8"/><path class="w" d="M196 122 v14 M186 128 h20"/>'
 '<path class="w" d="M244 136 l18 -24 l18 24 z"/>'
 + T(160, 46, "every scene carries its caption", "a", 17, "middle") + T(160, 186, "scenes overlap at the seams", "c", 17, "middle")),
 "The Bayeux Tapestry tells the Norman Conquest of 1066 across about 70 metres of embroidered linen. Nobody reads it in one go. It's divided into scenes, each with a short Latin caption stitched above it saying who and where, and the borders of neighbouring scenes flow into each other so the story never breaks.",
 "That's the chunking recipe, embroidered nine centuries early. Cut at natural scene boundaries (headings, paragraphs), give every chunk its caption (section title and metadata), and let the seams overlap so no event is cut in half. A chunk should make sense if it's the only scene you see."),

"embeddings": ("The map the size of the empire", svg("A huge map containing successively smaller maps of the same coastline, labelled by dimension",
 '<rect class="w" x="14" y="24" width="292" height="166" rx="4" opacity=".55"/>'
 '<path class="c" d="M30 150 C70 110 100 160 140 120 S220 70 290 100"/>'
 '<rect class="a" x="170" y="120" width="120" height="62" rx="3"/><path class="a" d="M178 168 C192 152 204 172 218 158 S250 138 284 146"/>'
 '<rect class="m" x="236" y="36" width="56" height="34" rx="3"/><path class="m" d="M240 62 C248 54 256 64 266 56 S280 48 288 52"/>'
 + T(30, 52, "1:1 map: useless", "w", 17) + T(230, 112, "1,024-d", "a", 16, "middle") + T(264, 30, "256-d", "m", 15, "middle")),
 "In a one-paragraph story, Borges describes cartographers so devoted to exactness that they drew a map of the Empire at the size of the Empire, matching it point for point. It was perfectly accurate and completely useless, and later generations left it to rot in the desert.",
 "An embedding is a map of meaning. Its value comes from what it leaves out. Choosing a model and a dimension is choosing a scale: 1,024 dimensions show more coastline, 256 fit in a pocket. The right map is the smallest one on which your questions can still find their way, and you find it by testing on your own golden set."),

"topk": ("Goldilocks and the three bowls", svg("Three bowls labelled k equals 2, 8 and 40: too little, just right, too much",
 ''.join(f'<path class="{c}" d="M{x-w} 120 h{2*w} q0 {w*0.9} -{w} {w*0.9} q-{w} 0 -{w} -{w*0.9} z"/>' for x, w, c in [(60,22,"c"),(160,32,"a"),(260,46,"m")])
 + ''.join(f'<path class="w" d="M{x} 110 q5 -10 0 -18" opacity=".5"/>' for x in (154, 166, 248, 260, 272))
 + T(60, 190, "k = 2", "c", 18, "middle") + T(160, 190, "k = 8", "a", 18, "middle") + T(260, 190, "k = 40", "m", 18, "middle")
 + T(60, 70, "missing evidence", "c", 15, "middle") + T(160, 56, "just right", "a", 17, "middle") + T(260, 70, "noise + cost", "m", 15, "middle")),
 "Goldilocks tried three bowls of porridge: too hot, too cold, just right. Top-K is the same fairy tale with tokens. Too few chunks and the answer is missing a spoonful of evidence. Too many and it's scalding with distractors, conflicting versions and cost.",
 "The story leaves out one thing: Goldilocks <em>tasted</em> each bowl. Your golden set is the tasting. Plot recall@k, find where the curve flattens, and stop there, with a reranker making sure the spoonfuls you keep are the good ones."),

"search": ("Emma, the overconfident matchmaker", svg("Two rows of figures with arrows pairing them, and a loop arrow showing the matchmaker only learns from her own matches",
 ''.join(f'<circle class="w" cx="{40+60*i}" cy="70" r="10"/><circle class="w" cx="{40+60*i}" cy="150" r="10"/>' for i in range(5))
 + ''.join(f'<line class="{c}" x1="{40+60*a}" y1="82" x2="{40+60*b}" y2="138"/>' for a, b, c in [(0,1,"a"),(1,0,"a"),(2,2,"c"),(3,4,"a"),(4,3,"m")])
 + '<path class="m" d="M300 110 C330 60 290 30 260 46" /><path class="m" d="M262 38 l-4 9 l10 1"/>'
 + T(160, 30, "she only sees the matches she made", "m", 17, "middle") + T(160, 194, "→ feedback loops", "a", 17, "middle")),
 "Jane Austen's Emma Woodhouse is sure she knows who suits whom. She steers Harriet away from a farmer who loves her towards a vicar who doesn't, and mistakes every sign along the way. Her real flaw is that she only learns from the matches <em>she</em> arranged. She never sees the ones she prevented.",
 "That's the recommender's original sin: it learns from clicks on what it chose to show. Log impressions, not just clicks, keep a little exploration, and remember that a system tuned only on its own past suggestions will grow more confident and more wrong, just like Emma, until reality corrects it."),

"docintel": ("The glossed manuscript", svg("A central text block surrounded by commentary blocks, each linked by a numbered line to the passage it explains",
 '<rect class="w" x="110" y="50" width="100" height="112" rx="3"/>'
 + ''.join(f'<line class="w" x1="120" y1="{y}" x2="200" y2="{y}" opacity=".5"/>' for y in range(64, 156, 12))
 + '<rect class="c" x="16" y="40" width="74" height="60" rx="3"/><rect class="a" x="230" y="54" width="74" height="54" rx="3"/><rect class="m" x="40" y="128" width="58" height="52" rx="3"/><rect class="c" x="228" y="130" width="76" height="48" rx="3"/>'
 '<path class="c" d="M90 70 L120 76"/><path class="a" d="M230 80 L200 100"/><path class="m" d="M98 150 L120 136"/><path class="c" d="M228 150 L200 148"/>'
 + T(53, 76, "[1] p.4", "c", 15, "middle") + T(267, 86, "[2] p.12", "a", 15, "middle") + T(69, 160, "[3]", "m", 15, "middle") + T(266, 158, "[4] p.9", "c", 15, "middle")
 + T(160, 30, "every gloss points to its line", "w", 17, "middle")),
 "Medieval scholars didn't print bare claims. The central text sat in the middle of the page, and commentary (the gloss) wrapped around it, every remark tied to the exact line it explained. A reader could always ask \"says who, and where?\" and get an answer by moving their eyes a few centimetres.",
 "Document intelligence is a glossed manuscript for machines. Each extracted field and each sentence of an answer is a gloss that must point to its line: document, page, bounding box. Provenance isn't decoration added at the end. It's the layout of the whole page."),

"guardrails": ("Odysseus at the mast", svg("A ship with a figure tied to the mast while siren song waves approach and the crew's ears are sealed",
 '<path class="w" d="M60 150 Q160 186 260 150 Z"/><line class="w" x1="160" y1="60" x2="160" y2="160"/><path class="w" d="M160 66 L214 132 L160 132" opacity=".5"/>'
 '<circle class="a" cx="160" cy="96" r="8"/><path class="a" d="M150 108 L170 120 M170 108 L150 120 M150 124 L170 136"/>'
 + ''.join(f'<path class="m" d="M{x} {y} q8 -8 16 0 q8 8 16 0"/>' for x, y in [(14,80),(20,104),(14,128)])
 + T(40, 62, "♪", "m", 22) + T(56, 150, "♪", "m", 20)
 + ''.join(f'<circle class="c" cx="{x}" cy="146" r="4"/>' for x in (108, 200, 224))
 + T(160, 36, "bind the system, not the will", "a", 18, "middle") + T(250, 200, "wax = filters", "c", 15, "middle")),
 "Odysseus wanted to hear the Sirens and survive. He didn't trust his willpower. He had the crew plug their ears with wax and tie him to the mast, with orders to ignore him if he begged to be freed. The defence was <em>architectural</em>: it held even after his judgement was captured. (His other famous trick, the wooden horse, is indirect prompt injection: the attack arrives inside a gift that someone carries through the gates themselves.)",
 "Never rely on the model resisting the song, because a better-written injection will always be found. Wax the ears (screen retrieved content), tie the hands (least-privilege tools, user-scoped permissions), and make the crew wait for a sober order (human approval) before anything irreversible happens."),

"degradation": ("Ariadne's thread", svg("A square labyrinth with a golden thread winding from the entrance to the centre where something broke",
 ''.join(f'<rect class="w" x="{160-s}" y="{110-s*0.6}" width="{2*s}" height="{1.2*s}" rx="3" opacity=".55" stroke-dasharray="{int(s*3)} 26"/>' for s in (130, 100, 70, 40))
 + '<path class="a" d="M30 190 V160 H64 V60 H256 V150 H96 V90 H224 V126 H130 V108 H160"/>'
 '<circle class="m" cx="160" cy="110" r="7"/>'
 + T(160, 30, "follow the gold chunk stage by stage", "a", 17, "middle") + T(244, 198, "the stage that broke", "m", 15, "middle")),
 "Theseus entered the Labyrinth to face the Minotaur. Ariadne gave him a ball of thread to unwind as he went, so he could trace his path back out. Courage got him in. The thread got him out.",
 "Debugging a RAG regression is a walk through the Labyrinth: ingestion, retrieval, reranking, generation. Don't wander and guess. Unwind a thread: follow one known gold chunk through every stage and note where it disappears. The Minotaur always lives at the first stage where the thread goes slack."),

"rl": ("The ant and the grasshopper", svg("Two discount curves over time: the grasshopper's collapses quickly, the ant's stays high into winter",
 '<line class="w" x1="30" y1="170" x2="300" y2="170"/><line class="w" x1="30" y1="40" x2="30" y2="170"/>'
 '<path class="m" d="M30 50 C60 140 90 164 300 169"/><path class="c" d="M30 50 C150 66 230 92 300 108"/>'
 + T(300, 190, "time → winter", "w", 15, "end") + T(120, 130, "grasshopper γ = 0.5", "m", 16) + T(150, 64, "ant γ = 0.99", "c", 17)
 + '<circle class="c" cx="268" cy="82" r="4"/><circle class="c" cx="276" cy="80" r="5"/><circle class="c" cx="286" cy="80" r="4"/>'
 '<path class="m" d="M92 150 l28 -14 M100 152 l-6 10 M110 148 l4 10"/>'),
 "In Aesop's fable the grasshopper sings all summer while the ant stores grain, and winter decides who was right. In reinforcement-learning terms they differ in exactly one number: the <b>discount factor γ</b>. The grasshopper values the future at almost nothing. The ant counts next winter's food nearly as much as today's.",
 "The Bellman equation is the ant's way of thinking: today's value is today's reward plus γ times tomorrow's. Pick γ too low and your agent sings through every delayed consequence. Pick it too high and it may never finish the job. The reward says what's good. γ says how patient to be about it."),

"agents": ("The Sorcerer's Apprentice", svg("Brooms multiplying and carrying water, stopped by a large pause symbol",
 ''.join(f'<g opacity="{op}"><line class="w" x1="{x}" y1="70" x2="{x}" y2="140"/><path class="a" d="M{x-12} 160 L{x} 140 L{x+12} 160 Z"/><path class="c" d="M{x+6} 96 h14 v12 h-14 z"/></g>' for x, op in [(40,1),(80,.8),(120,.6),(160,.45),(200,.3)])
 + '<rect class="m" x="246" y="70" width="14" height="62" rx="3"/><rect class="m" x="270" y="70" width="14" height="62" rx="3"/>'
 + '<path class="c" d="M10 186 q40 -10 80 0 t80 0 t80 0 t80 0"/>'
 + T(266, 160, "interrupt()", "m", 18, "middle") + T(120, 40, "no stop condition…", "a", 18, "middle")),
 "In Goethe's ballad (and, later, the animated film version), a sorcerer's apprentice enchants a broom to fetch water while his master is away. It works, then it won't stop. He splits the broom with an axe and gets two brooms. The flood is ended only when the master returns and speaks the word.",
 "Every agent framework is an apprentice's spellbook. The essential parts are the step limit and the word that stops the brooms: an <code>interrupt()</code> before anything irreversible, with state checkpointed so the master can return days later and decide. Autonomy without a stop condition isn't intelligence. It's a flood."),

"production": ("The London bus and the taxi rank", svg("A double-decker bus waiting at a stop with a queue, beside small taxis leaving one at a time",
 '<rect class="m" x="22" y="64" width="140" height="92" rx="10"/><line class="m" x1="22" y1="110" x2="162" y2="110"/>'
 + ''.join(f'<rect class="w" x="{32+26*i}" y="74" width="18" height="16" rx="2" opacity=".6"/><rect class="w" x="{32+26*i}" y="118" width="18" height="16" rx="2" opacity=".6"/>' for i in range(5))
 + '<circle class="w" cx="52" cy="160" r="9"/><circle class="w" cx="134" cy="160" r="9"/>'
 + ''.join(f'<circle class="a" cx="{178+12*i}" cy="132" r="5"/><line class="a" x1="{178+12*i}" y1="138" x2="{178+12*i}" y2="156"/>' for i in range(4))
 + ''.join(f'<rect class="c" x="{x}" y="{y}" width="34" height="18" rx="5"/>' for x, y in [(246,70),(262,104),(278,138)])
 + T(92, 196, "waits to fill: throughput", "m", 16, "middle") + T(276, 196, "no wait: latency", "c", 16, "middle")
 + T(160, 40, "L = λW", "a", 20, "middle")),
 "Stand at a London bus stop and you're watching batching. The bus waits for passengers and then moves eighty people for the price of one driver. The taxi leaves the moment you sit down, but moves one. Neither is better: the bus is throughput, the taxi is latency, and the timetable is the batching window.",
 "Little's law is the queue at the stop: people waiting = arrival rate × time spent waiting. When buses arrive almost exactly as fast as people do (utilisation near 100%), the queue explodes. That's why you run at 70% and keep a spare bus at the depot for month-end."),

"deploy": ("The canary in the coal mine", svg("A birdcage with a canary at the mouth of a mine, a small share of traffic flowing past it",
 '<path class="w" d="M70 160 V90 Q110 40 150 90 V160 Z"/>' + ''.join(f'<line class="w" x1="{x}" y1="80" x2="{x}" y2="160" opacity=".5"/>' for x in (86, 102, 118, 134))
 + '<ellipse class="a" cx="110" cy="128" rx="16" ry="11"/><circle class="a" cx="124" cy="116" r="7"/><path class="a" d="M131 116 l7 2 l-7 2"/>'
 '<line class="w" x1="60" y1="160" x2="160" y2="160"/>'
 '<path class="w" d="M190 170 V70 Q250 30 310 70 V170" opacity=".6"/>'
 '<path class="c" d="M170 100 C200 96 220 120 250 118"/><path class="c" d="M170 140 C210 150 240 140 300 150" opacity=".4"/>'
 + T(110, 196, "the first to feel it", "a", 17, "middle") + T(250, 108, "5%", "c", 18) + T(250, 54, "the mine", "w", 16, "middle")),
 "British coal miners carried canaries underground until 1986. A canary breathes fast and is sensitive to carbon monoxide, so it shows distress long before the gas reaches dangerous levels for people. When the bird stopped singing, the miners walked out.",
 "Monitoring is your canary: drift tests, flag-rate bands and latency alerts are birds that react before customers do. A canary <em>deploy</em> sends 5% of traffic down the shaft first. If the canary falters, you roll back while the other 95% never noticed. The Monday the accuracy fell, the canary was the PSI alert on one feature."),

"concurrency": ("Escoffier's kitchen", svg("Three small kitchens: one chef with many simmering pots, four cooks sharing one knife, four separate kitchens",
 '<rect class="w" x="10" y="40" width="96" height="140" rx="6" opacity=".5"/><rect class="w" x="114" y="40" width="96" height="140" rx="6" opacity=".5"/><rect class="w" x="218" y="40" width="96" height="140" rx="6" opacity=".5"/>'
 + ''.join(f'<path class="c" d="M{x} 130 h22 v14 q0 8 -11 8 q-11 0 -11 -8 z"/><path class="w" d="M{x+11} 124 q4 -8 0 -14" opacity=".5"/>' for x in (18, 46, 74))
 + '<circle class="c" cx="58" cy="70" r="9"/><line class="c" x1="58" y1="80" x2="58" y2="104"/>'
 + ''.join(f'<circle class="a" cx="{x}" cy="78" r="7"/>' for x in (130, 152, 174, 196))
 + '<path class="m" d="M150 120 l30 0 l-6 -6" /><line class="m" x1="146" y1="120" x2="150" y2="120"/>'
 + ''.join(f'<rect class="m" x="{x}" y="{y}" width="34" height="34" rx="4"/><circle class="m" cx="{x+17}" cy="{y+17}" r="5"/>' for x, y in [(226,58),(270,58),(226,118),(270,118)])
 + T(58, 30, "async", "c", 17, "middle") + T(162, 30, "threads", "a", 17, "middle") + T(266, 30, "processes", "m", 17, "middle")
 + T(162, 168, "one knife (GIL)", "m", 14, "middle") + T(58, 168, "pots simmer", "c", 14, "middle")),
 "Auguste Escoffier organised the professional kitchen into a brigade, and every good cook learns its lesson: work out what you're waiting for. One chef can tend ten simmering pots, because pots don't need watching while they simmer. That's <b>async</b>. Four cooks crowded around one chopping board with one knife take turns, which is <b>threads under the GIL</b>: fine for waiting on stoves, useless for chopping. Four separate kitchens chop in parallel, at the cost of four sets of equipment. That's <b>processes</b>.",
 "API calls are simmering pots: await them, thousands at once. PDF parsing is chopping: give it its own kitchens. Before choosing a tool, stand in the doorway and ask whether the cooks are waiting or working."),

"dsa": ("Young Gauss and the sum of 1 to 100", svg("The numbers 1 to 100 written forwards and backwards, each pair summing to 101",
 T(160, 60, "1 + 2 + 3 + … + 100", "w", 19, "middle") + T(160, 96, "100 + 99 + 98 + … + 1", "c", 19, "middle")
 + ''.join(f'<path class="a" d="M{x} 66 q0 12 0 14" />' for x in (88, 112, 136, 232))
 + T(160, 136, "= 100 pairs of 101", "a", 19, "middle") + T(160, 172, "÷ 2 → 5,050", "m", 22, "middle") + T(160, 200, "see the structure, skip the brute force", "w", 15, "middle")),
 "The story goes that a schoolteacher, wanting a quiet hour, told his class to add up the numbers from 1 to 100. Young Carl Friedrich Gauss handed in the answer almost at once: 5,050. He'd noticed that 1 + 100, 2 + 99, 3 + 98… always make 101, and that there are 50 such pairs. The tale may be embellished. Its lesson isn't.",
 "Every whiteboard problem is a sum from 1 to 100. Say the brute force out loud, then look for the structure that removes repeated work: two running variables instead of a sort for the silver medal (second largest), buckets bounded by n for top-k, a map plus a linked list for the LRU. Interviewers aren't hiring the adder. They're hiring the noticer."),

"walkthrough": ("The hero's journey", svg("A circle of story stages: the call, the trials, the ordeal, the return with the elixir",
 '<circle class="w" cx="160" cy="112" r="70" opacity=".6"/>'
 '<path class="a" d="M226 86 l4 12 l-12 -2"/>'
 + ''.join(f'<circle class="{c}" cx="{x}" cy="{y}" r="7"/>' for x, y, c in [(160,42,"c"),(230,112,"a"),(160,182,"m"),(90,112,"c")])
 + T(160, 28, "the call: the problem", "c", 16, "middle") + T(244, 116, "trials", "a", 16) + T(160, 205, "the ordeal: what broke", "m", 16, "middle") + T(84, 116, "the return:", "c", 16, "end") + T(84, 134, "impact", "c", 16, "end")),
 "In 1949 Joseph Campbell argued that myths across the world share one shape. A hero is called from the ordinary world, meets trials, faces a central ordeal, and returns changed, bringing an elixir home to the village. Stories with this shape are remembered, because they're how humans have always told each other what happened.",
 "Your project walkthrough is a hero's journey. The call is the business problem. The trials are data, model and loss choices, each with a trade-off. The ordeal is the thing that broke (don't hide it, it's the best part). The elixir is measured impact and what you'd do differently. Tell it in that order and the interviewer will remember it."),
}

MUSES.update({
"foundations": ("Linnaeus and the tree of methods", svg("A branching tree: supervised, unsupervised, self-supervised and reinforcement learning",
 '<path class="w" d="M160 196 V120"/>'
 '<path class="c" d="M160 120 C140 100 90 96 60 70"/><path class="a" d="M160 120 C150 90 130 70 124 44"/>'
 '<path class="m" d="M160 120 C170 90 190 70 196 44"/><path class="c" d="M160 120 C180 100 230 96 262 70"/>'
 + T(56, 62, "supervised", "c", 16, "middle") + T(124, 36, "unsupervised", "a", 16, "middle")
 + T(204, 36, "self-supervised", "m", 16, "middle") + T(268, 62, "reinforcement", "c", 16, "middle")
 + T(160, 150, "learn the features (deep)", "w", 15, "middle") + T(160, 172, "or design them (classical)", "w", 15, "middle")),
 "In 1735 Carl Linnaeus published a slim book that sorted all of nature into kingdoms, classes, orders and genera. Suddenly a naturalist meeting a strange new creature knew which questions to ask first. Machine learning needs the same family tree: is there a label (supervised)? No label (unsupervised)? A label hidden in the data itself (self-supervised)? Or only a reward for acting (reinforcement)?",
 "Deep learning isn't a new branch. It's a way of growing <em>any</em> branch, by learning the features instead of designing them. Classify the problem first, then pick the tool: interviewers want the taxonomy before the species."),
"classical": ("Plato's cave", svg("A fire casting the shadow of a three-dimensional object onto a cave wall, choosing the most informative angle",
 '<path class="a" d="M40 170 q10 -30 0 -50 q16 18 10 32 q12 -10 6 -30 q20 26 4 48 z"/>'
 '<path class="w" d="M120 90 l30 -20 l30 20 l-30 20 z M120 90 v34 l30 20 v-34 M180 90 v34 l-30 20"/>'
 '<path class="a" d="M56 140 L270 50 M56 140 L270 190" opacity=".35"/>'
 '<line class="w" x1="280" y1="30" x2="280" y2="196"/><path class="c" d="M280 70 l-16 30 l16 30 l16 -30 z" opacity=".0"/>'
 '<ellipse class="c" cx="268" cy="112" rx="10" ry="46"/>'
 + T(150, 28, "choose the wall that keeps", "w", 16, "middle") + T(150, 48, "the most of the shape", "w", 16, "middle")
 + T(268, 200, "PC1", "c", 17, "middle")),
 "In Plato's <em>Republic</em>, prisoners chained in a cave see only shadows of objects cast on the wall by a fire, and mistake them for reality. A shadow is a projection: it loses a dimension. But some walls throw a much more faithful shadow than others. Side-on, a cube looks like a square. At the right angle, its depth shows.",
 "PCA chooses the wall. Among all the ways to project high-dimensional data into fewer dimensions, it picks the directions where the shadow is widest, where the most variance survives. Like the prisoners, remember it's still a shadow: the projection can hide exactly the detail you needed."),
"fraud": ("The Red Queen's race", svg("Two figures running hard on a moving ground and staying in the same place",
 '<path class="w" d="M20 170 H300" /><path class="w" d="M30 180 h20 M80 180 h20 M130 180 h20 M180 180 h20 M230 180 h20" opacity=".5"/>'
 '<circle class="m" cx="120" cy="80" r="10"/><path class="m" d="M120 90 L114 130 M117 104 L98 116 M117 104 L138 96 M114 130 L98 166 M114 130 L132 162"/>'
 '<path class="m" d="M108 66 l6 -10 l6 8 l6 -10 l6 10" />'
 '<circle class="c" cx="200" cy="84" r="9"/><path class="c" d="M200 93 L196 130 M198 106 L180 120 M198 106 L218 98 M196 130 L182 166 M196 130 L214 160"/>'
 '<path class="a" d="M270 150 l-30 0 l8 -6 M240 150 l8 6" />'
 + T(160, 36, "running just to stay in place", "w", 18, "middle") + T(270, 136, "the ground moves", "a", 15, "middle")),
 "In Lewis Carroll's <em>Through the Looking-Glass</em> (1871), Alice runs hand in hand with the Red Queen as fast as she can, and finds they haven't moved. In this country, the Queen explains, it takes all the running you can do to keep in the same place. Evolutionary biologists borrowed the image for predators and prey locked in an arms race.",
 "Fraud models live in the Red Queen's country. Every model you ship teaches attackers what it sees, and they adapt. A fraud system that stops retraining, stops exploring and stops measuring on fresh labels isn't standing still. It's falling behind."),
"llm": ("The oracle's temperature", svg("A tripod and smoke rising; a dial from cold to hot labels the tripod's answers from literal to wild",
 '<path class="w" d="M130 176 l20 -50 l20 50 M150 126 v50" /><ellipse class="a" cx="150" cy="122" rx="28" ry="7"/>'
 '<path class="c" d="M140 112 q-10 -20 6 -34 q14 -12 2 -30 M160 112 q14 -18 0 -34 q-10 -14 8 -30" opacity=".8"/>'
 '<path class="w" d="M226 150 a40 40 0 0 1 80 0" /><line class="m" x1="266" y1="150" x2="290" y2="124"/>'
 + T(222, 170, "cold", "c", 15, "middle") + T(310, 170, "hot", "m", 15, "middle")
 + T(70, 70, "T → 0: same words", "c", 16, "middle") + T(70, 92, "T ≫ 1: riddles", "m", 16, "middle")),
 "At Delphi, the Pythia sat on a tripod above a chasm and gave Apollo's answers, famous for their ambiguity. When King Croesus asked whether to attack Persia, he was told a great empire would fall. It did: his own. Over a thousand years, the oracle survived by tuning, in effect, how literal or how loose an answer could be.",
 "Temperature is that dial. Near zero, the model always picks its top word: repeatable, safe, sometimes dull. Raise it and lower-probability words get a chance: creative, and closer to riddles. Top-k and top-p fence off the absurd. And the KV cache is the oracle's memory of everything said so far in the session."),
"multimodal": ("The Shield of Achilles", svg("A round shield whose scenes are described in lines of text radiating outwards",
 '<circle class="a" cx="110" cy="110" r="74"/><circle class="a" cx="110" cy="110" r="52" opacity=".6"/><circle class="a" cx="110" cy="110" r="22" opacity=".6"/>'
 '<circle class="w" cx="110" cy="110" r="8"/><path class="c" d="M80 140 q12 -14 24 0 q12 14 24 0" />'
 '<path class="w" d="M84 84 l8 -10 l8 10 M120 80 h18"/>'
 + ''.join(f'<line class="m" x1="{196}" y1="{y}" x2="{300}" y2="{y}" opacity=".7"/>' for y in (74, 94, 114, 134, 154))
 + '<path class="c" d="M186 110 h-6 l4 -4 M180 110 l4 4"/>'
 + T(248, 52, "image ↔ words", "m", 17, "middle") + T(110, 206, "ekphrasis", "a", 17, "middle")),
 "In Book 18 of the <em>Iliad</em>, Homer spends some 130 lines describing the shield Hephaestus forges for Achilles: cities at war and at peace, ploughed fields, a vineyard, a dance, the ocean circling the rim. The Greeks called this ekphrasis, painting a picture in words so vivid the listener sees it. Generations of artists have tried to turn the words back into a picture.",
 "Multimodal AI is ekphrasis in both directions. Captioning and VLMs turn images into words. Diffusion turns words into images. CLIP-style training is what lets the two meet: it puts the shield and Homer's lines about it at the same point in one shared space."),
"posttraining": ("Pygmalion and Eliza", svg("A figure being coached by a tutor, with phrases improving from rough to refined",
 '<circle class="w" cx="90" cy="70" r="12"/><path class="w" d="M90 82 v50 M90 96 l-20 18 M90 96 l20 18 M90 132 l-14 40 M90 132 l14 40"/>'
 '<circle class="c" cx="210" cy="66" r="12"/><path class="c" d="M210 78 v54 M210 92 l-26 -6 M210 92 l22 18 M210 132 l-14 40 M210 132 l14 40"/>'
 '<path class="m" d="M110 56 q30 -24 76 -6" stroke-dasharray="4 5"/>'
 + T(150, 30, "SFT: imitate · DPO: prefer · RL: reward", "a", 15, "middle")
 + T(90, 196, "pre-trained", "w", 16, "middle") + T(210, 196, "tutor (feedback)", "c", 16, "middle")),
 "In George Bernard Shaw's <em>Pygmalion</em> (1913), the phonetics professor Henry Higgins bets he can pass off the flower seller Eliza Doolittle as a duchess, by drilling her speech and manners until her raw talent comes out polished. In 1966 Joseph Weizenbaum named one of the first chatbots ELIZA after her.",
 "Post-training is Higgins's method. The pre-trained model already has the talent: it has read everything. SFT is imitation drills (“say it like this”). Preference tuning is “this phrasing, not that one”. Reward-based RL is a coach scoring each attempt. Shaw's warning still applies: polish can outrun substance, so check that the duchess still knows the facts."),
"memory": ("Simonides' memory palace", svg("A banquet table seen from above, each seat holding a remembered name, beside a collapsed roof",
 '<rect class="w" x="80" y="80" width="160" height="56" rx="8"/>'
 + ''.join(f'<circle class="{"a" if i in (1, 4) else "c"}" cx="{100 + 30 * i}" cy="66" r="8"/><circle class="c" cx="{100 + 30 * i}" cy="150" r="8"/>' for i in range(5))
 + '<path class="m" d="M40 40 L120 20 L170 46 M190 30 L280 24" stroke-dasharray="6 5"/>'
 + T(160, 192, "remember by place", "a", 18, "middle") + T(160, 114, "the banquet", "w", 16, "middle")),
 "The poet Simonides of Ceos stepped out of a banquet moments before the roof collapsed. The guests were crushed beyond recognition, but Simonides could name every one, because he remembered <em>where</em> each had sat. Cicero tells the story as the origin of the method of loci, the memory palace: store each memory in a place, and retrieve it by walking there.",
 "An assistant's memory works the same way. Don't replay every word ever said. Store facts in an organised place (by user, subject and time), and retrieve only what the current question walks past. The roof never comes down on the context window, and you can still name every guest."),
"resilience": ("Robert the Bruce and the spider", svg("A spider making repeated attempts to swing to a beam, with the gaps between attempts growing",
 '<line class="w" x1="30" y1="40" x2="290" y2="40"/>'
 + ''.join(f'<path class="c" d="M60 40 Q{60 + 34 * i} {120 + 6 * i} {94 + 34 * i} 40" opacity="{0.35 + 0.13 * i}"/>' for i in range(5))
 + '<circle class="a" cx="248" cy="48" r="7"/><path class="a" d="M241 48 l-8 -6 M241 52 l-8 4 M255 48 l8 -6 M255 52 l8 4"/>'
 + T(160, 170, "try again, but wait longer each time", "w", 17, "middle") + T(160, 196, "sleep = random(0, base · 2ⁿ)", "a", 16, "middle")),
 "Legend has it that Robert the Bruce, hiding in a cave after defeat, watched a spider try again and again to swing its thread to a beam. It failed six times and succeeded on the seventh, and he rode out to win back Scotland. The story is almost certainly a later embellishment, but it has taught persistence to generations of Scottish schoolchildren.",
 "Retries are the spider's lesson with one engineering amendment: don't swing again instantly. If a thousand spiders retry at the same moment, the beam breaks (the thundering herd). Back off exponentially, add jitter, give up after a few tries, and send the next spider to a different beam (fallback)."),
})

MUSES.update({
"gym": ("Milo of Croton and the calf", svg("A wrestler lifting a calf that grows, day by day, into a bull",
 ''.join(f'<g opacity="{op}"><circle class="w" cx="{x}" cy="{70}" r="8"/><path class="w" d="M{x} 78 v34 M{x} 90 l-12 -14 M{x} 90 l12 -14 M{x} 112 l-10 30 M{x} 112 l10 30"/><ellipse class="a" cx="{x}" cy="{58 - s*0.4}" rx="{12 + s * 1.3}" ry="{4 + s * 0.45}"/><path class="a" d="M{x-8-s} {60} v{6+s*0.6} M{x+8+s} {60} v{6+s*0.6}"/><circle class="a" cx="{x+14+s*1.5}" cy="{54 - s*0.5}" r="{3 + s*0.25}"/></g>' for x, s, op in [(50, 2, .5), (125, 6, .7), (200, 10, .85), (275, 14, 1)])
 + T(160, 182, "a little heavier every day", "w", 17, "middle") + T(160, 202, "progressive overload", "a", 15, "middle")),
 "Ancient writers tell of Milo of Croton, the six-time Olympic wrestler, who as a boy lifted a newborn calf onto his shoulders, then lifted it again every day as it grew, until he could carry a full-grown bull. The tale is probably legend, but it gave strength training its oldest principle: progressive overload.",
 "Coding rounds are won the same way. Don't cram 350 problems the week before. Lift one calf a day: implement it from scratch, test it, re-lift the ones that beat you 48 hours later. By interview day the bull doesn't feel heavy."),
"casebook": ("Vitruvius: firmness, commodity, delight", svg("A classical temple front with three columns labelled strong, useful, delightful",
 '<path class="w" d="M40 70 L160 30 L280 70 Z"/><line class="w" x1="40" y1="76" x2="280" y2="76"/><line class="w" x1="30" y1="176" x2="290" y2="176"/>'
 + ''.join(f'<line class="{c}" x1="{x}" y1="80" x2="{x}" y2="172"/><line class="{c}" x1="{x+14}" y1="80" x2="{x+14}" y2="172"/>' for x, c in [(70, "c"), (153, "a"), (236, "m")])
 + T(77, 198, "firm: reliable", "c", 15, "middle") + T(160, 198, "useful: metrics", "a", 15, "middle") + T(243, 198, "delight: UX", "m", 15, "middle")),
 "Two thousand years ago the Roman architect Vitruvius wrote that every building must have <em>firmitas, utilitas, venustas</em>: it must stand up, serve its purpose, and please the people who use it. Architects have argued about the balance ever since, but nobody has improved on the checklist.",
 "A system design answer needs the same three columns. Firmness: it scales, fails gracefully and is monitored. Commodity: it optimises a metric that serves the business. Delight: users get fast, trustworthy, cited answers. Leave out a column and the temple leans."),
"breadth": ("Diderot's Encyclopédie", svg("Rows of book spines branching from a tree of knowledge",
 '<path class="w" d="M160 190 V110 M160 110 C130 90 90 90 70 60 M160 110 C160 80 160 60 160 40 M160 110 C190 90 230 90 250 60"/>'
 + T(70, 50, "memory", "c", 16, "middle") + T(160, 32, "reason", "a", 16, "middle") + T(250, 50, "imagination", "m", 16, "middle")
 + ''.join(f'<rect class="{c}" x="{x}" y="150" width="10" height="34" rx="2"/>' for x, c in zip(range(30, 300, 14), ["c", "a", "m", "w"] * 6) if not 140 < x < 180)),
 "Between 1751 and 1772, Denis Diderot and Jean le Rond d'Alembert published the <em>Encyclopédie</em>: tens of thousands of articles, from philosophy to the trades, organised by a tree of knowledge with three great branches (memory, reason and imagination) and linked by cross-references. It aimed to change the common way of thinking by making knowledge findable.",
 "The breadth round is a miniature encyclopedia examination. You don't need every article by heart, but you need the tree in your head (which branch is this question on?) and a crisp entry for each: what it is, why it works, when it doesn't. Then the cross-references (“see Chapter 9”) carry you into depth."),
})
