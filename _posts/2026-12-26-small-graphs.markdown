---
layout:     post
title:      "Small Graphs as Units of Analysis"
subtitle:   "From molecular structures to time series and knowledge graphs"
date:       2026-12-26 12:00:00
author:     "Graph AI Studio"
header-img: "img/small-graphs-soft.jpg"
published:  true
---
<style>
.sg4 figure{margin:32px 0}
.sg4 svg,.sg4 img{display:block;width:100%;height:auto}
.sg4 svg{background:#faf5eb;font:bold 22px Arial,sans-serif;text-anchor:middle}
.sg4 figcaption{font:16px/1.5 Georgia,serif;color:#495f72;margin:10px 0}
.sg4 #sg4-show:not(:checked) ~ svg text[fill="white"]{display:none}
.sg4 label,.sg4 summary{cursor:pointer;font:600 16px/1.5 Arial,sans-serif;color:#116467}
.sg4 .years svg{margin-top:12px}
.sg4 .years .answer{display:none}
.sg4 #sg4-show:checked ~ .answer{display:block}
.sg4 .years .answer{border-left:3px solid #116467;padding:2px 0 2px 16px;margin:18px 0 0}
.sg4 .years .answer p{margin:.65em 0}
@media print{.sg4 .years .answer{display:block}}
.sg4 aside{border-left:4px solid #ce862b;padding-left:1em}
.sg4 details{background:#f3f7f6;padding:20px}
.sg4 ol{padding-left:1.3em}.sg4 li{margin-top:12px}
.sg4 section{margin-top:22px;border-top:1px solid #d3dada;padding-top:20px}
.sg4 section h3{margin-top:6px}
.sg4 small{font:700 14px/1.5 Arial,sans-serif;color:#943817}
.sg4 a{color:#116467;text-decoration:underline;text-underline-offset:3px}
@media print{.sg4 figure,.sg4 section{break-inside:avoid}.sg4 label,.sg4 input{display:none}.sg4 svg text{display:block!important}}
.sg4 .guide{font:600 16px/1.8 Arial,sans-serif;padding:14px 0;border-block:1px solid #cedbda}
.sg4 .question{font:bold 1.2em/1.25 Arial,sans-serif;color:#193957;margin:2em 0 .45em}
.sg4 h4{font:700 1em/1.35 Arial,sans-serif;margin:7px 0}
.sg4 section p{margin:8px 0;font-size:.94em}
.sg4 section,.sg4 h2{scroll-margin-top:70px}
.sg4 section:target{background:#fbf5e7;padding:14px}
.sg4 summary{line-height:1.45}
.sg4 input[type=checkbox]{width:18px;height:18px;vertical-align:middle}
.sg4 details{margin:24px 0}
.sg4 svg{height:auto}

.sg4 .eq{padding:.7em .85em;background:#f1f6f6;color:#153b50;border-left:3px solid #116467;font:clamp(16px,2.3vw,21px)/1.7 Georgia,serif;overflow-wrap:anywhere}
.sg4 .eq sub{font-size:.73em;vertical-align:sub;bottom:auto}
.sg4 #sliding{scroll-margin-top:75px}
 .sg4 iframe{display:block;width:100%;border:0;margin:0}
.sg4 .finding{border-left:4px solid #137472;background:#f2f8f7;color:#17374a;padding:1em 1.15em;margin:1.25em 0}
.sg4 .finding p{margin:0 0 .6em}.sg4 .finding p:last-child{margin:0}
.sg4 .eq{line-height:1.75}.sg4 figure img{max-width:100%}
.sg4 h2,.sg4 h3{scroll-margin-top:75px}
@media(max-width:500px){.sg4 details{padding:12px}.sg4 .eq{font-size:15px;padding:10px 6px}.sg4 figcaption{font-size:15px}}
</style>
<div class="sg4" markdown="1">

## Small Graphs
{: #molecules}

Molecular property prediction is one of the most established applications of small graphs. Atoms are nodes, chemical bonds are edges, and each molecule forms an individual graph.

<figure><img src="{{ site.baseurl }}/img/molecules.jpg" alt="Ethanol has a carbon–carbon bond. In dimethyl ether oxygen connects the carbons." width="750" />
<figcaption>In ethanol, oxygen bonds to carbon and hydrogen. In dimethyl ether, it bonds to both carbon atoms.</figcaption></figure>

Ethanol and dimethyl ether have the same molecular formula, C₂H₆O. Their atoms are connected differently, and the two substances have different physical properties. At room temperature and ordinary atmospheric pressure, ethanol is a liquid and dimethyl ether is a gas.

In a molecular dataset, **an entire graph serves as one observation**. Across thousands of molecules, we can study how differences in their internal structures relate to differences in their properties.

In our studies, we explored how we could extend this approach to climate data, EEG signals, financial time series and knowledge graphs.

## From individual relationships to small graphs

In our [previous post](https://sparklingdataocean.com/2026/11/04/relationship_why/), we discussed relationships as units of analysis. Small graphs allow us to study collections of relationships together.

Two people may each have twenty friends. In one circle, all twenty know each other. In the other, they form five separate groups of four. Counting friends gives us the same result. Representing each circle as a small graph allows us to compare the structure of social neighborhoods across a population.

<nav class="guide" aria-label="Article sections"><a href="#forms">Three graph types</a> · <a href="#earth">Graph density</a> · <a href="#compare">Compare years</a> · <a href="#vectors">City embeddings</a> · <a href="#bridge">One link</a> · <a href="#research">Studies</a></nav>

## How we construct small graphs
{: #forms}

In our research, we explored three ways to construct collections of small graphs.

<div style="overflow-x:auto" markdown="0">
<table style="width:100%;text-align:left;border-spacing:8px">
<thead><tr><th scope="col">Approach</th><th scope="col">Unit of analysis</th><th scope="col">Applications</th></tr></thead>
<tbody>
<tr><th scope="row">Single graphs</th><td>An individual object</td><td>Cities, EEG trials</td></tr>
<tr><th scope="row">Sliding graphs</th><td>A time interval</td><td>EEG signals, financial markets</td></tr>
<tr><th scope="row">Local subgraphs</th><td>A neighborhood in a larger graph</td><td>Text, knowledge graphs</td></tr>
</tbody></table>
</div>

### 1. Single graphs for individual objects

In a collection of short stories, we can build one graph per story by connecting characters who speak to each other. We can then compare how characters interact across stories.

<figure><img src="{{ site.baseurl }}/img/one-story.jpg" alt="Six conversations in scenes A through F combine into a single six-character network." width="750" />
<figcaption>Letters identify scenes and numbers identify characters. The conversation between characters 3 and 4 connects the two groups in the graph for the story.</figcaption></figure>

In our [EEG study](https://sparklingdataocean.com/2023/05/08/classGraphEeg/), we connected electrodes with similar signals within each trial. In our [climate study](https://sparklingdataocean.com/2023/02/11/cityTempGNNgraphs/), we connected years with similar temperature profiles within each city.

#### Graph density and geographical distribution

We used daily temperatures from 1980 through 2019 for 1,000 of the world’s largest cities. For each city, we represented a year by a vector of daily temperatures and calculated the cosine similarity between each pair of annual profiles.

<figure><img src="{{ site.baseurl }}/img/city-graphs-icann.jpg" alt="Málaga has many links between years. In Orenburg most visible links radiate from the added node 40." width="750" />
<figcaption>City graphs from <a href="#icann">ICANN 2023</a>, figures 1 and 2. Nodes 0–39 represent years. Node 40 is a virtual node added to connect every year to the model’s graph.</figcaption></figure>

<p id="earth">For 40 years we have 780 possible pairs. We calculate <strong>graph density</strong> by dividing the number of connected pairs by 780. We exclude the virtual node and its connections from this calculation.</p>

When we connect years with cosine similarity greater than 0.975, all 780 pairs are connected in Málaga and none are connected in Orenburg. The map shows the geographical distribution of graph density for different similarity thresholds.

<figure><iframe title="Explore the density of 1,000 city graphs" loading="lazy" height="625" onload="const d=this.contentDocument;if(d){const m=d.querySelector('main');if(m){const resize=()=>{if(m.offsetHeight)this.style.height=Math.ceil(m.getBoundingClientRect().height+4)+'px'};resize();new ResizeObserver(resize).observe(m)}}" src="{{ site.baseurl }}/assets/small-graphs/earth_explorer.html"></iframe>
<figcaption>Each point represents a city. Yellow indicates a complete graph and purple indicates a graph with no connections between years. The slider controls the similarity threshold. <a target="_blank" rel="noopener" href="{{ site.baseurl }}/assets/small-graphs/earth_explorer.html">Open the density map</a></figcaption></figure>

In a separate comparison, subtracting each year’s mean temperature increased Orenburg’s graph from zero to **687 connections**. Málaga went from 780 to 778. Graph density depends on how we measure similarity.

<details markdown="0"><summary>How we compared annual profiles before and after centering</summary>
<p>Two years may have similar seasonal patterns even when temperatures are consistently higher in one year. To study how the annual temperature level affects our comparison, we repeated the analysis after subtracting each year’s mean from its daily temperatures.</p>
<p>In this experiment we held the total number of connections constant. We selected the 390,000 most similar pairs of years across all cities before centering and selected the same number again after centering. Each selection had its own similarity threshold.</p>
<p>After centering, 164 cities lost all 780 connections. High density alone gives us insufficient evidence to conclude that a city’s climate is stable.</p>
<p><a href="{{ site.baseurl }}/assets/small-graphs/normalization_explorer.html" target="_blank" rel="noopener">Explore the same records under different temperature scales and adjustments</a></p></details>

### 2. Sliding graphs for time intervals
{: #sliding}

One graph per EEG trial allows us to compare trials. To study changes within a trial, we construct a sequence of overlapping graphs and retain the time interval each graph represents.

<figure><img src="{{ site.baseurl }}/img/window.jpg" alt="Eight observations produce five overlapping windows of four. Graph 1 uses nodes 1, 2 and 3. Graph 2 uses nodes 3, 4 and 5." width="750" />
<figcaption>Each row is a window of four observations and becomes one node. The first graph takes nodes 1–3. The next takes nodes 3–5. They share node 3.</figcaption></figure>

<details markdown="0"><summary>Calculating the number of nodes and sliding graphs</summary>
<p>For a series of length <em>N</em>, we move a window of <em>W</em> observations by <em>S</em> observations at a time. Each window becomes a node. We group <em>G</em> consecutive nodes into a graph and advance by <em>S</em><sub>g</sub> nodes. We count only complete windows and groups.</p>

<div class="eq"><strong>Number of nodes</strong><br />
<em>N</em><sub>nodes</sub> = ⌊(<em>N</em> − <em>W</em>) / <em>S</em>⌋ + 1<br />
<strong>Number of graphs</strong><br />
<em>N</em><sub>graphs</sub> = ⌊(<em>N</em><sub>nodes</sub> − <em>G</em>) / <em>S</em><sub>g</sub>⌋ + 1</div>
</details>

We connect nodes with similar profiles. Aligning the resulting graph embeddings in time allows us to follow changes in [EEG recordings](https://sparklingdataocean.com/2025/01/25/slidingWindowGraph-EEG/) and compare [market and sector behavior](https://sparklingdataocean.com/2026/01/26/slidingWindowGraphFIN/) over corresponding intervals.

### 3. Local subgraphs within a larger graph

In the same story, we can build a graph around each character. We include their conversation partners and the conversations among them. Two neighborhoods can share several conversations.

<figure><img src="{{ site.baseurl }}/img/local-story.jpg" alt="Character 3 and neighbors 1, 2 and 4 remain, including the link between 1 and 2." width="750" />
<figcaption>Character 3 spoke to 1, 2 and 4. We keep the conversation between 1 and 2 as well. Characters 5 and 6 fall outside this neighborhood.</figcaption></figure>

In our study of [articles about modern artists](https://sparklingdataocean.com/2023/07/07/knowledgeGraph4NlpGnn2/), we selected words that frequently appeared on shortest paths between other words. For each selected word, we included its immediate neighbors and their neighbors. This gave us a collection of local contexts within each document.


## What we compare across graphs
{: #compare}

The same 40 years appear in every city graph. We can therefore compare both the shape of the graphs and the specific pairs of years they connect.

In this six-year example, both city graphs consist of two triangles. The year labels reveal how differently the connections are distributed over time.

<figure class="years" markdown="0"><input id="sg4-show" type="checkbox" /> <label for="sg4-show">Show the year numbers</label>
<svg viewBox="0 0 660 260" role="img" aria-label="City A and City B"><line x1="120.0" y1="182.7" x2="78.0" y2="110.0" stroke="#126d70" stroke-width="4"/><line x1="120.0" y1="182.7" x2="120.0" y2="37.3" stroke="#126d70" stroke-width="4"/><line x1="78.0" y1="110.0" x2="120.0" y2="37.3" stroke="#126d70" stroke-width="4"/><circle cx="120.0" cy="182.7" r="19" fill="#126d70"/><text x="120.0" y="189.7" fill="white">1</text><circle cx="78.0" cy="110.0" r="19" fill="#126d70"/><text x="78.0" y="117.0" fill="white">2</text><circle cx="120.0" cy="37.3" r="19" fill="#126d70"/><text x="120.0" y="44.3" fill="white">3</text><line x1="204.0" y1="37.3" x2="246.0" y2="110.0" stroke="#aa4528" stroke-width="4"/><line x1="204.0" y1="37.3" x2="204.0" y2="182.7" stroke="#aa4528" stroke-width="4"/><line x1="246.0" y1="110.0" x2="204.0" y2="182.7" stroke="#aa4528" stroke-width="4"/><circle cx="204.0" cy="37.3" r="19" fill="#aa4528"/><text x="204.0" y="44.3" fill="white">4</text><circle cx="246.0" cy="110.0" r="19" fill="#aa4528"/><text x="246.0" y="117.0" fill="white">5</text><circle cx="204.0" cy="182.7" r="19" fill="#aa4528"/><text x="204.0" y="189.7" fill="white">6</text><text x="162" y="237" fill="#193957">City A</text><line x1="456.0" y1="182.7" x2="456.0" y2="37.3" stroke="#126d70" stroke-width="4"/><line x1="456.0" y1="182.7" x2="582.0" y2="110.0" stroke="#126d70" stroke-width="4"/><line x1="456.0" y1="37.3" x2="582.0" y2="110.0" stroke="#126d70" stroke-width="4"/><circle cx="456.0" cy="182.7" r="19" fill="#126d70"/><text x="456.0" y="189.7" fill="white">1</text><circle cx="456.0" cy="37.3" r="19" fill="#126d70"/><text x="456.0" y="44.3" fill="white">3</text><circle cx="582.0" cy="110.0" r="19" fill="#126d70"/><text x="582.0" y="117.0" fill="white">5</text><line x1="414.0" y1="110.0" x2="540.0" y2="37.3" stroke="#aa4528" stroke-width="4"/><line x1="414.0" y1="110.0" x2="540.0" y2="182.7" stroke="#aa4528" stroke-width="4"/><line x1="540.0" y1="37.3" x2="540.0" y2="182.7" stroke="#aa4528" stroke-width="4"/><circle cx="414.0" cy="110.0" r="19" fill="#aa4528"/><text x="414.0" y="117.0" fill="white">2</text><circle cx="540.0" cy="37.3" r="19" fill="#aa4528"/><text x="540.0" y="44.3" fill="white">4</text><circle cx="540.0" cy="182.7" r="19" fill="#aa4528"/><text x="540.0" y="189.7" fill="white">6</text><text x="498" y="237" fill="#193957">City B</text></svg><figcaption>Each dot represents a year. Lines that cross without a dot have no connection there. Reveal the years, then count the links between consecutive years.</figcaption>
<div class="answer"><p>In City A, four of the five pairs of consecutive years are connected. In City B, none are connected. The two graphs have the same topology, but the connections describe different temporal patterns.</p>
<p>Only two pairs, 1–3 and 4–6, are connected in both cities. Ten distinct pairs are connected in at least one city. The <strong>Jaccard similarity</strong> of the two edge sets is 2/10, or 0.2. This comparison depends on the correspondence between years in the two graphs.</p></div></figure>

## GNN Graph Classification and pre-final vectors
{: #vectors}

In GNN Graph Classification, a graph neural network learns to predict a class for an entire graph. Predicting whether a molecule has a particular property is a typical application.

In our climate study, we trained the model to distinguish two groups of cities defined by their distance from the equator. **Our objective was to extract the vector that the model passes to its final classification layer.** We call it the *pre-final vector*.

Two cities assigned to the same class can have quite different vectors. In our [2024 study of pre-final vectors](#prefinal), we used these differences to identify similar cities and construct a network of city graphs.

### From small graphs to a graph of cities

We extracted a 32-dimensional pre-final vector for each of the 1,000 city graphs and calculated cosine similarities for all 499,500 pairs of vectors.

For this experiment, we connected years with cosine similarity at or above 0.90. In 833 cities, including Málaga and Tangier, all 780 pairs of years were connected. For these cities, differences among the vectors reflect differences in their average temperature profiles.

<details markdown="0"><summary>What the model retains when all years are connected</summary>
<p>The model used 365 Celsius values per year. A virtual node held the mean profile of all 40 years. With self-loops, each node in a complete graph received all 41 profiles with equal weights. Adding the mean profile to the average leaves it unchanged.</p>
<p>For these cities, the first aggregation step removed the distinctions among individual years. The cosine similarities determined which edges were present. Their magnitudes did not enter the aggregation as edge weights. To estimate how much the connections contributed to classification, we would need a controlled comparison with a model using the temperature profiles alone.</p></details>

We can now study relationships at two levels.

- **Within cities**, we compare individual years using their daily temperatures.
- **Across cities**, we compare entire graphs using their pre-final vectors.

The map initially shows the 8,479 most similar pairs of cities, about 1.7% of all pairs. The corresponding similarity threshold is approximately 0.9995.

<figure><iframe title="Compare cities using their learned graph vectors" loading="lazy" height="780" onload="const d=this.contentDocument;if(d){const m=d.querySelector('main');if(m){const resize=()=>{if(m.offsetHeight)this.style.height=Math.ceil(m.getBoundingClientRect().height+4)+'px'};resize();new ResizeObserver(resize).observe(m)}}" src="{{ site.baseurl }}/assets/small-graphs/city_graph_explorer.html"></iframe>
<figcaption>“My group” shows the connected component containing Málaga. The slider changes the number of links between cities. <a target="_blank" rel="noopener" href="{{ site.baseurl }}/assets/small-graphs/city_graph_explorer.html">Open the city network</a></figcaption></figure>

## Similarity and connectivity
{: #bridge}

With 8,479 links, Málaga belongs to a connected component of 356 cities and Tangier to another of 478. This is the last point in the ranking at which the two cities belong to separate components.

The median absolute latitude is approximately 36° in the component containing Málaga and 18° in the component containing Tangier. Since we used distance from the equator to define the training labels, the geographical separation may partly reflect the classification task.

The next pair in the ranking connects **Porto, Portugal, and Tripoli, Libya**. With 8,480 links, the two components become one.

<figure><iframe title="Add or remove the Porto–Tripoli link" loading="lazy" height="640" onload="const d=this.contentDocument;if(d){const m=d.querySelector('main');if(m){const resize=()=>{if(m.offsetHeight)this.style.height=Math.ceil(m.getBoundingClientRect().height+4)+'px'};resize();new ResizeObserver(resize).observe(m)}}" src="{{ site.baseurl }}/assets/small-graphs/one_link.html"></iframe>
<figcaption>The orange curve identifies the connection between Porto and Tripoli. The two views show the network immediately before and after we include this pair. <a target="_blank" rel="noopener" href="{{ site.baseurl }}/assets/small-graphs/one_link.html">Open the bridge experiment</a></figcaption></figure>

Málaga still has four direct neighbors and Tangier still has six. Yet we can now follow a path from Málaga to Tangier through Marrakech, San Jose in California, Mexicali in Mexico, Porto and Tripoli.

The direct Málaga–Tangier pair ranks approximately 46,600th by similarity. A chain of close matches connects the two cities long before we lower the threshold enough to connect them directly.

<details markdown="0"><summary>Connectivity across the two components</summary>
<p>Each of the 356 cities in the first group can now reach all 478 in the second. That creates a path for <strong>356 × 478 = 170,168 pairs of cities</strong> that previously had no way to reach each other. Only Porto and Tripoli gained a direct link.</p>
<p>As we keep adding links in order of similarity, Porto–Tripoli remains the only bridge between the two original groups for about 1,600 more links. The next crossing connects Valletta and Tripoli.</p>
<p>The 8,479 and 8,480 counts come from the original vectors at full precision. The later ranks are estimates from the compact vectors stored in the map.</p></details>

## Small graphs as units of analysis

In a molecule, chemical bonds determine which atoms are connected. In our studies, we choose the boundaries of each observation and the relationships we include.

A small graph can represent forty years of temperatures in a city, a short interval of brain activity, a period of market behavior or a neighborhood of words in a document. We can compare their structures within each collection and learn a vector representation for each graph.

Just as we compare molecules by the arrangement of their atoms, we can compare cities by the relationships among their years. We can then change the scale of our analysis. **The graph that represents forty years of relationships within a city becomes a single node in a network of cities.**

## Published Research and Conference Presentations
{: #research}

<h3 class="question">Single graphs</h3>
<section id="icann"><small>2023 · ICANN · Crete · Published 2023</small>
<h4>GNN Graph Classification Method to Discover Climate Change Patterns</h4>
<p><a href="https://www.researchgate.net/publication/374090584_GNN_Graph_Classification_Method_to_Discover_Climate_Change_Patterns">ResearchGate — Free full text</a> · <a href="https://link.springer.com/chapter/10.1007/978-3-031-44216-2_32">Official publication — Springer Nature</a></p></section>
<section id="complex"><small>2023 · Complex Networks · Menton · Published 2024</small>
<h4>Enhancing Time Series Analysis with GNN Graph Classification Models</h4>
<p><a href="https://www.researchgate.net/publication/378323215_Enhancing_Time_Series_Analysis_with_GNN_Graph_Classification_Models">ResearchGate — Free full text</a> · <a href="https://link.springer.com/chapter/10.1007/978-3-031-53468-3_3">Official publication — Springer Nature</a></p></section>
<section id="prefinal"><small>2024 · MLG Europe</small>
<h4>Utilizing Pre-Final Vectors from GNN Graph Classification for Enhanced Climate Analysis</h4>
<p><a href="https://www.researchgate.net/publication/398467077_Utilizing_Pre-Final_Vectors_from_GNN_Graph_Classification_for_Enhanced_Climate_Analysis">ResearchGate — Free full text</a> · <a href="https://mlg-europe.github.io/2024/papers/122/CameraReady/Utilizing_Pre_Final_Vectors_from_GNN_Graph_Classification_for_Enhanced_Climate_Analysis__Camera_Ready.pdf">Official workshop paper — MLG Europe (PDF)</a></p></section>

<h3 class="question">Sliding graphs</h3>
<section id="bi"><small>2025 · Brain Informatics · Bari · Published 2026</small>
<h4>Time Aligned Sliding Graph Embeddings for Dynamic Time Series Analysis</h4>
<p><a href="https://www.researchgate.net/publication/408443488_Time_Aligned_Sliding_Graph_Embeddings_for_Dynamic_Time_Series_Analysis">ResearchGate — Free full text</a> · <a href="https://link.springer.com/chapter/10.1007/978-981-95-9575-4_3">Official publication — Springer Nature</a></p></section>
<section id="midas"><small>2026 · MIDAS workshop at ECML PKDD · Naples · Presented, publication pending</small>
<h4>Monitoring Market Relationship Shifts with Time-Aligned Sliding-Graph Embeddings</h4>
<p><a href="https://www.linkedin.com/posts/elena-alex-romanova_monitoring-market-relationship-shifts-with-activity-7504211015639855104-1w81">Presentation summary — LinkedIn</a> · <a href="https://sparklingdataocean.com/2026/01/26/slidingWindowGraphFIN/">Related research — Sparkling Data Ocean</a></p></section>

<h3 class="question">Local subgraphs</h3>
<section id="fruct"><small>2024 · FRUCT 35 · Tampere · Published 2024</small>
<h4>Enhancing NLP through GNN-Driven Knowledge Graph Rewiring and Document Classification</h4>
<p><a href="https://www.researchgate.net/publication/380675422_Enhancing_NLP_through_GNN-Driven_Knowledge_Graph_Rewiring_and_Document_Classification">ResearchGate — Free full text</a> · <a href="https://ieeexplore.ieee.org/document/10516410/">Official publication — IEEE Xplore</a></p></section>
<p class="guide"><a href="#molecules">Back to the opening</a> · <a href="#earth">Explore density</a> · <a href="#bridge">Try the one-link experiment</a></p>
</div>
