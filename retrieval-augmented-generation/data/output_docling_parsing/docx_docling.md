**THE EVOLUTION OF**

**Artificial Intelligence**

*From logic machines to autonomous agents: eight decades of ideas, winters and breakthroughs*

## Overview

Artificial intelligence is often discussed as if it began in late 2022. It did not. The field is roughly eighty years old, and its trajectory has been anything but smooth: three periods of rapid progress separated by two prolonged funding collapses known as the AI winters. Understanding that shape matters, because the forces that produced each swing are still operating today.

This paper walks through seven eras, from the first mathematical model of a neuron to present-day generative systems and agents. Across all of them a single pattern holds. Progress arrives when one of three inputs changes: the compute available to researchers, the data available to train on, or the algorithms available to learn with. Almost every apparent breakthrough is a case of an older idea finally meeting the conditions it needed.

## 1. Foundations, 1943 to 1956

The intellectual groundwork for AI predates usable hardware by more than a decade. In 1943 Warren McCulloch and Walter Pitts published a mathematical model of the neuron, showing that networks of simple threshold units could compute logical functions. It was a claim about computation rather than biology, and it established the possibility that reasoning might be mechanised.

In 1950 Alan Turing published “Computing Machinery and Intelligence”, which sidestepped the unanswerable question of whether machines can think and replaced it with an operational test of behaviour. The paper also anticipated most of the standard objections to machine intelligence that are still raised today, along with the idea that a machine might be taught rather than fully programmed.

The field acquired its name at the 1956 Dartmouth summer workshop, convened by John McCarthy with Marvin Minsky, Claude Shannon and Nathaniel Rochester. The proposal assumed that a small group working for two months could make significant progress on language, abstraction and self-improvement. That assumption was wrong, and it set the template for a recurring problem: capability consistently arrives later than the promise made for it.

## 2. The symbolic era, 1956 to 1974

The two decades after Dartmouth are usually called the golden years. The dominant hypothesis was that intelligence is symbol manipulation, so intelligent behaviour could be produced by searching a space of symbolic states. Programs such as the Logic Theorist and the General Problem Solver proved theorems and solved puzzles. ELIZA sustained the appearance of therapeutic conversation with pattern matching alone. SHRDLU followed complex natural language instructions inside a world of coloured blocks.

In parallel, Frank Rosenblatt's perceptron demonstrated a system that learned from examples rather than following written rules. In 1969 Minsky and Papert published a formal analysis of what single-layer perceptrons could not represent. The mathematics was correct and limited in scope, but its practical effect was to push funding and attention away from neural approaches for over a decade.

Funding in this period was generous and loosely tied to milestones. The results, though genuinely impressive, held only inside carefully constructed domains. Two problems proved fatal. Search spaces grew combinatorially with problem size, so techniques that worked on toy problems became intractable on real ones. And the knowledge these systems needed had to be written by hand, which no team could do at the scale the real world demanded.

## 3. Expert systems and the two winters, 1974 to 1993

The first winter began in the mid-1970s. In the United Kingdom the 1973 Lighthill report concluded that the field had not delivered against its claims, and government support was withdrawn from most British university programmes. In the United States, agencies moved toward funding directed projects with defined deliverables rather than open-ended research. Machine translation and speech understanding programmes were among the casualties.

A commercial revival followed in the early 1980s around expert systems: programs that captured a specialist's decision rules in a narrow domain. These worked. DEC's XCON configured computer orders and reportedly saved the company tens of millions of dollars a year, and hundreds of large firms built comparable systems. Japan's Fifth Generation project and the American Strategic Computing Initiative committed substantial national funding.

The second winter, from roughly 1987 to 1993, followed when the limits of that approach became clear. Rule bases were expensive to build and harder to maintain, since each new case required an expert to write another rule and check it against the rest. The systems could not learn from experience and failed unpredictably at the edges of their domains. When general workstations overtook specialised Lisp machines, the hardware market underpinning the industry collapsed within a year.

Both winters ran the same script, and it is worth stating plainly:

- A narrow technical success is generalised into a broad claim about capability.
- Funding arrives ahead of the capability, on the strength of the claim.
- Deployment exposes the gap between demonstration and reliable operation.
- Support is withdrawn sharply, and useful work stalls alongside the overreach.

## 4. The statistical turn, 1993 to 2011

The field's recovery came from a change of method rather than a change of ambition. Instead of encoding expertise as rules, researchers estimated it from data using probabilistic models. Bayesian networks, hidden Markov models and support vector machines gave systems a principled way to reason under uncertainty and to improve as more examples arrived.

Three conditions made this practical. Processors kept getting faster; storage became cheap; and the web produced digitised text, images and behavioural logs at a volume no earlier generation had access to. Statistical machine translation, spam filtering, credit scoring, speech recognition and search ranking all moved quietly into production during this period, usually without being described as artificial intelligence at all.

The symbolic tradition also produced one landmark. In 1997 IBM's Deep Blue defeated Garry Kasparov using specialised hardware, deep search and encoded chess knowledge. It demonstrated that a machine could exceed the best human performance in a demanding domain, while also making clear how narrow that achievement was.

Meanwhile the techniques that would define the next era matured largely out of view. Backpropagation, convolutional networks and long short-term memory units were all published in the 1980s and 1990s. They were correct and, at the time, not competitive, because the hardware and labelled data they needed did not yet exist.

## 5. Deep learning, 2012 to 2016

In 2012 a deep convolutional network known as AlexNet won the ImageNet classification challenge, cutting the top-5 error rate from about 26 percent to roughly 16 percent in a single year. The margin was large enough that the result reorganised the entire computer vision field within about two years.

What made it work was not a new theory. It was GPUs, which made training deep networks on large image sets tractable; ImageNet itself, which supplied over a million labelled examples; and practical refinements such as rectified linear units and dropout. The pattern from the previous section repeats exactly: an existing algorithm became viable when compute and data caught up with it.

The technique generalised quickly. Speech recognition error rates fell sharply, machine translation moved from phrase-based statistical systems to neural ones, and in 2016 AlphaGo's defeat of Lee Sedol combined deep networks with reinforcement learning and tree search in a game long treated as out of reach. By the end of this period, most production AI systems in large technology companies were neural.

## 6. Transformers and foundation models, 2017 to 2021

The 2017 paper that introduced the transformer removed recurrence from sequence modelling and relied on self-attention instead. This mattered for a practical reason as much as a conceptual one: without sequential dependencies, training could be parallelised efficiently across large clusters, and long-range context became tractable.

BERT and the early GPT models then established a new working pattern. A single model is pre-trained on a very large unlabelled corpus, then adapted to specific tasks with comparatively little labelled data. This displaced the previous norm of designing a bespoke architecture per task and improved results across nearly all of natural language processing.

By 2020, empirical scaling laws showed that performance improved predictably with model size, dataset size and compute. GPT-3 demonstrated that a sufficiently large model could perform new tasks from a few examples in its prompt, with no gradient updates at all. The economics shifted accordingly: one very expensive pre-training run, then cheap adaptation across many downstream uses. The term “foundation model” entered use in 2021 to describe exactly this arrangement.

## 7. Generative AI and agents, 2022 to the present

The release of ChatGPT in late 2022 did not introduce a new capability so much as put an existing one in front of the general public through a conversational interface. Instruction tuning and reinforcement learning from human feedback had made the underlying models usable by non-specialists, and adoption was faster than for any prior software category.

Three developments have defined the years since. Multimodality: text, images, audio, video and code are now handled within a single model family rather than by separate specialised systems. Agentic behaviour: models call tools, retrieve documents, write and execute code, and carry out multi-step plans, which moves them from answering questions toward completing tasks. And open-weight competition: capable models released for local deployment have shifted parts of the market away from a small number of API providers.

## 8. Selected milestones

| Year   | Milestone                   | Why it mattered                                                         |
|--------|-----------------------------|-------------------------------------------------------------------------|
| 1943   | McCulloch & Pitts neuron    | Shows that networks of threshold units can compute logical functions    |
| 1950   | Turing's imitation game     | Replaces “can machines think” with an operational behavioural test      |
| 1956   | Dartmouth workshop          | Names the field and sets a two-decade symbolic research agenda          |
| 1969   | Perceptrons critique        | Exposes the linear limits of single-layer networks; funding shifts away |
| 1973   | Lighthill report            | Triggers the first winter by questioning delivery against promises      |
| 1980s  | Expert systems              | Rule-based systems reach commercial deployment, then prove brittle      |
| 1986   | Backpropagation popularised | Makes multi-layer networks trainable in principle                       |
| 1997   | Deep Blue defeats Kasparov  | Search plus domain knowledge beats a world champion                     |
| 2012   | AlexNet on ImageNet         | GPU-trained deep network cuts error by roughly ten points               |
| 2017   | The transformer             | Self-attention replaces recurrence and unlocks parallel training        |
| 2020   | Scaling laws and GPT-3      | Few-shot prompting emerges from scale alone                             |
| 2022   | ChatGPT                     | General-purpose generation reaches mainstream users                     |
| 2023–  | Multimodality and agents    | Tool use, retrieval and planning move models toward task execution      |

## 9. Open problems

The current era has its own version of the deployment gap that ended earlier ones. Four issues dominate practical work.

### Reliability

Generative models produce fluent output that can be confidently wrong, and they fail silently rather than raising an error. In regulated or high-stakes workflows this shifts the engineering burden onto verification, retrieval grounding and human review, which is where most of the real integration cost now sits.

### Evaluation

Benchmarks saturate faster than the community can replace them, and contamination between training corpora and test sets is difficult to rule out. Measuring whether a system is genuinely better for a given use, rather than better at a public leaderboard, remains largely unsolved.

### Cost, energy and access

Frontier training runs are capital-intensive and concentrated among a few organisations. Inference at population scale carries a continuing energy and hardware footprint, and cost per task, not peak capability, increasingly decides what actually ships.

### Governance

Provenance, accountability, data rights and labour effects are being addressed through frameworks such as the EU AI Act and sector-specific regulation. Rules are arriving faster than in previous cycles, which is a meaningful difference from the expert systems era.

## 10. Conclusion

Three lessons survive the whole eighty-year record. First, progress is input-driven: look at what changed in compute, data or algorithms rather than at the volume of announcements. Second, demonstrations are not deployments, and the distance between them is where both of the historical winters began. Third, old ideas return; neural networks, attention and reinforcement learning each waited decades for conditions that made them work, which suggests that some current dead ends are simply early.

The reasonable position is neither that the field is on an inevitable path to general intelligence nor that the present wave is another bubble. It is that a real and substantial capability jump has occurred, that its limits are becoming visible with use, and that the value will accrue to whoever closes the gap between what these systems can demonstrate and what they can be trusted to do unattended.

**Further reading**

Turing, “Computing Machinery and Intelligence” (1950) · McCulloch and Pitts, “A Logical Calculus of the Ideas Immanent in Nervous Activity” (1943) · Krizhevsky, Sutskever and Hinton, “ImageNet Classification with Deep Convolutional Neural Networks” (2012) · Vaswani et al., “Attention Is All You Need” (2017) · Bommasani et al., “On the Opportunities and Risks of Foundation Models” (2021) · Russell and Norvig, Artificial Intelligence: A Modern Approach