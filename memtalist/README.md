# Memtalist | Conversational memory compression

University of Jeddah · AI capstone · Team research

How much conversation history can an assistant compress before it loses evidence needed to answer questions? Our team measured text storage and answer quality separately.

## My contribution

I co-designed **FactReveal**, the stage that turns grouped messages into facts. LightGuard checks who a fact concerns and when it happened against the source. Duplicate facts share source references, while changes over time remain separate.

For example, if a speaker says on December 15 that their brother bought a car yesterday, the record should identify the brother as the buyer and December 14 as the purchase date. A repeated mention adds a reference. Selling the car later creates a new dated fact.

## Pilot results

We evaluated one excerpt from each dataset. Stored text includes tables and metadata, counted with the Gemma 4 E4B tokenizer.

| Excerpt | Turns → searchable nodes | Input tokens | Stored text tokens | Reduction |
| --- | ---: | ---: | ---: | ---: |
| LoCoMo | 369 → 110 | 11,763 | 3,466 | 70.5% |
| PersonaMem | 231 → 69 | 27,910 | 2,826 | 89.9% |

These percentages describe text storage. They exclude vector storage and do not measure inference costs.

### What happened to answer quality?

| System | Evidence budget | LoCoMo | PersonaMem | Total credited |
| --- | ---: | ---: | ---: | ---: |
| Memtalist | 220 tokens | 11/30 | 7/15 | 18/45 |
| Raw RAG | 220 tokens | 15/30 | 11/15 | 26/45 |
| Memtalist | 280 tokens | 10/30 | 11/15 | 21/45 |

At 220 tokens, Raw RAG answered eight more questions correctly. Increasing the budget helped PersonaMem but slightly hurt LoCoMo. No 280-token Raw RAG run was available. These 45 development questions do not establish performance on unseen conversations.

Source: team capstone report, *Memtalist: Facts-Only Compression and Budgeted Retrieval for Conversational Memory*, December 2026, Tables 3.1–3.2.

## Earlier prototype

The [Token-aware MemForest prototype](prototype/) is an earlier AI-assisted experiment. These offline checks test the prototype and do not reproduce the capstone results above.

```sh
cd prototype
python -m pip install numpy
python test_unit_rigor_v3.py
python test_regressions_v3.py
```

See the [experiment notes](prototype/README.md) for the missing official inputs and prompts.
