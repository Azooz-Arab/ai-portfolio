# Memtalist | Graduation project in progress

My focus is FactReveal, a proposed way to reduce repeated text while preserving the facts needed to answer questions about a conversation.

For example, if a speaker says on 15 December that their brother bought a car yesterday, the record should refer to the brother and 14 December. A later mention can add a source reference without duplicating the record.

After extraction, LightGuard checks attribution and dates against source messages. The design keeps dated changes separate, merges exact duplicates with their source IDs and uses short codes for recurring values. Compression after extraction requires no extra LLM calls.

## Earlier prototype

[Token-aware MemForest](prototype/) explores a related question about reducing retrieved context. It is an earlier AI-assisted experiment, separate from the complete FactReveal design. The offline checks cover software behavior. No measured token savings or answer accuracy are claimed.

```sh
cd prototype
python -m pip install numpy
python test_unit_rigor_v3.py
python test_regressions_v3.py
```

See the [experiment notes](prototype/README.md) for the missing official inputs and prompts.
