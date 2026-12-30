"""Additional offline regression tests for the limited v3 patch."""
import dataclasses
import tempfile
import unittest
from pathlib import Path
import numpy as np
from eval_protocol_v3 import (ExperimentManifest, QAItem, parse_judge_response,
    save_locked_dev_decision, load_locked_dev_decision, evaluate_qa_with_ledger)
from token_aware_memforest_v3 import (CompressionCache, CostLedger, LLMGenerationOutput,
    format_context_block, retrieve_agpr_strict)

class RegressionTests(unittest.TestCase):
    def test_judge_boolean(self):
        self.assertEqual(parse_judge_response('{"correct": false}'), (0, 'other'))
        self.assertEqual(parse_judge_response('{"correct": true}'), (1, 'none'))
    def test_judge_malformed(self):
        for text in ['{"correct": "false"}', '{"correct": 1}', 'null', '[]', 'bad {"correct": true}', '{}']:
            self.assertEqual(parse_judge_response(text), (0, 'parse_error'))
    def test_judge_fence(self):
        self.assertEqual(parse_judge_response('```json\n{"correct": true}\n```'), (1, 'none'))
    def test_cache_collision(self):
        key = CompressionCache.make_key
        self.assertNotEqual(key('a|b','c','d',.75,'v','m'),key('a','b|c','d',.75,'v','m'))
        self.assertNotEqual(key('a','b','c',.75001,'v','m'),key('a','b','c',.75002,'v','m'))
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'lock.json'
        self.manifest = ExperimentManifest('repo','a'*40,'OFFICIAL_MEMFOREST_BASELINE','data')
        self.items = [QAItem('q','test','question','answer')]
        save_locked_dev_decision(self.path,self.manifest,['dev'],['test'],.75,{})
    def test_lock_no_overwrite(self):
        before = self.path.read_bytes()
        with self.assertRaises(FileExistsError):
            save_locked_dev_decision(self.path,self.manifest,['dev'],['test'],.65,{})
        self.assertEqual(self.path.read_bytes(),before)
    def test_lock_manifest(self):
        load_locked_dev_decision(self.path,self.items,self.manifest,['dev'])
        for name,value in [('chat_model','different'),('non_inferiority_margin_pp',2.0),('official_commit_hash','b'*40)]:
            with self.assertRaises(RuntimeError):
                load_locked_dev_decision(self.path,self.items,dataclasses.replace(self.manifest,**{name:value}),['dev'])
    def test_lock_split(self):
        with self.assertRaises(RuntimeError):
            load_locked_dev_decision(self.path,[QAItem('q','other','q','a')])
        with self.assertRaises(RuntimeError):
            load_locked_dev_decision(self.path,self.items,self.manifest,['other'])
    def test_empty_context(self):
        class Tok:
            def count(self, text): return len(text.split())
        class Backend:
            def chat(self,prompt,ledger,category,**kwargs):
                return LLMGenerationOutput('{"correct": true}' if category=='eval_llm_judge' else 'answer','stop',10,1)
        tok=Tok()
        records=evaluate_qa_with_ledger(self.items,{'q':([],0,False)},Backend(),CostLedger('test'),tok,'{context_block} {question}','{question} {gold_answer} {pred_answer}')
        expected=tok.count(format_context_block([]))
        self.assertEqual(records[0].formatted_context_tokens,expected)
        self.assertEqual(retrieve_agpr_strict(np.array([1.]),[],tok.count).formatted_context_tokens,expected)

if __name__=='__main__': unittest.main(verbosity=2)
