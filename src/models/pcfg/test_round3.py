"""Synthetic interpolation/BPE checks; no course target files."""
from collections import Counter
import copy
import itertools
import math
import unittest

import model
import round3_model as r3


class Round3Tests(unittest.TestCase):
    def operands(self):
        a={'A2':[{'prob':.5,'values':['ab','xy']}],'C2':[{'prob':1.,'values':['LL']}]}
        b={'A2':[{'prob':1.,'values':['ab']}],'C2':[{'prob':.75,'values':['LL']},{'prob':.25,'values':['U4']}],'D1':[{'prob':1.,'values':['7']}]}
        x=[{'prob':1.,'replacements':['A2','C2']}]
        y=[{'prob':.75,'replacements':['A2','C2']},{'prob':.25,'replacements':['A2','C2','D1']}]
        return a,x,b,y

    def test_interpolation_normalization_and_table_fallback(self):
        a,x,b,y=self.operands()
        tables,base=r3.interpolate(a,x,b,y,.5)
        self.assertAlmostEqual(sum(row['prob'] for row in base),1)
        self.assertEqual(model.flatten(tables['A2']),{'ab':.75,'xy':.25})
        self.assertEqual(model.flatten(tables['D1']),{'7':1.})
        for values in tables.values():self.assertAlmostEqual(sum(v['prob']*len(v['values']) for v in values),1)
        self.assertEqual([r['prob'] for r in base],[.875,.125])

    def test_endpoint_identity_without_mutating_operands(self):
        a,x,b,y=self.operands();before=copy.deepcopy((a,x,b,y))
        self.assertEqual(r3.interpolate(a,x,b,y,1),(a,x))
        self.assertEqual(r3.interpolate(a,x,b,y,0),(b,y))
        r3.interpolate(a,x,b,y,.5)
        self.assertEqual((a,x,b,y),before)

    def test_chunk_categories_include_case_and_spaces(self):
        expected={'abcd':'L4','ABC':'U3','123':'D3',' !':'S2','Abc':'DM3','a1!':'TM3','Aa1!':'FM4'}
        self.assertEqual({word:r3.chunk_kind(word) for word in expected},expected)

    def test_raw_bpe_lossless_and_repeated_training_determinism(self):
        examples=['  Abc17!  ','aB 17','raw__space','P4ssw0rd']*10
        first=r3.train_tokenizer(iter(examples),len(examples),vocab_size=140,min_frequency=1)
        second=r3.train_tokenizer(iter(examples),len(examples),vocab_size=140,min_frequency=1)
        self.assertEqual(first.to_str(),second.to_str())
        for text in examples+[''.join(chr(n) for n in range(32,127))]:
            self.assertEqual(''.join(first.encode(text,add_special_tokens=False).tokens),text)

    def test_chunk_counts_and_template_length(self):
        counts,structures=r3.count_tokenized([['Ab','12'],['Ab','12'],['x',' ']])
        grammar,base=r3.chunk_tables(counts,structures)
        self.assertEqual(structures['DM2|D2'],2)
        self.assertEqual(counts['DM2']['Ab'],2)
        self.assertAlmostEqual(sum(r['prob'] for r in base),1)
        self.assertTrue(all(sum(r3.kind_length(k) for k in r['replacements'])<=32 for r in base))

    def test_exhaustive_interpolated_enumeration(self):
        a,x,b,y=self.operands()
        g=object.__new__(r3.Round3Grammar)
        g.grammar,g.base=r3.interpolate(a,x,b,y,.5)
        rows=[];queue=model.PcfgQueue(g)
        while (item:=queue.next()) is not None:
            g.print_guess=lambda text:rows.append((text,item['prob']))
            g.create_guesses(item['pt'])
        expected=[]
        for base in g.base:
            keys=base['replacements'];tables=[model.flatten(g.grammar[k]) for k in keys]
            for values in itertools.product(*(list(t) for t in tables)):
                text=''
                for key,value in zip(keys,values):
                    if key.startswith('C'):text=text[:-len(value)]+r3.leet.apply_mask(text[-len(value):],value)
                    else:text+=value
                expected.append((text,base['prob']*math.prod(t[v] for t,v in zip(tables,values))))
        self.assertCountEqual(rows,expected)
        self.assertTrue(all(a[1]+1e-15>=b[1] for a,b in zip(rows,rows[1:])))


if __name__=='__main__':unittest.main()
