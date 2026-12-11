"""Leet-specific synthetic checks; never reads course test passwords."""
import itertools
import math
import unittest

import model
import leet_model as leet


class LeetTests(unittest.TestCase):
    def detector(self):
        return model.MultiWordDetector(threshold=5, min_len=4, max_len=21)

    def test_interior_only_and_adjacent_folding(self):
        self.assertEqual(leet.alpha_runs('1p4$$w0rd17!'), [(1, 9)])
        self.assertEqual(leet.fold_alpha('p4$$w0rd'), 'password')
        self.assertEqual(leet.alpha_runs('alpha! beta0123'), [(0, 5), (7, 11)])
        self.assertEqual(leet.alpha_runs('123456'), [])

    def test_mask_restores_case_and_literals(self):
        original = 'P4$$w0rD'
        base, mask = leet.encode_alpha(original)
        self.assertEqual(base, 'password')
        self.assertEqual(leet.apply_mask(base, mask), original)
        # Literal masks are positional transformations, even on another word.
        self.assertEqual(leet.apply_mask('abcdefgh', mask), 'A4$$e0gH')
        with self.assertRaises(ValueError): leet.apply_mask('short', mask)

    def test_parser_lossless_and_fixed_early_passes(self):
        d = self.detector()
        for word in (' 1P4$$w0rD17! ', 'p4ssw0rd2024', 'Qwerty1!', 'abc DEF', '123456'):
            sections = leet.parse_sections(word, d)
            self.assertEqual(''.join(t for t,k in sections), word)
            self.assertTrue(all(k is not None for t,k in sections))
            for t,k in sections:
                if k.startswith('A'):
                    base, mask = leet.encode_alpha(t)
                    self.assertEqual(leet.apply_mask(base, mask), t)
        self.assertIn(('2024','Y1'), leet.parse_sections('p4ssw0rd2024',d))
        self.assertEqual(leet.parse_sections(' 42Abcd99! ',d,enabled=False),model.parse_sections(' 42Abcd99! ',d))

    def test_counts_and_conditional_normalization(self):
        d = self.detector()
        counters, structures = leet.count_records(['p4ssw0rd1','Password2',' 42 '],d)
        grammar, base = leet.tables_from_counts(counters, structures)
        self.assertAlmostEqual(sum(r['prob'] for r in base),1)
        for table in grammar.values():
            self.assertAlmostEqual(sum(g['prob']*len(g['values']) for g in table),1)
        self.assertEqual(counters['A8']['password'],2)
        self.assertIn('C8',grammar)

    def test_exhaustive_order_and_ties_with_literals(self):
        g = object.__new__(leet.LeetGrammar)
        g.grammar={'A2':[{'prob':.5,'values':['ab','xy']}], 'C2':[{'prob':.75,'values':['LL']},{'prob':.25,'values':['U4']}], 'D1':[{'prob':.5,'values':['1','2']}]}
        g.base=[{'prob':1,'replacements':['A2','C2','D1']}]
        actual=[]
        queue=model.PcfgQueue(g)
        while (item:=queue.next()) is not None:
            g.print_guess=lambda word:actual.append((word,item['prob']))
            g.create_guesses(item['pt'])
        expected={leet.apply_mask(w,m)+n:.5*(.75 if m=='LL' else .25)*.5 for w,m,n in itertools.product(('ab','xy'),('LL','U4'),('1','2'))}
        self.assertEqual(len(actual),8)
        self.assertEqual(dict(actual),expected)
        self.assertTrue(all(a[1]>=b[1] for a,b in zip(actual,actual[1:])))
        limited=[];g.print_guess=limited.append
        self.assertEqual(g.create_guesses([('A2',0),('C2',0),('D1',0)],limit=3),3)
        self.assertEqual(len(limited),3)

    def test_disabled_parser_matches_upstream_on_synthetic_grid(self):
        d=self.detector()
        for a,b in itertools.product(('abcd','ABcd','xyz','p4ss','a$$b'),('','17','1990','!',' ')):
            word=a+b
            self.assertEqual(leet.parse_sections(word,d,enabled=False),model.parse_sections(word,d))

    def test_duplicate_derivations_still_consume_budget(self):
        g=object.__new__(leet.LeetGrammar)
        g.grammar={'A2':[{'prob':.5,'values':['ab','ac']}],'C2':[{'prob':1,'values':['L4']}]}
        output=[];g.print_guess=output.append
        self.assertEqual(g.create_guesses([('A2',0),('C2',0)],limit=2),2)
        self.assertEqual(output,['a4','a4'])

    def test_canonical_scoring_of_training_forms(self):
        d=self.detector()
        words=['p4ssw0rd1','Password2']
        counts,structures=leet.count_records(words,d)
        g=object.__new__(leet.LeetGrammar)
        g.control=False;g._detector=d
        g.grammar,g.base=leet.tables_from_counts(counts,structures)
        g._base_index={tuple(row['replacements']):row for row in g.base}
        g._scorer_tables={k:model.flatten(t) for k,t in g.grammar.items()}
        for word in words:self.assertGreater(g.score(word),0)
        self.assertEqual(g.score('ABC.COM'),0)


if __name__=='__main__': unittest.main()
