import copy
import math
import itertools
import unittest

from completion_model import smooth_base,StructureGrammar,model


class StructureSmoothingTests(unittest.TestCase):
    def setUp(self):
        self.base=[{'prob':p,'replacements':list(s)} for p,s in [(0.40,('A1','D1')),(0.08,('A1','D2')),(0.01,('A2','D1')),(0.31,('A2','D2')),(0.20,('D4',))]]

    def test_normalization_group_mass_support_and_no_mutation(self):
        before=copy.deepcopy(self.base);result=smooth_base(self.base)
        self.assertEqual(before,self.base)
        self.assertEqual({tuple(r['replacements']) for r in result},{tuple(r['replacements']) for r in self.base})
        self.assertAlmostEqual(sum(r['prob'] for r in result),1)
        self.assertAlmostEqual(sum(r['prob'] for r in result if len(r['replacements'])==2),.8)
        self.assertTrue(all(a['prob']>=b['prob'] for a,b in zip(result,result[1:])))

    def test_exact_zero_endpoint_and_deep_copy(self):
        result=smooth_base(self.base,0)
        self.assertEqual(result,self.base)
        result[0]['replacements'][0]='changed'
        self.assertNotEqual(result,self.base)

    def test_factorized_prior_and_rare_joint_structure(self):
        result={tuple(r['replacements']):r['prob'] for r in smooth_base(self.base,1)}
        expected=.8*(.32/.8)*(.41/.8)
        self.assertAlmostEqual(result['A2','D1'],expected)
        self.assertGreater(result['A2','D1'],.01)
        self.assertAlmostEqual(result['D4',],.20)

    def test_invalid_weight_and_duplicate_structure(self):
        for weight in (-.1,1.1,float('nan')):
            with self.assertRaises(ValueError):smooth_base(self.base,weight)
        with self.assertRaises(ValueError):smooth_base(self.base+[copy.deepcopy(self.base[0])])

    def test_exhaustive_ordered_generation_after_smoothing(self):
        g=object.__new__(StructureGrammar)
        values={'A1':{'a':.6,'b':.4},'A2':{'xy':1.},'D1':{'1':1.},'D2':{'22':.5,'33':.5},'D4':{'4444':1.}}
        g.grammar={k:model.grouped_table(v) for k,v in values.items()};g.base=smooth_base(self.base)
        expected={}
        for row in g.base:
            keys=row['replacements']
            for combination in itertools.product(*(values[k] for k in keys)):
                expected[''.join(combination)]=row['prob']*math.prod(values[k][v] for k,v in zip(keys,combination))
        actual=[];queue=model.PcfgQueue(g)
        while (item:=queue.next()) is not None:
            g.print_guess=lambda word:actual.append((word,item['prob']))
            g.create_guesses(item['pt'])
        self.assertEqual(len(actual),len(expected))
        for word,p in actual:self.assertAlmostEqual(p,expected[word])
        self.assertTrue(all(a[1]+1e-15>=b[1] for a,b in zip(actual,actual[1:])))


if __name__=='__main__':unittest.main()
