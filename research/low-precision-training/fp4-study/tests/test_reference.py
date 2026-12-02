import unittest
import numpy as np
from prepare_data import episodes
from reference import Adapter, kl, mask, probabilities, quantize_weights


class Tests(unittest.TestCase):
    def test_mask(self):
        v=np.arange(20).reshape(2,10)
        active=v%2==0
        m=mask(v,active,.2)
        self.assertEqual(v[m].tolist(),[16,18])
        self.assertFalse(mask(v,active & False,.1).any())

    def test_monotonic_update(self):
        rng=np.random.default_rng(2)
        x=rng.normal(size=(5,16))
        teacher=probabilities(x@rng.normal(size=(16,16)))
        model=Adapter(np.zeros((16,16)),3)
        initial=kl(teacher,model.predict(x)).mean()
        model.step([(x,teacher,np.ones(5,bool),1.)],.1)
        self.assertLess(kl(teacher,model.predict(x)).mean(),initial)

    def test_quantization(self):
        w=np.array([0,.5,1,1.5,2,3,4,6]*2,dtype=float)[None]
        np.testing.assert_array_equal(w,quantize_weights(w))
        np.testing.assert_array_equal(w*0,quantize_weights(w*0))

    def test_stream(self):
        seen={}
        for i,e in enumerate(episodes(2027)):
            overlap=0
            for r in e['updates']:
                if r['key'] in seen:
                    overlap+=1
                    self.assertNotEqual(seen[r['key']],r['answer'])
                seen[r['key']]=r['answer']
            self.assertEqual(overlap,0 if i==0 else 6)
            self.assertEqual(seen,{r['key']:r['answer'] for r in e['tests']})
