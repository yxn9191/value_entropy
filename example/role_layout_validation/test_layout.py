import unittest
from .layout import construct

class LayoutTests(unittest.TestCase):
    def test_controlled_layouts_are_reproducible_and_distinct(self):
        graphs=[];fractions=[]
        for label in ['mixed','random','segregated']:
            g,roles,stats=construct(10090,label)
            other,r2,s2=construct(10090,label)
            self.assertEqual(roles,r2);self.assertEqual(stats,s2)
            graphs.append(set(g.edges()));fractions.append(stats['cross_role_edge_fraction'])
        self.assertEqual(graphs[0],graphs[1]);self.assertEqual(graphs[1],graphs[2])
        self.assertGreater(fractions[0],fractions[1]);self.assertGreater(fractions[1],fractions[2])

if __name__=='__main__':unittest.main()
