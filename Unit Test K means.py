
import unittest
import pandas as pd
from main import run_kmeans

class TestKMeansApp(unittest.TestCase):
    def setUp(self):
        # Create a small dummy dataset for testing
        self.df = pd.DataFrame({
            'Total_Spend': [100, 200, 500, 1000],
            'Frequency': [1, 2, 5, 10],
            'Avg_Rating': [5, 4, 3, 5]
        })

    def test_cluster_assignment(self):
        """Test if the cluster column is correctly added."""
        result_df, _ = run_kmeans(self.df, clusters=2)
        self.assertIn('Cluster', result_df.columns)
        self.assertEqual(len(result_df['Cluster'].unique()), 2)

    def test_data_shape(self):
        """Ensure input and output rows match."""
        result_df, _ = run_kmeans(self.df)
        self.assertEqual(len(result_df), len(self.df))

if __name__ == '__main__':
    unittest.main()