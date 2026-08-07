from src.clustering.hdbscan_pipeline import compute_condensed_tree
def test_tree(): assert compute_condensed_tree(1)["status"] == "tree_computed"
