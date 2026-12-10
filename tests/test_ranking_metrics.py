import numpy as np


def calculate_ranking_metrics(y_true, scores, query_groups, k_values=(5, 10)):
    """Calculate mean NDCG, Recall and MAP across user groups."""

    results = {f"{metric}@{k}": [] for metric in ("NDCG", "Recall", "MAP") for k in k_values}

    start = 0

    for group_size in query_groups:
        end = start + group_size

        labels = np.asarray(y_true)[start:end]
        predictions = np.asarray(scores)[start:end]

        ranked_indices = np.argsort(-predictions, kind="stable")
        ranked_labels = labels[ranked_indices]

        total_relevant = np.sum(labels)

        for k in k_values:
            top_labels = ranked_labels[:k]
            discounts = np.log2(np.arange(2, k + 2))

            dcg = np.sum(top_labels / discounts[:len(top_labels)])
            ideal_labels = np.sort(labels)[::-1][:k]
            idcg = np.sum(ideal_labels / discounts[:len(ideal_labels)])

            ndcg = dcg / idcg if idcg > 0 else 0

            recall = (
                np.sum(top_labels) / total_relevant
                if total_relevant > 0 else 0
            )

            hits = np.cumsum(top_labels)
            precision_at_positions = hits / np.arange(1, len(top_labels) + 1)

            ap = (
                np.sum(precision_at_positions * top_labels)
                / min(total_relevant, k)
                if total_relevant > 0 else 0
            )

            results[f"NDCG@{k}"].append(ndcg)
            results[f"Recall@{k}"].append(recall)
            results[f"MAP@{k}"].append(ap)

        start = end

    if start != len(y_true) or len(scores) != len(y_true):
        raise ValueError("Query groups must cover all labels and scores.")

    return {metric: float(np.mean(values)) for metric, values in results.items()}


def test_perfect_ranking():
    """A perfect ranking should achieve 1.0 for every metric."""

    labels = [1, 1, 0, 0, 0]
    scores = [0.9, 0.8, 0.7, 0.6, 0.5]

    result = calculate_ranking_metrics(labels, scores, [5], [2])

    assert result["NDCG@2"] == 1.0
    assert result["Recall@2"] == 1.0
    assert result["MAP@2"] == 1.0


def test_worst_ranking():
    """Relevant items ranked last should produce zero top-2 metrics."""

    labels = [1, 1, 0, 0, 0]
    scores = [0.1, 0.2, 0.9, 0.8, 0.7]

    result = calculate_ranking_metrics(labels, scores, [5], [2])

    assert result["NDCG@2"] == 0.0
    assert result["Recall@2"] == 0.0
    assert result["MAP@2"] == 0.0


def test_multiple_user_groups():
    """Metrics should be averaged across independent user groups."""

    labels = [1, 0, 0, 1, 0, 0]
    scores = [0.9, 0.8, 0.7, 0.1, 0.9, 0.8]

    result = calculate_ranking_metrics(labels, scores, [3, 3], [1])

    assert np.isclose(result["Recall@1"], 0.5)


def test_no_relevant_items():
    """A user with no relevant items should produce zero metrics."""

    labels = [0, 0, 0]
    scores = [0.9, 0.8, 0.7]

    result = calculate_ranking_metrics(labels, scores, [3], [2])

    assert result["NDCG@2"] == 0.0
    assert result["Recall@2"] == 0.0
    assert result["MAP@2"] == 0.0


def test_invalid_group_sizes():
    """Incomplete query groups should raise a clear error."""

    labels = [1, 0, 1]
    scores = [0.9, 0.8, 0.7]

    try:
        calculate_ranking_metrics(labels, scores, [2], [1])
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for incomplete groups.")
