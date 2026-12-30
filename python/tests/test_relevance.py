import json

import pytest

from memorybatter import MemoryDB, MemoryDBError, fit_ranking


def test_ranking_calibration_keeps_validation_separate_and_does_not_persist():
    with MemoryDB(dimension=2) as db:
        db.apply(upsert=[{"id": "one", "vector": [1, 0]},
                         {"id": "two", "clues": ["项目"], "vector": [0, 1]}])
        query = {"vector": [1, 0], "clues": ["项目"]}
        baseline = db.search(**query)["hits"]
        assert baseline[0]["id"] == "one"
        report = fit_ranking(db, [{"query": query, "relevant": {"one": 1, "two": 3}}],
                             k=2, validation=[{"query": {**query, "vector": [1, .01]},
                                               "relevant": ["one"]}])
        assert report["recommended"] == {"weights": {"clues": .65}}
        assert report["profiles"][0]["ndcg_at_k"] < 1
        assert report["validation"]["default"]["ndcg_at_k"] == 1
        assert report["validation"]["ndcg_delta"] < 0
        assert db.search(**query, **report["recommended"])["hits"][0]["id"] == "two"
        assert db.search(**query)["hits"] == baseline and db.stats()["version"] == report["version"]
        assert "项目" not in json.dumps(report, ensure_ascii=False)


def test_labels_excluded_by_filters_count_as_misses():
    with MemoryDB() as db:
        db.upsert({"id": "1", "clues": ["x"]})
        record = {"relevant": ["1"], "query": {"filter": {"all_clues": ["absent"]}}}
        report = fit_ranking(db, [record], profiles=[{"fusion": "linear"}])
        assert report["recommended"] == {}
        for p in report["profiles"]:
            assert p["ndcg_at_k"] == p["top1"] == p["recall_at_k"] == p["mrr_at_k"] == 0
        for invalid in ([], [{}], [{**record, "relevant": {"1": 0}}],
                        [{**record, "relevant": "1"}], [{**record, "relevant": ["unknown"]}],
                        [{**record, "query": {"limit": 1}}]):
            with pytest.raises(ValueError):
                fit_ranking(db, invalid)
        with pytest.raises(ValueError):
            fit_ranking(db, [record], profiles=[{"mode": "fast"}])


def test_ranking_calibration_encodes_once_and_rejects_changed_db():
    class Counting:
        dimension = 2
        calls = 0

        def encode(self, texts, query):
            self.calls += 1
            assert query
            return [[1, 0] for _ in texts]

    encoder = Counting()
    with MemoryDB(encoder=encoder) as db:
        db.upsert({"id": "hit", "vector": [1, 0]})
        record = {"query": {"text": "查找"}, "relevant": ["hit"]}
        assert fit_ranking(db, [record])["recommended"] == {}
        assert encoder.calls == 1

        def moving():
            yield record
            db.upsert({"id": "other"})

        with pytest.raises(MemoryDBError, match="database changed"):
            fit_ranking(db, moving())
