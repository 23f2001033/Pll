from eval.evaluate import score_entities


def test_entity_level_metrics_require_exact_span_and_type():
    aws_key = "AK" + "IA" + "IOSFODNN7EXAMPLE"
    gold = [
        {
            "text": f"Aman has key {aws_key}",
            "spans": [
                {"start": 0, "end": 4, "label": "PERSON"},
                {"start": 13, "end": 33, "label": "AWS_KEY"},
            ],
        }
    ]
    pred = [
        [
            {"start": 0, "end": 5, "type": "PERSON"},
            {"start": 13, "end": 33, "type": "AWS_KEY"},
        ]
    ]

    metrics = score_entities(gold, pred)

    assert metrics["AWS_KEY"]["precision"] == 1.0
    assert metrics["AWS_KEY"]["recall"] == 1.0
    assert metrics["PERSON"]["precision"] == 0.0
    assert metrics["PERSON"]["recall"] == 0.0
    assert metrics["OVERALL"]["tp"] == 1
    assert metrics["OVERALL"]["fp"] == 1
    assert metrics["OVERALL"]["fn"] == 1
