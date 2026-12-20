from src.generalization import confusion, read_labels


def test_read_labels_parses_whitespace_columns(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("images/cell0001.png  1.0                 mono\n"
                    "images/cell0002.png  0.3333333333333333  poly\n")
    rows = read_labels(path)
    assert rows[0] == ("images/cell0001.png", 1.0, "mono")
    assert rows[1][2] == "poly" and abs(rows[1][1] - 1 / 3) < 1e-9


def test_confusion_hand_worked():
    pairs = [(True, True), (True, False), (False, True), (False, False)]
    m = confusion(pairs)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["accuracy"] == 0.5 and m["precision"] == 0.5 and m["recall"] == 0.5
