from mathling.data import extract_ground_truth, build_prompt, load_gsm8k

def test_extract_simple():
    text = "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n#### 72"
    assert extract_ground_truth(text) == "72"

def test_extract_with_comma():
    assert extract_ground_truth("some steps\n#### 1,250") == "1250"


def test_build_prompt_structure():
    question = "What is 2+2?"
    messages = build_prompt(question)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert question in messages[1]["content"]
    
def test_load_gsm8k_columns():
    d = load_gsm8k("train", max_samples=3)
    assert len(d) == 3
    assert set(d.column_names) == {"prompt", "answer"}