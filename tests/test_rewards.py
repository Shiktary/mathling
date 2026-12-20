from mathling.rewards import (
    extract_answer,
    normalize_number,
    correctness_reward,
    format_reward,
)


def msg(text: str) -> list[dict]:
    """Wrap text in TRL's conversational completion format."""
    return [{"role": "assistant", "content": text}]


# extract_answer
def test_extract_answer_basic():
    assert extract_answer("steps... <answer> 72 </answer>") == "72"

def test_extract_answer_missing_tag():
    assert extract_answer("the answer is 72") is None

def test_extract_answer_multiple_takes_last():
    assert extract_answer("<answer>1</answer> <answer>2</answer>") == "2"

def test_extract_answer_multiline():
    assert extract_answer("<answer>\n72\n</answer>") == "72"


# normalize_number
def test_normalize_comma():
    assert normalize_number("1,000") == 1000.0

def test_normalize_decimal_zero():
    assert normalize_number("5.0") == 5.0
    assert normalize_number("5.0") == normalize_number("5")

def test_normalize_negative():
    assert normalize_number("-3") == -3.0

def test_normalize_invalid():
    assert normalize_number("abc") is None
    assert normalize_number("") is None


# correctness_reward
def test_correct_answer():
    assert correctness_reward([msg("<answer>72</answer>")], answer=["72"]) == [1.0]

def test_correct_with_comma_and_decimal():
    comps = [msg("<answer>1,000</answer>"), msg("<answer>5.0</answer>")]
    assert correctness_reward(comps, answer=["1000", "5"]) == [1.0, 1.0]

def test_wrong_answer():
    assert correctness_reward([msg("<answer>71</answer>")], answer=["72"]) == [0.0]

def test_missing_tag_gets_zero():
    assert correctness_reward([msg("it is 72")], answer=["72"]) == [0.0]


# format_reward
def test_format_ok():
    assert format_reward([msg("steps <answer>72</answer>")]) == [0.2]

def test_format_missing():
    assert format_reward([msg("no tag")]) == [0.0]

def test_format_two_tags():
    assert format_reward([msg("<answer>1</answer> <answer>2</answer>")]) == [0.0]

def test_format_unclosed_extra_tag():
    assert format_reward([msg("<answer>5</answer> and <answer>")]) == [0.0]